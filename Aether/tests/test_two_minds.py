"""Doc 06: two minds. What the conversation hands her inner mind is thought over at once, even while Master talks; a
doubted reply is gone back over and a correction is owed; finished notes may make her speak up, but only when he is
around and quiet, she isn't held back, and her own tendency allows it; how he takes it is remembered narrowly."""
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

AETHER_DIR = Path(__file__).resolve().parent.parent
if str(AETHER_DIR) not in sys.path:
    sys.path.insert(0, str(AETHER_DIR))
TESTS_DIR = Path(__file__).resolve().parent
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

from mind.memory_tree import MemoryTree
from mind.notes import OPEN, READY, NoteBook
from mind.social import SocialMind
from mind.two_minds import TwoMinds


@pytest.fixture(autouse=True)
def switches(monkeypatch):
    monkeypatch.setenv("AETHER_TASKS_NOTES", "1")
    monkeypatch.setenv("AETHER_CHAINS_MEMORY", "1")
    monkeypatch.setenv("AETHER_TWO_MINDS", "1")


class Embedder:
    embedder_id = "test"

    def embed(self, texts):
        out = []
        for t in texts:
            v = np.zeros(16, dtype=np.float32)
            for w in t.lower().split():
                v[hash(w) % 16] += 1.0
            out.append(v / (np.linalg.norm(v) or 1.0))
        return np.stack(out)


class Clock:
    def __init__(self):
        self.t = time.time()

    def __call__(self):
        return self.t


class Log:
    def __init__(self):
        self.rows = []

    def add(self, kind, name, reason, outcome="", detail=None):
        self.rows.append((kind, name, reason, outcome))

    def recent(self, n=50, kind=None):
        return []


class Bus:
    def __init__(self, listeners=1):
        self._listeners = [object()] * listeners
        self.sent = []

    def emit(self, kind, data):
        self.sent.append((kind, data))


class Topics:
    def current(self):
        return {"label": "debugging the VM swap", "summary": "Master is deep in the swap problem"}


class Traces:
    def record_trace(self, **kw):
        return "t_up"


@pytest.fixture()
def tree(tmp_path):
    return MemoryTree(str(tmp_path / "mind_tree.db"), Embedder())


@pytest.fixture()
def book(tree):
    return NoteBook(tree, clock=Clock())


def _fake_mind(tree, book, signals=None):
    from test_chains_memory import Mind
    m = Mind(tree)
    m.notes, m.topics = book, Topics()
    sig = signals if signals is not None else {}
    m.feelings.signal = lambda name: sig.get(name, 0.0)
    m.feelings.log = Log()

    def record_episode(goal, action, status, outcome="", lesson=""):
        gid, _ = tree.add_goal(goal)
        return tree.add_action(gid, action, status, outcome, lesson)
    m.record_episode = record_episode
    return m


def _two(tmp_path, tree, book, signals=None, bus=None, verdict="uncomfortable", clock=None):
    mind = _fake_mind(tree, book, signals)
    social = SocialMind(Embedder(), path=tmp_path / "social.json", clock=clock or time.time)
    tm = TwoMinds(mind, clock=clock or time.time, bus=bus or Bus(), social=social, trace_store=Traces(),
                  llm=lambda m, **k: {"success": True, "content": "Master, sorry to break in: it was the swap.", "model": "m"},
                  judge_reply=lambda *a, **k: {"verdict": "unsupported", "reason": "r",
                                               "answers": {"contradicts_memory": 0.8, "rests_on_source": 0.2}},
                  judge_discomfort=lambda cues, ref="": {"verdict": verdict, "reason": verdict})
    mind.two_minds = tm
    return tm


def _heartbeat(tmp_path, tree, book, replies, tm=None):
    from test_chains_memory import Bus as HBBus
    from core.conscious_heartbeat import ConsciousHeartbeatEngine
    from core.thought_trace_store import ThoughtTraceStore
    from explorer.ledger import GoalLedger
    from mind.chains import ChainStore
    mind = tm.mind if tm else _fake_mind(tree, book)
    calls = []

    def llm(messages, **kw):
        calls.append(messages)
        return {"success": True, "content": replies[min(len(calls) - 1, len(replies) - 1)], "model": "m", "latency_ms": 1.0}
    hb = ConsciousHeartbeatEngine(HBBus(), ledger=GoalLedger(str(tmp_path / "explorer.db"), "test"), mind=mind, llm=llm,
                                  trace_store=ThoughtTraceStore(tmp_path / "traces.db"),
                                  judge=lambda *a, **k: {"verdict": "progress", "reason": "r", "answers": {}},
                                  chains=True, chain_store=ChainStore(str(tmp_path / "chains.db")),
                                  summary_llm=lambda m: {"found_anything": True, "established": ["it was the swap"],
                                                         "tried_and_failed": [], "still_unknown": [], "next": "",
                                                         "essence": "e"},
                                  connect=lambda *a, **k: {"verdict": "unknown"})
    hb._ask_next_v2 = lambda chain, q: None
    return hb, calls


def test_let_me_think_is_thought_over_at_once_even_while_master_talks(tmp_path, tree, book):
    tm = _two(tmp_path, tree, book)
    hb, _ = _heartbeat(tmp_path, tree, book, ["It is the swap.\nPROGRESS: yes\nREADY: act\nNEXT: none"], tm)
    note, _ = book.add("promise", "Think over why the VM swaps", by="aether")
    tm.after_reply("Why does it swap?", "Hmm, let me think about that.",
                   [{"op": "promise", "ok": True, "id": note["note_id"]}], "", "t1")
    assert tm.wake.is_set()
    hb.last_master_time = hb.clock()                  # he is still talking: her own topics wait, this doesn't
    assert hb.tick()
    rec = hb.store.recent(1)[0]
    assert rec["kind"] == "task" and rec["seed"]["conversation"] and rec["seed"]["from_trace"] == "t1"
    assert book.get(note["note_id"])["status"] == READY


def test_her_own_chain_is_set_aside_and_taken_up_again(tmp_path, tree, book):
    tm = _two(tmp_path, tree, book)
    hb, _ = _heartbeat(tmp_path, tree, book, ["Hmm.\nPROGRESS: not sure\nREADY: think more\nNEXT: none",
                                              "Got it.\nPROGRESS: yes\nREADY: act\nNEXT: none"], tm)
    from core.conscious_heartbeat import ThoughtChain
    own = ThoughtChain(None, None, kind="wander", topic_key="memory-x", topic="A memory", seed={"story": "s"},
                       total_steps=8)
    hb.active_chain = own
    note, _ = book.add("promise", "Think it over", by="aether")
    tm.request({"kind": "note", "note_id": note["note_id"]})
    hb.last_master_time = hb.clock()
    hb.tick()                                          # the conversation chain's first step (think more)
    assert hb.active_chain is not own and hb._parked is own
    hb.tick()                                          # act: done, and her own chain is back
    assert hb.active_chain is own and not own.history


def test_a_question_she_couldnt_place_is_ready_only_if_a_memory_came_back(book):
    note, _ = book.add("unanswered", "Which release fixed the stutter?", by="aether")
    book.mark_checked(note["note_id"], "c1")
    assert book.after_chain(note["note_id"], "c1", "done", "act", None, "it was 0.9", surfaced=0).startswith("still open")
    assert book.get(note["note_id"])["status"] == OPEN
    assert book.after_chain(note["note_id"], "c2", "done", "act", None, "it was 0.9", surfaced=2) == "ready to tell Master"


def test_a_reply_verdict_raises_doubt_and_nothing_else(tmp_path):
    from mind.feelings import FeelingLog, Feelings

    class Basin:
        chemicals = {"fatigue": 0.1, "curious": 0.5}
    f = Feelings(lambda: Basin(), FeelingLog(str(tmp_path / "f.db")))
    before = dict(Basin.chemicals)
    f.on_verdict("reply", {"verdict": "unsupported", "reason": "r",
                           "answers": {"contradicts_memory": 0.8, "rests_on_source": 0.2}}, {"ref": "t1"})
    assert f.doubt() >= 0.49 and Basin.chemicals == before
    f2 = Feelings(lambda: Basin(), FeelingLog(str(tmp_path / "g.db")))
    f2.on_verdict("reply", {"verdict": "unknown", "reason": "no key", "answers": {}}, {})
    assert f2.doubt() == 0.0


def test_a_doubted_reply_is_gone_back_over_and_a_correction_is_owed(tmp_path, tree, book):
    tm = _two(tmp_path, tree, book)
    tm._check_reply("When did we move the VM?", "We moved it in March.", "- We moved the VM in May.", "t2")
    hb, _ = _heartbeat(tmp_path, tree, book, ["It was May, not March.\nWRONG: I said March; it was May.\n"
                                              "PROGRESS: yes\nREADY: act\nNEXT: none"], tm)
    out = hb._act_reminisce(None, "doubt 0.50 >= 0.50")
    assert "what she told Master" in out
    hb.tick()
    corr = [n for n in book.open_items() if n["kind"] == "correction"]
    assert corr and corr[0]["status"] == READY and "May" in corr[0]["words"]
    assert tm._pending and tm._pending[0]["what"] == "correction"


def test_an_aha_writes_an_idea_note_and_offers_it(tmp_path, tree, book):
    tm = _two(tmp_path, tree, book)
    hb, _ = _heartbeat(tmp_path, tree, book, ["x"], tm)
    from core.conscious_heartbeat import ThoughtChain
    gid, _ = tree.add_goal("Kokoro streams in chunks")
    chain = ThoughtChain(None, None, kind="wander", topic_key="memory-y", topic="The swap", seed={"story": "s"})
    chain.history = [{"thought": "They are the same memory pressure.", "connection": {"with": gid, "verdict": "connects"}}]
    hb.active_chain = chain
    out = hb._act_aha(None, "aha 1.00 >= 1.00")
    ideas = [n for n in book.open_items() if n["kind"] == "idea"]
    assert ideas and "offered" in out and tm._pending[0]["drive"] == "aha"


def test_an_aha_in_a_chain_on_a_note_goes_on_that_note_and_writes_no_new_one(tmp_path, tree, book):
    tm = _two(tmp_path, tree, book)
    hb, _ = _heartbeat(tmp_path, tree, book, ["x"], tm)
    from core.conscious_heartbeat import ThoughtChain
    gid, _ = tree.add_goal("Kokoro streams in chunks")
    note, _ = book.add("idea", "The swap and the voice", by="aha")
    chain = ThoughtChain(None, None, kind="thread", topic_key=f"task-{note['note_id']}", topic="Taking up again: The swap",
                         seed={"story": "s", "note_id": note["note_id"]})
    chain.history = [{"thought": "They are the same memory pressure.", "connection": {"with": gid, "verdict": "connects"}}]
    hb.active_chain = chain
    hb._act_aha(None, "aha 1.00 >= 1.00")
    assert [n["note_id"] for n in book.open_items()] == [note["note_id"]] and not tm._pending
    assert "connects with my memory" in book.get(note["note_id"])["line"]
    book.set_status(note["note_id"], READY, by="chain", what="tell him about the swap")
    assert "no new note" in hb._act_aha(None, "aha 1.00 >= 1.00")
    assert len(book.open_items()) == 1 and book.get(note["note_id"])["line"].endswith("tell him about the swap")


def test_speaking_up_waits_for_quiet_restraint_budget_and_a_page(tmp_path, tree, book):
    clock = Clock()
    bus = Bus()
    tm = _two(tmp_path, tree, book, signals={"curious": 0.4}, bus=bus, clock=clock)
    note, _ = book.add("promise", "Think it over", by="aether")
    book.set_status(note["note_id"], READY, by="chain", what="it was the swap")
    tm.offer({"note_id": note["note_id"], "what": "ready", "drive": "curious", "words": note["words"]})
    tm.on_master_words("hmm ok")
    tm.tick()
    assert not bus.sent                                       # he spoke just now: the conversation comes first
    clock.t += 120
    tm.social._r0, tm.social._t0 = 0.9, clock()               # he asked her to hold back
    tm.tick()
    assert not bus.sent
    tm.social._r0 = 0.0
    tm._bus = Bus(listeners=0)
    tm.tick()
    assert not tm._bus.sent                                   # no page open
    tm._bus = bus
    tm.tick()
    assert bus.sent and bus.sent[0][0] == "SPOKE_UP"
    oid = bus.sent[0][1]["id"]
    assert tm.claim(oid, "claim")["spoken"] and not tm.claim(oid, "claim")["ok"]   # only the first page plays it


def test_an_unwelcome_interruption_leaves_a_narrow_memory_and_a_welcome_one_revises_it(tmp_path, tree, book):
    clock = Clock()
    tm = _two(tmp_path, tree, book, clock=clock)
    vec = Embedder().embed(["debugging the VM swap: Master is deep in the swap problem"])[0]
    w = {"at": clock(), "text": "Master, sorry to break in.", "trace_id": "t", "note_id": None,
         "context": "debugging the VM swap: Master is deep in the swap problem", "vec": vec, "cut": "speech",
         "his_words": "not now", "usual_words": 12}
    tm._watch.append(w)
    tm._judge_watch(w)
    t, rec = tm.social.interrupt_tendency(vec)
    assert t >= 0.5 and rec["node_id"]
    lesson = tree.get(rec["node_id"])["lesson"]
    assert "seemed" in lesson and "not a rule" in lesson
    ok, why = tm.social.may_interrupt(vec)
    assert not ok and "holding back" in why
    tm._judge_discomfort = lambda cues, ref="": {"verdict": "fine", "reason": "fine"}
    w2 = {**w, "cut": None, "his_words": "oh nice, tell me more about it then"}
    tm._watch.append(w2)
    tm._judge_watch(w2)
    assert tm.social.interrupt_tendency(vec)[0] < t
    assert len(tree.versions(rec["node_id"])) >= 2


def test_switched_off_nothing_is_queued_or_spoken(tmp_path, tree, book, monkeypatch):
    monkeypatch.setenv("AETHER_TWO_MINDS", "0")
    tm = _two(tmp_path, tree, book)
    note, _ = book.add("promise", "Think it over", by="aether")
    tm.after_reply("q", "let me think", [{"op": "promise", "ok": True, "id": note["note_id"]}], "- m", "t")
    tm.offer({"note_id": note["note_id"], "what": "ready", "drive": "curious", "words": "x"})
    tm.tick()
    assert tm.take() is None and not tm._pending and not tm.wake.is_set()
