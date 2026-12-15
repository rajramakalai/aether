"""Her inner life on 2026-12-10: new findings get thought over and shown newest first, a router's 429 for one model
is not a spent day, a way named without its "tool:" prefix is still hers, and the heartbeat neither retakes what
waits on Master, rewrites what he let go, nor calls a memory's own copy a connection."""
import calendar
import hashlib
import re
import sys
import time
from pathlib import Path

import numpy as np
import pytest

AETHER_DIR = Path(__file__).resolve().parent.parent
TESTS_DIR = Path(__file__).resolve().parent
for p in (AETHER_DIR, TESTS_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from core import call_log, energy
from core.conscious_heartbeat import ConsciousHeartbeatEngine, ThoughtChain
from core.thought_trace_store import ThoughtTraceStore
from explorer.ledger import DONE, GoalLedger
from mind.memory_tree import MemoryTree
from mind.notes import DROPPED, STUCK, NoteBook

NOW = time.time()
DAY = 86400.0


@pytest.fixture(autouse=True)
def switches(monkeypatch):
    monkeypatch.setenv("AETHER_TASKS_NOTES", "1")
    monkeypatch.setenv("AETHER_CHAINS_MEMORY", "1")
    monkeypatch.delenv("AETHER_ENERGY", raising=False)


def _done(led, question, priority, touched, finding="It does."):
    gid, _ = led.add(question, np.ones(4, dtype=np.float32) / 2, priority, status=DONE, now=touched)
    led.close(gid, DONE, finding=finding, now=touched)
    return gid


@pytest.fixture()
def ledger(tmp_path):
    led = GoalLedger(str(tmp_path / "explorer.db"), "test")
    for k in range(201):                               # weightier, and older than she reflects on
        _done(led, f"Old question {k}?", 3.0, NOW - 10 * DAY + k)
    return led


# ---- B1, B2: the newest findings, not the weightiest ------------------------------------------------------------------
def test_a_fresh_finding_behind_200_weightier_ones_is_thought_over(ledger, tmp_path):
    from test_heartbeat_reflection import Bus, Mind, scripted
    fresh = _done(ledger, "Does Robocurve ship an arm?", 1.0, NOW - 3600, finding="It ships one in March.")
    hb = ConsciousHeartbeatEngine(Bus(), ledger=ledger, mind=Mind(), llm=scripted("A thought."), clock=lambda: NOW,
                                  trace_store=ThoughtTraceStore(tmp_path / "traces.db"), chains=False)
    assert hb.next_finding()["goal_id"] == fresh
    assert hb.tick() == "A thought."
    assert hb.next_finding() is None and fresh in hb._reflected_ids     # thought over once, then remembered as such


def test_recently_learned_is_newest_first_and_only_real_findings(ledger):
    fresh = _done(ledger, "Does Robocurve ship an arm?", 1.0, NOW - 3600, finding="It ships one in March.")
    _done(ledger, "Nothing came of this one?", 1.0, NOW - 60, finding="")
    recent = ledger.summary(limit=3)["recent_findings"]
    assert recent[0]["goal_id"] == fresh and all(g["finding"] for g in recent) and "embedding" not in recent[0]


# ---- B3: energy ---------------------------------------------------------------------------------------------------------
E_NOW = calendar.timegm((2026, 11, 9, 18, 0, 0))                     # 18:00 UTC
YESTERDAY = E_NOW - DAY - 17 * 3600                                  # 01:00 UTC the day before


def call(provider, at, result="answered", status=200, model="m", limits=None):
    call_log.log(provider=provider, role="thought", result=result, model=model, at=at, http_status=status,
                 latency_ms=100.0, limits=limits)


def source(name):
    return next(x for x in energy.state(E_NOW, fresh=True)["sources"] if x["source"] == name)


def test_a_429_with_answers_after_it_that_day_is_not_the_days_cap():
    for k in range(40):
        call("nvidia", YESTERDAY + k * 60)
    call("nvidia", YESTERDAY + 41 * 60, result="rate limited", status=429)
    for k in range(10):
        call("nvidia", YESTERDAY + (42 + k) * 60)
    for k in range(45):
        call("nvidia", E_NOW - 3600 + k)
    n = source("nvidia")
    assert n["status"] == "unknown" and n["fraction"] is None


def test_a_later_429_after_answers_today_does_not_empty_a_source():
    for k in range(10):
        call("nvidia", E_NOW - 3600 + k)
    call("nvidia", E_NOW - 3000, result="rate limited", status=429)
    for k in range(5):
        call("nvidia", E_NOW - 2000 + k)
    call("nvidia", E_NOW - 60, result="rate limited", status=429)
    assert source("nvidia")["status"] == "unknown"


def test_a_429_with_nothing_answered_after_it_is_still_caught():
    for k in range(40):
        call("nvidia", YESTERDAY + k * 60)
    for k in range(3):                                                # the rest of that day: refused
        call("nvidia", YESTERDAY + (41 + k) * 60, result="rate limited", status=429)
    for k in range(10):
        call("nvidia", E_NOW - 3600 + k)
    n = source("nvidia")
    assert n["status"] == "estimated" and n["limit"] == 40 and n["fraction"] == pytest.approx(0.75)
    call("cerebras", E_NOW - 600)
    call("cerebras", E_NOW - 300, result="rate limited", status=429)
    assert source("cerebras")["fraction"] == 0.0


def test_the_refresh_time_is_the_lowest_sources_not_the_earliest():
    call("groq", E_NOW - 1, limits={"x-ratelimit-limit-requests": "1000", "x-ratelimit-remaining-requests": "990",
                                    "x-ratelimit-reset-requests": "1m0s"})
    call("omniroute", E_NOW - 600, model="gemini/gemini-3-flash-preview")
    call("omniroute", E_NOW - 300, model="gemini/gemini-3-flash-preview", result="rate limited", status=429)
    m = energy.state(E_NOW, fresh=True)["pools"]["mental"]
    assert m["next_reset"] == energy.window("pacific", E_NOW)[1]


def test_the_energy_line_is_for_when_she_is_asked(monkeypatch):
    pools = {"mental": {"energy": 0.25, "next_reset": None}, "physical": {"energy": None, "next_reset": None}}
    monkeypatch.setattr(energy, "state", lambda now=None, fresh=False: {"pools": pools})
    block = energy.prompt_block()
    assert "If asked what you have been doing or why you explored less" in block and "I am thinking" not in block


# ---- B4: a way named without its prefix ---------------------------------------------------------------------------------
def test_a_tool_named_without_its_prefix_is_used_and_a_closed_way_is_a_wait(tmp_path):
    from explorer import tools
    from explorer.explorer import Explorer
    from test_explorer import ScriptedLLM, WordEmbedder, cfg_for
    cfg, emb = cfg_for(tmp_path), WordEmbedder()
    led = GoalLedger(cfg.db_path)
    gid, _ = led.add("What does the Robocurve page say?", emb.embed(["Robocurve page"])[0], 0.5, now=NOW)
    llm = ScriptedLLM({"how": "web_reader", "with": "https://robocurve.example", "why": "it reads pages"},
                      {"how": "search", "with": "Robocurve", "why": "search it"}, None)
    ex = Explorer(cfg, emb, MemoryTree(cfg.mind_db_path, emb), led, llm_json=llm, sources=[lambda c: []],
                  clock=lambda: NOW)
    ex.tools_dir = tmp_path / "tools"
    tools.install({"name": "web_reader", "what": "reads one web page", "uses": "", "domains": [], "runs_per_day": 5,
                   "code": "print('page')"}, tools_dir=ex.tools_dir)
    goal = led.get(gid)
    assert ex.choose_way(goal, "", NOW) == {"how": "tool:web_reader", "with": "https://robocurve.example",
                                            "why": "it reads pages"}
    waits = ex.choose_way(goal, "", NOW)                              # no search key: search is not open to her
    assert waits["how"] == Explorer.WAIT and "(search)" in waits["why"]
    assert ex.choose_way(goal, "", NOW) is None                       # no answer at all is still a failure


# ---- B6: the heartbeat ------------------------------------------------------------------------------------------------
class Embedder:
    """Bag of words hashed with md5 (Python's hash changes between runs): texts sharing no words are far apart."""
    embedder_id = "test"

    def embed(self, texts):
        out = np.zeros((len(texts), 64), dtype=np.float32)
        for k, t in enumerate(texts):
            for w in re.findall(r"[a-z0-9]+", t.lower()):
                out[k, int(hashlib.md5(w.encode()).hexdigest(), 16) % 64] += 1.0
            out[k] /= np.linalg.norm(out[k]) or 1.0
        return out


@pytest.fixture()
def tree(tmp_path):
    return MemoryTree(str(tmp_path / "mind_tree.db"), Embedder())


@pytest.fixture()
def book(tree):
    return NoteBook(tree)


def _hb(tmp_path, tree, book, reply="x"):
    from test_tasks_notes import _heartbeat
    return _heartbeat(tmp_path, tree, book, reply)


def test_a_question_master_let_go_is_not_written_again_when_a_chain_pauses_on_it(tmp_path, tree, book):
    note, _ = book.add("ask_master", "Which voice does he prefer?", by="heartbeat")
    assert book.set_status(note["note_id"], DROPPED, by="console", evidence="Master: let it go", what="Let go.")[0]
    hb = _hb(tmp_path, tree, book, "Only he knows.\nPROGRESS: not sure\nREADY: ask Master\nNEXT: Which voice does he prefer?")
    gid, _ = hb.ledger.add("Can Kokoro stream?", np.ones(16, dtype=np.float32) / 4, 0.6, why="notes")
    hb.ledger.close(gid, DONE, finding="Kokoro streams.", lesson="")
    hb.tick()
    assert hb.store.recent(1)[0]["ending"] == "paused"
    assert not [n for n in book.open_items() if n["kind"] == "ask_master"]


def test_a_thread_waiting_on_master_is_not_retaken(tmp_path, tree, book):
    hb = _hb(tmp_path, tree, book)
    t = time.time() - 7200
    for cid, key, ready, ended in (("chain_1_x", "memory-asked", "ask_master", t + 60),
                                   ("chain_2_x", "memory-open", "look_outside", t + 120)):
        hb.store.save({"chain_id": cid, "kind": "thread", "topic_key": key, "topic": f"Taking up again: {key}",
                       "seed": {}, "started_at": t, "ended_at": ended, "ending": "paused",
                       "steps": [{"step": 1, "thought": "hm", "ready": ready, "next_question": f"What about {key}?"}]})
    chain = hb._next_chain(time.time())
    assert chain.kind == "thread" and chain.topic_key == "memory-open"


def test_a_memorys_own_copy_is_not_a_connection(tmp_path, tree, book):
    hb = _hb(tmp_path, tree, book)
    seed = tree.add_summary("seed", "kokoro streams audio in small chunks", [], 1.0)
    copy = tree.add_summary("copy", "kokoro streams audio in small chunks", [], 1.0)
    other = tree.add_summary("other", "the vm swaps memory under heavy load", [], 1.0)
    assert float(tree.vector(seed) @ tree.vector(copy)) >= 0.9 > float(tree.vector(seed) @ tree.vector(other))
    chain = ThoughtChain(None, None, kind="wander", topic_key=f"memory-{seed}", topic="What comes back with: kokoro",
                         seed={"node_id": seed, "topic_node": seed, "story": "kokoro streams audio in small chunks"})
    got = hb._connection(chain, {"memories": [{"memory_id": copy, "title": "copy"}, {"memory_id": other, "title": "o"}]})
    assert got["with"] == other


def test_an_aha_on_a_notes_own_memory_goes_on_that_note(tmp_path, tree, book):
    hb = _hb(tmp_path, tree, book)
    gid, _ = tree.add_goal("the vm swaps memory under heavy load")
    note, _ = book.add("idea", "Kokoro and the swap", by="aha")
    chain = ThoughtChain(None, None, kind="wander", topic_key=f"memory-{note['node_id']}", topic="What comes back with: x",
                         seed={"node_id": note["node_id"], "topic_node": note["node_id"], "story": "s"})
    chain.history = [{"thought": "They are the same memory pressure.", "connection": {"with": gid, "verdict": "connects"}}]
    hb.active_chain = chain
    assert f"#{note['note_id']}" in hb._act_aha(None, "aha 1.00 >= 1.00")
    assert [n["note_id"] for n in book.open_items()] == [note["note_id"]]
    assert "connects with my memory" in book.get(note["note_id"])["line"]
    book.set_status(note["note_id"], STUCK, by="chain", what="couldn't work it out")
    assert "no new note" in hb._act_aha(None, "aha 1.00 >= 1.00") and len(book.open_items()) == 1
