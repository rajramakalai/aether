"""Doc 05: tasks and notes. Notes keep exact words; their status lives in their memory's versions; only evidence
closes one; open ones don't fade; promises are kept whatever she feels."""
import sys
import time
from pathlib import Path

import numpy as np
import pytest

AETHER_DIR = Path(__file__).resolve().parent.parent
if str(AETHER_DIR) not in sys.path:
    sys.path.insert(0, str(AETHER_DIR))

from mind import notes as notes_mod
from mind.memory_tree import MemoryTree
from mind.notes import DONE, DROPPED, OPEN, READY, STUCK, NoteBook


@pytest.fixture(autouse=True)
def notes_on(monkeypatch):
    monkeypatch.setenv("AETHER_TASKS_NOTES", "1")
    monkeypatch.setenv("AETHER_CHAINS_MEMORY", "1")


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


@pytest.fixture()
def tree(tmp_path):
    return MemoryTree(str(tmp_path / "mind_tree.db"), Embedder())


@pytest.fixture()
def book(tree):
    return NoteBook(tree, clock=Clock())


def test_a_note_keeps_exact_words_and_its_status_lives_in_its_memory(book, tree):
    note, why = book.add("promise", "Look into  why Kokoro stutters", by="aether", quote="Can you check that?")
    assert not why and note["words"] == "Look into why Kokoro stutters" and note["status"] == OPEN
    vs = tree.versions(note["node_id"])
    assert vs[0]["change"] == "task open" and tree.get(note["node_id"])["mass"] == 2.5


def test_unanswered_weighs_most_and_comes_first(book):
    book.add("idea", "Try streaming in smaller chunks", by="aether")
    book.add("unanswered", "What is the VM's real disk speed?", by="aether")
    assert [n["kind"] for n in book.open_items()][0] == "unanswered"


def test_only_evidence_closes_and_only_master_closes_a_promise(book):
    note, _ = book.add("promise", "Think about the voice", by="aether")
    assert book.set_status(note["note_id"], DONE, by="conversation", evidence="")[0] is False
    assert book.set_status(note["note_id"], DONE, by="chain", evidence="chain x")[0] is False
    ok, _ = book.set_status(note["note_id"], DONE, by="conversation", evidence='Master said: "thanks"', what="told him")
    assert ok and book.get(note["note_id"])["status"] == DONE


def test_a_closed_task_keeps_its_history(book, tree):
    note, _ = book.add("task", "Summarise the call log", by="aether")
    book.note_progress(note["note_id"], "found the table", by="conversation")
    book.set_status(note["note_id"], DONE, by="console", evidence="Master in the console: done", what="sent it")
    changes = [v["change"] for v in tree.versions(note["node_id"])]
    assert changes == ["task open", "task open", "task done"]
    assert "Done: sent it" in tree.get(note["node_id"])["essence"]


def test_recall_does_not_change_the_status(book, tree):
    note, _ = book.add("promise", "Check the swap", by="aether")
    for _ in range(5):
        tree.recall(note["node_id"])
    assert book.get(note["note_id"])["status"] == OPEN


def test_open_notes_do_not_fade_and_closed_ones_do(book, tree):
    note, _ = book.add("promise", "Look into it", by="aether")
    tree.decay(100.0, keep=book.open_node_ids())
    assert tree.get(note["node_id"])["mass"] == 2.5
    book.set_status(note["note_id"], DROPPED, by="conversation", evidence="Master: never mind", what="he let it go")
    tree.decay(100.0, keep=book.open_node_ids())
    assert tree.get(note["node_id"])["mass"] < 2.5


def test_the_idle_check_waits_then_picks_the_weightiest(book):
    book.add("idea", "An idea", by="aether")
    book.add("unanswered", "A question", by="aether")
    assert book.due_for_check() is None                       # not in the first minutes
    book.clock.t += notes_mod.FIRST_CHECK_AFTER_S + 1
    assert book.due_for_check()["kind"] == "unanswered"


def test_after_enough_tries_she_owes_master_an_honest_answer(book):
    note, _ = book.add("unanswered", "Why did the GPU helper fail?", by="aether")
    for i in range(notes_mod.MAX_ATTEMPTS):
        book.mark_checked(note["note_id"], f"c{i}")
        out = book.after_chain(note["note_id"], f"c{i}", "no_progress", "think_more", None, "no idea")
    assert book.get(note["note_id"])["status"] == STUCK and "honest" in out


def test_a_chain_that_finds_something_makes_it_ready_but_does_not_close_it(book):
    note, _ = book.add("promise", "Find the cause", by="aether")
    book.after_chain(note["note_id"], "c1", "done", "act", None, "it was the swap")
    assert book.get(note["note_id"])["status"] == READY
    idea, _ = book.add("idea", "Explore chunking", by="aether")
    book.after_chain(idea["note_id"], "c2", "done", "act", None, "explored")
    assert book.get(idea["note_id"])["status"] == DONE        # her own thinking may close only an idea


def test_marks_are_taken_out_and_acted_on_only_with_master(book):
    reply = "Sure, I'll keep that. [[note task: compare the two voices]]"
    clean, done = notes_mod.take_marks(reply, "compare the voices later", False, book)
    assert clean == "Sure, I'll keep that." and done == [] and book.open_items() == []
    clean, done = notes_mod.take_marks(reply, "compare the voices later", True, book)
    assert done[0]["ok"] and book.open_items()[0]["words"] == "compare the two voices"
    nid = done[0]["id"]
    clean, done = notes_mod.take_marks(f"Done. [[note done {nid}: compared them]]", "did you?", True, book)
    assert done[0]["ok"] and book.get(nid)["status"] == DONE


def test_the_promise_guard_writes_down_what_she_said(book):
    assert notes_mod.promise_in("Let me think about it, Master.") is not None
    assert notes_mod.promise_in("If you like, I'll look into it?") is None
    out = notes_mod.guard_promise("Hmm... let me think about it.", "What should we do about the VM?", [], book)
    assert out["ok"] and book.open_items()[0]["kind"] == "promise"


def test_unsaid_notes_stay_few(book):
    for i in range(notes_mod.MAX_UNSAID + 2):
        book.add("unsaid", f"point number {i} that he did not hear at all", by="what master heard")
    assert len([n for n in book.open_items() if n["kind"] == "unsaid"]) == notes_mod.MAX_UNSAID


def test_the_prompt_block_shows_open_notes_with_ids(book):
    note, _ = book.add("promise", "Check the swap", by="aether")
    xml = notes_mod.prompt_block(book, True)
    assert f'id="{note["note_id"]}"' in xml and "[[note done ID" in xml


def test_switched_off_nothing_is_written_and_marks_are_only_removed(book, monkeypatch):
    monkeypatch.setenv("AETHER_TASKS_NOTES", "0")
    assert book.add("task", "x", by="aether")[0] is None
    clean, done = notes_mod.take_marks("ok [[note task: x]]", "", True, book)
    assert clean == "ok" and done == [] and notes_mod.prompt_block(book, True) == ""
    assert book.open_node_ids() == set()


def test_a_kept_note_from_master_reads_as_kept(book, tree):
    g, _ = tree.add_goal("Master asked me to remember: the router password is on the fridge")
    a = tree.add_action(g, "Kept it as a note", "SUCCESS")
    note, _ = book.add("note", "the router password is on the fridge", by="master", node_id=a)
    assert note["status"] == "kept"


# ---- the heartbeat: the idle check, the unease action, questions for Master ------------------------------------------
def _heartbeat(tmp_path, tree, book, reply):
    from test_chains_memory import Bus, Mind
    from core.conscious_heartbeat import ConsciousHeartbeatEngine
    from core.thought_trace_store import ThoughtTraceStore
    from explorer.ledger import GoalLedger
    from mind.chains import ChainStore
    mind = Mind(tree)
    mind.notes = book
    hb = ConsciousHeartbeatEngine(Bus(), ledger=GoalLedger(str(tmp_path / "explorer.db"), "test"), mind=mind,
                                  llm=lambda m, **k: {"success": True, "content": reply, "model": "m", "latency_ms": 1.0},
                                  trace_store=ThoughtTraceStore(tmp_path / "traces.db"),
                                  judge=lambda *a, **k: {"verdict": "progress", "reason": "r", "answers": {}},
                                  chains=True, chain_store=ChainStore(str(tmp_path / "chains.db")),
                                  summary_llm=lambda m: {"found_anything": True, "established": ["it was the swap"],
                                                         "tried_and_failed": [], "still_unknown": [], "next": "",
                                                         "essence": "e"},
                                  connect=lambda *a, **k: {"verdict": "unknown"})
    hb._ask_next_v2 = lambda chain, q: None
    return hb


def test_the_idle_check_thinks_over_an_open_promise_and_makes_it_ready(tmp_path, tree, book):
    note, _ = book.add("promise", "Find why the VM swaps", by="aether")
    book.clock.t += notes_mod.FIRST_CHECK_AFTER_S + 1
    hb = _heartbeat(tmp_path, tree, book, "It is the swap.\nPROGRESS: yes\nREADY: act\nNEXT: none")
    hb.clock = book.clock
    hb.tick()
    rec = hb.store.recent(1)[0]
    assert rec["kind"] == "task" and rec["topic_key"] == f"task-{note['note_id']}"
    assert book.get(note["note_id"])["status"] == READY and book.get(note["note_id"])["attempts"] == 1


def test_unease_returns_her_to_an_open_promise(tmp_path, tree, book):
    note, _ = book.add("promise", "Think about the voice", by="aether")
    hb = _heartbeat(tmp_path, tree, book, "Hmm.\nPROGRESS: no\nREADY: think more\nNEXT: none")
    out = hb.mind.feelings.actions["return_to_open_promise"](None, "unease 0.30 >= 0.25")
    assert f"#{note['note_id']}" in out
    hb.tick()
    assert hb.active_chain.kind == "task"


def test_a_chain_paused_to_ask_master_leaves_its_question_as_a_note(tmp_path, tree, book):
    hb = _heartbeat(tmp_path, tree, book, "Only he knows.\nPROGRESS: not sure\nREADY: ask Master\nNEXT: Which voice does he prefer?")
    from explorer.ledger import DONE as LEDGER_DONE
    gid, _ = hb.ledger.add("Can Kokoro stream?", np.ones(16, dtype=np.float32) / 4, 0.6, why="notes")
    hb.ledger.close(gid, LEDGER_DONE, finding="Kokoro streams.", lesson="")
    hb.tick()
    asked = [n for n in book.open_items() if n["kind"] == "ask_master"]
    assert asked and asked[0]["words"] == "Which voice does he prefer?" and asked[0]["chain_id"]


def test_a_question_let_go_is_not_written_again_by_a_chain_that_asked_it(tmp_path, tree, book):
    note, _ = book.add("ask_master", "Which voice does he prefer?", by="heartbeat")
    assert book.set_status(note["note_id"], DROPPED, by="console", evidence="Master: let it go", what="Let go.")[0]
    hb = _heartbeat(tmp_path, tree, book, "x")
    t = time.time() - 7200
    hb.store.save({"chain_id": "chain_2_x", "kind": "thread", "topic_key": "reply-t2", "topic": "Taking up again: hi",
                   "seed": {}, "started_at": t, "ended_at": t + 60, "ending": "paused",
                   "steps": [{"step": 1, "thought": "hm", "ready": "ask_master",
                              "next_question": "which voice does he prefer?"}]})
    hb._link_asked_chains()
    assert not [n for n in book.open_items() if n["kind"] == "ask_master"]


def test_a_thread_on_a_note_asks_through_that_note_and_then_waits(tmp_path, tree, book):
    note, _ = book.add("idea", "Why the VM swaps", by="aha")
    hb = _heartbeat(tmp_path, tree, book, "Only he knows.\nPROGRESS: not sure\nREADY: ask Master\nNEXT: Which voice does he prefer?")
    t = time.time() - 7200
    hb.store.save({"chain_id": "chain_1_x", "kind": "task", "topic_key": f"task-{note['note_id']}",
                   "topic": "Something I wrote down (idea to explore): Why the VM swaps",
                   "seed": {"note_id": note["note_id"], "note_kind": "idea", "words": note["words"], "story": "s"},
                   "started_at": t, "ended_at": t + 60, "ending": "paused", "steps": [{"step": 1, "thought": "hm"}]})
    hb.tick()
    assert hb.store.recent(1)[0]["kind"] == "thread"
    hb._link_asked_chains()
    assert [n["note_id"] for n in book.open_items()] == [note["note_id"]]     # no new note for Master
    n = book.get(note["note_id"])
    assert n["status"] == READY and "Which voice does he prefer?" in n["line"]
    nxt = hb._next_chain(time.time() + 3 * 3600)                              # it waits on Master now
    assert nxt is None or nxt.kind != "thread"


def test_a_conversation_chain_taken_up_again_is_her_own_thinking(tmp_path, tree, book):
    hb = _heartbeat(tmp_path, tree, book, "x")
    t = time.time() - 7200
    hb.store.save({"chain_id": "chain_1_x", "kind": "recheck_reply", "topic_key": "reply-t1",
                   "topic": "Going back over what I told Master: hi", "seed": {"conversation": True, "reply": "hi"},
                   "started_at": t, "ended_at": t + 60, "ending": "paused", "steps": [{"step": 1, "thought": "hm"}]})
    for chain in (hb._thread_chain(hb.store.get("chain_1_x")), hb._recheck_chain({"chain_id": "chain_1_x"})):
        assert "conversation" not in chain.seed and chain.seed["reply"] == "hi"
