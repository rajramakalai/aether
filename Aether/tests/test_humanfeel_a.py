"""Her memory keeps up with the talk (2026-12-10): a long run of her own thinking no longer holds a conversation back
from being remembered, and it is remembered as when it happened; a model's reasoning is never her words; feelings from
her idle thinking stay out of a reply; Master's turn never waits on the hourly fade; her own new memory is found at once;
an idea she thought over enough is let go."""
import json
import time

import numpy as np
import pytest

from mind import memory_tree as tree_mod
from mind import notes as notes_mod
from mind import service as service_mod
from mind.events import Event, EventType, Origin, bears_on_the_talk, stream_window
from mind.memory_tree import MemoryTree
from mind.notes import DROPPED, NoteBook
from mind.writer import render_for_distiller


class Words:
    """Maps text to a vector by its words so similar texts are close and different ones are not."""
    embedder_id, dim = "fake-words", 16

    def embed(self, texts):
        out = []
        for t in texts:
            v = np.zeros(16, dtype=np.float32)
            for w in t.lower().split():
                v[abs(hash(w.strip(".,:'\"!?"))) % 16] += 1.0
            v += 0.01
            out.append(v / np.linalg.norm(v))
        return np.vstack(out)


GOOD = {"worth_keeping": True, "goal": "Alex starts a new role", "lesson": "Ask how the first week went",
        "actions": [{"action": "Master told me Alex starts at Acme Corp on Monday", "status": "SUCCESS",
                     "outcome": "I was glad for them", "lesson": "Alex is a colleague"}],
        "quotes": ["Alex starts at Acme Corp on Monday"]}


def _mind(tmp_path, monkeypatch, llm):
    emb = Words()
    monkeypatch.setattr(service_mod, "get_embedder", lambda: emb)
    monkeypatch.setattr("mind.embedder.get_embedder", lambda: emb)
    return service_mod.MindService(str(tmp_path / "t.db"), llm=llm)


@pytest.fixture()
def svc(tmp_path, monkeypatch):
    return _mind(tmp_path, monkeypatch, lambda p: json.dumps(GOOD))


@pytest.fixture()
def quiet(tmp_path, monkeypatch):
    return _mind(tmp_path, monkeypatch, None)


def test_a_long_run_of_her_own_thinking_no_longer_holds_back_the_talk_and_it_is_remembered_when_it_happened(svc):
    log, then = svc.events.log, time.time() - 3600
    for i in range(600):                         # more than one batch of log.after()
        log.append(Event(type=EventType.THOUGHT if i % 2 else EventType.MEMORY, origin=Origin.HINDBRAIN,
                         text=f"musing {i}", ts=then + i))
    talk = [Event(type=EventType.USER_SPEECH, origin=Origin.MASTER, text="My colleague Alex starts at Acme Corp on Monday.",
                  ts=then + 900),
            Event(type=EventType.SPEECH, origin=Origin.FOREBRAIN, text="That's lovely news, Master.", ts=then + 905)]
    for e in talk:
        log.append(e)
    svc._consolidate_in_background()
    end = time.time() + 30
    while svc._consolidating and time.time() < end:
        time.sleep(0.05)
    assert log.get_mark("consolidated_through", 0) == talk[-1].id
    goal = [n for n in map(svc.tree.get, svc.tree._gids) if n["text"] == GOOD["goal"]][0]
    assert goal["created_at"] == talk[0].ts                      # when it was said, not when it was distilled
    assert goal["quotes"] == ["Alex starts at Acme Corp on Monday"]
    assert [k["created_at"] for k in svc.tree.children(goal["node_id"])] == [talk[0].ts]


def test_a_models_reasoning_is_never_remembered_as_her_words(quiet):
    quiet.note(EventType.SPEECH, Origin.FOREBRAIN, "thought\nThe user is asking about my day.\nPlan: be brief.Fine.")
    quiet.note(EventType.THOUGHT, Origin.FOREBRAIN, "<think>He wants a short answer.</think>Starlings.", "chain_1_x")
    quiet.note(EventType.SPEECH, Origin.FOREBRAIN, "Thought about it more: I'd pick Go.")
    assert [e.text for e in quiet.events.recent()] == ["Thought about it more: I'd pick Go."]
    assert [e.text for e in quiet.events.log.recent(10)] == ["Thought about it more: I'd pick Go."]


def test_a_models_reasoning_already_stored_is_never_distilled():
    ev = lambda t, text: Event(type=t, origin=Origin.FOREBRAIN, text=text)
    rendered = render_for_distiller([ev(EventType.USER_SPEECH, "How was your day?"),
                                     ev(EventType.SPEECH, "thought\nThe user is asking about my day."),
                                     ev(EventType.SPEECH, "<think>Keep it short.</think>Calm."),
                                     ev(EventType.SPEECH, "Calm, mostly.")])
    assert rendered == "- Master said: How was your day?\n- I said: Calm, mostly."


def test_her_idle_feelings_stay_out_of_a_reply_and_only_her_latest_feeling_is_shown():
    ev = lambda t, ref, **meta: Event(type=t, origin=Origin.HINDBRAIN, text=ref, ref=ref, meta=meta)
    events = [ev(EventType.FEELING, "settled"), ev(EventType.FEELING, "awed"), ev(EventType.USER_SPEECH, "he"),
              ev(EventType.FEELING, "eager", in_talk=True), ev(EventType.SPEECH, "she"), ev(EventType.FEELING, "calm")]
    keep = bears_on_the_talk(lambda e: None, 0.78)
    assert [e.ref for e in stream_window(events, set(), 12, keep)] == ["he", "eager", "she"]
    assert [e.ref for e in stream_window(events, set(), 12)] == ["he", "she", "calm"]


def test_a_feeling_noted_in_a_turn_says_so_and_masters_turn_leaves_the_hourly_fade_to_her_idle_thinking(quiet,
                                                                                                    monkeypatch):
    real = quiet.felt
    monkeypatch.setattr(quiet, "felt", lambda top_k=3: [dict(f, dominant=True) for f in real(top_k)])
    faded = []
    monkeypatch.setattr(quiet.tree, "decay", lambda hours, keep=None: faded.append(hours))
    quiet._last_maintenance = time.time() - 2 * 3600
    quiet.surface("how was your morning", source=EventType.USER_SPEECH, origin=Origin.MASTER)
    assert faded == []                           # his turn never waits on it
    quiet._last_feeling = None
    quiet.surface("the sky over the harbour")    # her idle thinking: no source
    assert len(faded) == 1 and faded[0] >= 2.0   # the fade is by elapsed hours, so none of it is lost
    assert [e.meta["in_talk"] for e in quiet.events.recent(types=[EventType.FEELING])] == [True, False]


def test_her_own_new_memory_is_found_at_once_and_another_processes_within_the_check_interval(tmp_path):
    db, emb = str(tmp_path / "t.db"), Words()
    mine, explorer = MemoryTree(db, emb), MemoryTree(db, emb)
    mine.similarities(emb.embed(["warm up"])[0])              # the first check always runs
    g, _ = mine.add_goal("Alex starts at Acme Corp on Monday")
    assert mine.vector(g) is not None and g in mine.similarities(emb.embed(["Alex Acme"])[0])[0]
    o, _ = explorer.add_goal("Why starlings flock at dusk")
    assert mine.vector(o) is None                              # not looked for again within INDEX_CHECK_EVERY_S
    mine._sig_checked -= tree_mod.INDEX_CHECK_EVERY_S
    assert mine.vector(o) is not None and mine.vector(g) is not None


def test_an_idea_thought_over_enough_is_let_go_not_left_stuck(tmp_path, monkeypatch):
    monkeypatch.setenv("AETHER_TASKS_NOTES", "1")
    monkeypatch.setenv("AETHER_CHAINS_MEMORY", "1")
    book = NoteBook(MemoryTree(str(tmp_path / "t.db"), Words()))
    idea, _ = book.add("idea", "Why do starlings flock", by="aether")
    for i in range(notes_mod.MAX_ATTEMPTS):
        book.mark_checked(idea["note_id"], f"c{i}")
        out = book.after_chain(idea["note_id"], f"c{i}", "no_progress", "think_more", None, "nothing new")
    note = book.get(idea["note_id"])
    assert note["status"] == DROPPED and out == "let go: explored it enough"
    assert note["evidence"] == f"{notes_mod.MAX_ATTEMPTS} chains without getting anywhere"
    assert note["node_id"] not in book.open_node_ids()          # and it fades like any memory
