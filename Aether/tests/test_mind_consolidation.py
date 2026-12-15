"""Service-level consolidation: episode boundaries, retry when the model is down, emotional peak, chain fallback."""
import json
import sys
import time
from pathlib import Path

import pytest

AETHER_DIR = Path(__file__).resolve().parent.parent
if str(AETHER_DIR) not in sys.path:
    sys.path.insert(0, str(AETHER_DIR))

from mind.events import Event, EventType, Origin
from mind.service import MindService

GOOD = {"worth_keeping": True, "goal": "Restore the staging deploy", "lesson": "Run the migration before restarting",
        "actions": [{"action": "Ran the migration first", "status": "SUCCESS", "outcome": "Deploy came up",
                     "lesson": "Order matters"}],
        "quotes": ["staging host is demo-ai-stage"]}


@pytest.fixture(scope="module")
def svc(tmp_path_factory):
    s = MindService(str(tmp_path_factory.mktemp("c") / "t.db"), llm=lambda p: json.dumps(GOOD))
    return s


def drain(s):
    """Mark everything so far as consolidated, so each test starts clean."""
    last = s.events.log.recent(1)
    s.events.log.set_mark("consolidated_through", last[0].id if last else 0)
    s._next_consolidation_try = 0.0
    s._peak = {}


def old_events(s, n, age_s):
    for i in range(n):
        s.events.log.append(Event(type=EventType.USER_SPEECH, origin=Origin.MASTER, ts=time.time() - age_s,
                                  text=f"the staging host is demo-ai-stage, step {i}"))


def test_a_quiet_episode_is_distilled_and_marked_done(svc):
    drain(svc)
    old_events(svc, 4, age_s=500)
    assert svc.consolidate_pending() == "written"
    assert svc.consolidate_pending() == "nothing"
    goal = [n for n in map(svc.tree.get, svc.tree._gids) if n["text"] == "Restore the staging deploy"][0]
    assert goal["quotes"] == ["staging host is demo-ai-stage"] and len(goal["source_ref"]) == 4


def test_an_ongoing_conversation_waits_and_a_tiny_one_is_not_an_episode(svc):
    drain(svc)
    old_events(svc, 4, age_s=1)             # just happened: still going on
    assert svc.consolidate_pending() == "waiting"
    drain(svc)
    old_events(svc, 2, age_s=500)           # quiet but too short: not an episode, skipped so it cannot block the queue
    assert svc.consolidate_pending() == "skipped"


def test_when_the_model_is_down_events_stay_pending_then_get_written_on_retry(svc):
    drain(svc)
    old_events(svc, 4, age_s=500)
    good_llm = svc.writer.llm
    svc.writer.llm = lambda p: (_ for _ in ()).throw(TimeoutError())
    try:
        assert svc.consolidate_pending() == "failed"
        assert svc.consolidate_pending() == "waiting"          # backing off before the retry
    finally:
        svc.writer.llm = good_llm
    svc._next_consolidation_try = 0.0
    assert svc.consolidate_pending() == "written"


def test_the_emotional_peak_of_the_episode_becomes_the_memorys_charge(svc):
    drain(svc)
    svc.basin.chemicals["alarm"] = 0.9
    svc._note_peak()
    svc.basin.chemicals["alarm"] = 0.0           # the feeling passed before the episode was written
    old_events(svc, 4, age_s=500)
    assert svc.consolidate_pending() == "written"
    newest = svc.tree.get(svc.tree._ids[-1])
    assert newest["charge"].get("alarm", 0) >= 0.85


def test_chain_is_distilled_with_provenance_and_falls_back_when_no_model(svc):
    drain(svc)
    for i in range(3):
        svc.note(EventType.THOUGHT, Origin.FOREBRAIN, f"thinking about the deploy order, part {i}", "chain_test_1")
    assert svc.consolidate_chain("chain_test_1", "SUCCESS", "Deploy order", "Ran migration", "ok", "order matters") == "written"
    # second chain, model down -> stored as given, still with provenance
    for i in range(2):
        svc.note(EventType.THOUGHT, Origin.FOREBRAIN, f"cache invalidation puzzle, part {i}", "chain_test_2")
    good_llm = svc.writer.llm
    svc.writer.llm = None
    try:
        assert svc.consolidate_chain("chain_test_2", "FAILURE", "Cache invalidation puzzle", "Cleared everything",
                                     "still stale", "clearing everything is not a fix") == "fallback"
    finally:
        svc.writer.llm = good_llm
    goal = [n for n in map(svc.tree.get, svc.tree._gids) if n["text"] == "Cache invalidation puzzle"][0]
    assert len(goal["source_ref"]) == 2
    assert svc.tree.dead_ends_under(goal["node_id"])[0]["text"] == "Cleared everything"


def test_episodes_are_split_at_quiet_gaps_and_a_tiny_run_is_skipped(svc):
    drain(svc)
    # Episode A: three events a second apart, ten minutes ago. Then a long quiet gap. Then a lone stray event.
    for i in range(3):
        svc.events.log.append(Event(type=EventType.USER_SPEECH, origin=Origin.MASTER, ts=time.time() - 900 + i,
                                    text=f"the staging host is demo-ai-stage, run {i}"))
    svc.events.log.append(Event(type=EventType.USER_SPEECH, origin=Origin.MASTER, ts=time.time() - 300, text="hello"))
    before = svc.tree.count()
    assert svc.consolidate_pending() == "written"          # only episode A is distilled
    wrote = svc.tree.count() - before
    assert wrote >= 1
    assert svc.consolidate_pending() == "skipped"          # the lone event is too short to be an episode
    assert svc.consolidate_pending() == "nothing"
    assert svc.tree.count() == before + wrote


def test_failure_reason_is_recorded_for_diagnosis(svc):
    drain(svc)
    old_events(svc, 3, age_s=500)
    good = svc.writer.llm
    svc.writer.llm = lambda p: "sorry, I cannot produce JSON"
    try:
        assert svc.consolidate_pending() == "failed"
        assert "not JSON" in svc.writer.last_failure
    finally:
        svc.writer.llm = good
        svc._next_consolidation_try = 0.0


def test_chain_consolidation_runs_in_the_background_and_never_blocks(svc):
    drain(svc)
    import threading
    release = threading.Event()
    good = svc.writer.llm

    def slow_llm(prompt):
        release.wait(5)
        return good(prompt)

    svc.writer.llm = slow_llm
    try:
        for i in range(3):
            svc.note(EventType.THOUGHT, Origin.FOREBRAIN, f"async chain thought {i}", "chain_async_1")
        t0 = time.time()
        svc.consolidate_chain_async("chain_async_1", "SUCCESS", "Async goal", "act", "ok", "lesson")
        assert time.time() - t0 < 0.5, "must return immediately while the model is still busy"
        assert svc.wait_idle(0.2) is False
        release.set()
        assert svc.wait_idle(20) is True
    finally:
        svc.writer.llm = good
        release.set()
    assert any(svc.tree.get(g)["text"] == "Restore the staging deploy" for g in svc.tree._gids)   # GOOD stub's goal
