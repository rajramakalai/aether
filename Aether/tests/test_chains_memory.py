"""Docs 03+04: chains that last, end, get summed up and come back; memories reshaped with their whole record kept,
and guilt only on evidence."""
import sys
import time
from pathlib import Path

import numpy as np
import pytest

AETHER_DIR = Path(__file__).resolve().parent.parent
if str(AETHER_DIR) not in sys.path:
    sys.path.insert(0, str(AETHER_DIR))

from core.conscious_heartbeat import ConsciousHeartbeatEngine, ThoughtChain
from core.thought_trace_store import ThoughtTraceStore
from explorer.ledger import DONE, GoalLedger
from mind.chains import ChainStore, summarise, wander_seed
from mind.memory_tree import MemoryTree


@pytest.fixture(autouse=True)
def chains_on(monkeypatch):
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


@pytest.fixture()
def tree(tmp_path):
    return MemoryTree(str(tmp_path / "mind_tree.db"), Embedder())


# ---- doc 04: reshaping -------------------------------------------------------------------------------------------
def test_reshaping_keeps_the_original_action_and_every_version(tree):
    g, _ = tree.add_goal("Does she have a clock?")
    a = tree.add_action(g, "Asserted a date and time", "SUCCESS", "Gave a definite answer", "Always sound certain")
    tree.reshape(a, lesson="Say the time only when I have it", by="owner_rule", evidence="She never lies", reason="r1")
    tree.reshape(a, lesson="Say where the time comes from", by="master", evidence="He said so", reason="r2")
    node = tree.get(a)
    assert node["text"] == "Asserted a date and time"            # the action is never changed
    vs = tree.versions(a)
    assert [v["version"] for v in vs] == [1, 2, 3]
    assert vs[0]["change"] == "original" and vs[0]["lesson"] == "Always sound certain"
    assert all(v["text"] == "Asserted a date and time" for v in vs)
    assert len(tree.timeline(a)) == 2


def test_restoring_is_a_new_version_not_an_erasure(tree):
    g, _ = tree.add_goal("A topic")
    tree.resolve_goal(g, "first lesson")
    tree.reshape(g, essence="A rewritten summary", by="chain summary", reason="x")
    v = tree.restore(g, 1, reason="undo", by="owner")
    assert v == 3 and len(tree.versions(g)) == 3 and tree.get(g)["essence"] in ("", None)


def test_only_the_essence_is_embedded(tree):
    g, _ = tree.add_goal("Kokoro streaming")
    tree.reshape(g, essence="Kokoro streams in small chunks", by="chain summary", reason="x")
    want = Embedder().embed(["Kokoro streams in small chunks"])[0]
    assert np.allclose(tree.vector(g), want)


def test_a_revised_lesson_keeps_the_old_one_and_a_finding_correction_is_marked(tree):
    g, _ = tree.add_goal("Q")
    tree.resolve_goal(g, "old lesson")
    tree.add_action(g, "Read a paper", "SUCCESS", "Contradicts what I learned: it is the other way round", "new")
    tree.resolve_goal(g, "new lesson (Updated; I used to think: old lesson)")
    vs = tree.versions(g)
    assert vs[0]["lesson"] == "old lesson" and vs[-1]["change"] == "corrected by a finding"
    assert [r["node_id"] for r in tree.unfelt_corrections()] == [g]


def test_switched_off_nothing_is_versioned(tree, monkeypatch):
    monkeypatch.setenv("AETHER_CHAINS_MEMORY", "0")
    g, _ = tree.add_goal("Q")
    tree.resolve_goal(g, "a")
    tree.resolve_goal(g, "b")
    assert tree.versions(g) == []


# ---- doc 04: guilt -------------------------------------------------------------------------------------------------
class Log:
    def __init__(self):
        self.rows = []

    def add(self, *a, **kw):
        self.rows.append(a)


class Chem:
    def __init__(self):
        self.chemicals = {"contrition": 0.0, "pride": 0.0, "equanimity": 0.5, "anger": 0.0, "fatigue": 0.0,
                          "curious": 0.5}
        self.cues = []

    def apply_cue(self, cue):
        self.cues.append(cue)
        return {}

    def add_charge(self, charge, strength):
        for k, v in charge.items():
            self.chemicals[k] += v * strength

    def step_time(self, *a):
        pass

    def inject_impulse(self, impulse, weight=1.0):
        pass


class GuiltMind:
    def __init__(self, tree):
        import threading
        self.tree, self.basin, self._lock = tree, Chem(), threading.RLock()
        self.feelings = type("F", (), {"log": Log()})()


def test_guilt_needs_evidence(tree):
    from mind.reshaping import feel_guilt_and_reshape
    mind = GuiltMind(tree)
    g, _ = tree.add_goal("Q")
    res = feel_guilt_and_reshape(mind, [{"node_id": g, "lesson": "x"}], by="a passing thought", evidence="", why="w")
    assert not res["done"] and tree.versions(g) == [] and mind.basin.chemicals["contrition"] == 0.0


def test_guilt_reshapes_then_settles(tree):
    from mind.reshaping import feel_guilt_and_reshape
    mind = GuiltMind(tree)
    g, _ = tree.add_goal("Q")
    tree.resolve_goal(g, "assert a time")
    res = feel_guilt_and_reshape(mind, [{"node_id": g, "lesson": "admit what I lack"}], by="owner_rule",
                                 evidence="She never lies", why="I sounded certain without a clock")
    assert res["done"] and tree.get(g)["lesson"] == "admit what I lack"
    assert mind.basin.cues == ["OWN_ERROR", "REPAIRED"] and mind.basin.chemicals["contrition"] > 0
    assert tree.versions(g)[-1]["evidence"] == "She never lies"


def test_overseer_evidence_cannot_reshape_a_lived_memory(tree):
    from mind.reshaping import feel_guilt_and_reshape
    mind = GuiltMind(tree)
    g, _ = tree.add_goal("Q")
    res = feel_guilt_and_reshape(mind, [{"node_id": g, "essence": "e"}], by="overseer", evidence="e", why="w",
                                 lived=False)
    assert not res["done"]


# ---- doc 03: chains --------------------------------------------------------------------------------------------------
def test_summary_skips_when_nothing_was_found_and_fails_honestly():
    rec = {"topic": "t", "steps": [{"step": 1, "thought": "x"}], "ending": "no_progress"}
    assert summarise(rec, [], lambda m: None)["status"] == "failed"
    assert summarise(rec, [], lambda m: {"found_anything": False})["status"] == "skipped"
    s = summarise(rec, [], lambda m: {"found_anything": True, "established": ["a"], "tried_and_failed": ["b"],
                                      "still_unknown": [], "next": "n", "essence": "e"})
    assert s["status"] == "written" and s["tried_and_failed"] == ["b"]


def test_the_summary_never_sees_the_overseer():
    seen = []
    rec = {"topic": "t", "steps": [{"step": 1, "thought": "x", "claim": "yes",
                                    "overseer": {"verdict": "no_progress", "reason": "SECRET"}}], "ending": "paused"}
    summarise(rec, [], lambda m: seen.append(m) or None)
    assert "SECRET" not in str(seen) and "no_progress" not in str(seen)


def test_wandering_leaves_out_recent_seeds_and_her_own_summaries(tree):
    a, _ = tree.add_goal("alpha beta")
    b, _ = tree.add_goal("gamma delta")
    tree.add_summary("My own summary, from thinking over: x", "essence", [], 5.0)
    import random
    picks = {wander_seed(tree, [f"memory-{a}"], random.Random(i))["node_id"] for i in range(20)}
    assert picks == {b}


class Bus:
    def emit(self, *a):
        pass


class Mind:
    def __init__(self, tree):
        import threading
        self.tree, self.embedder, self.basin, self._lock = tree, tree.embedder, Chem(), threading.RLock()
        self.fatigue = 0.0
        mind = self

        class Feel:
            log = Log()

            def __init__(self):
                self.actions = {}

            def register_action(self, name, fn):
                self.actions[name] = fn

            def signal(self, name):
                return mind.fatigue if name == "fatigue" else 0.0

            def doubt(self):
                return 0.0
        self.feelings = Feel()

    def surface(self, text):
        return {"story_xml": "", "felt_xml": "", "memories": []}

    def note(self, *a, **kw):
        pass

    def progress(self, chain_id, thought):
        return {"outcome": "DEEPENING_INSIGHT", "dopamine_delta": -0.04, "is_impasse": False, "novelty": 0.5}

    def felt(self):
        return []

    def forget_chain(self, cid):
        pass

    def _story(self, node):
        return node["text"]


def make(tmp_path, tree, replies, verdict="progress"):
    led = GoalLedger(str(tmp_path / "explorer.db"), "test")
    gid, _ = led.add("Can Kokoro stream?", np.ones(16, dtype=np.float32) / 4, 0.6, why="release notes")
    led.close(gid, DONE, finding="Kokoro streams in 120 ms chunks.", lesson="Turn streaming on.")
    calls = []

    def llm(messages, **kw):
        calls.append(messages)
        return {"success": True, "content": replies[min(len(calls) - 1, len(replies) - 1)], "model": "m",
                "latency_ms": 1.0}
    hb = ConsciousHeartbeatEngine(Bus(), ledger=led, mind=Mind(tree), llm=llm,
                                  trace_store=ThoughtTraceStore(tmp_path / "traces.db"),
                                  judge=lambda *a, **k: {"verdict": verdict, "reason": "r", "answers": {}},
                                  chains=True, chain_store=ChainStore(str(tmp_path / "chains.db")),
                                  summary_llm=lambda m: {"found_anything": True, "established": ["it streams"],
                                                         "tried_and_failed": [], "still_unknown": ["latency"],
                                                         "next": "measure it", "essence": "Kokoro streams."},
                                  connect=lambda *a, **k: {"verdict": "unknown"})
    hb._ask_next_v2 = lambda chain, q: None
    return hb, calls


def test_act_ends_the_chain_done_and_writes_her_summary_memory(tmp_path, tree):
    hb, _ = make(tmp_path, tree, ["It streams.\nPROGRESS: yes, new\nREADY: act\nNEXT: none"])
    hb.tick()
    rec = hb.store.recent(1)[0]
    assert rec["ending"] == "done" and rec["steps"][0]["claim_vs_verdict"] == "agrees"
    node = tree.get(rec["summary_node_id"])
    assert node["synthetic"] == 1 and node["essence"] == "Kokoro streams." and node["mass"] == 1.5


def test_the_old_limit_is_a_review_point_and_the_hard_cap_holds(tmp_path, tree):
    hb, _ = make(tmp_path, tree, ["Deeper.\nPROGRESS: yes\nREADY: think more\nNEXT: none"])
    for _ in range(12):
        hb.tick()
    first = hb.store.recent(50)[-1]
    assert len(first["steps"]) == hb.cfg.hard_cap and first["ending"] == "paused"


def test_fatigue_ends_the_chain_at_the_review_point(tmp_path, tree):
    hb, _ = make(tmp_path, tree, ["Deeper.\nPROGRESS: yes\nREADY: think more\nNEXT: none"])
    hb.mind.fatigue = 0.9
    for _ in range(3):
        hb.tick()
    rec = hb.store.recent(1)[0]
    assert rec["ending"] == "paused" and "tired" in rec["end_reason"]


def test_no_progress_leaves_a_dead_end_mark_and_a_restart_carries_on(tmp_path, tree):
    hb, _ = make(tmp_path, tree, ["Hmm.\nPROGRESS: no\nREADY: think more\nNEXT: none"], verdict="no_progress")
    hb.tick()
    cid = hb.active_chain.chain_id
    hb2, _ = make(tmp_path, tree, ["Hmm.\nPROGRESS: no\nREADY: think more\nNEXT: none"], verdict="no_progress")
    hb2.store = hb.store
    hb2.tick()
    assert hb2.active_chain.chain_id == cid and hb2.active_chain.step == 2


def test_the_stop_digging_action_stops_the_chain_and_rests(tmp_path, tree):
    hb, _ = make(tmp_path, tree, ["Deeper.\nPROGRESS: yes\nREADY: think more\nNEXT: Is it fast?"])
    hb.tick()
    out = hb.mind.feelings.actions["stop_digging_then_ask_or_rest"](None, "fatigue 0.70 >= 0.60")
    assert "stop" in out
    assert hb.tick() is None and hb.store.recent(1)[0]["ending"] == "paused"
    assert hb.resting.startswith("resting")


def test_switched_off_it_is_the_old_three_step_script(tmp_path, tree, monkeypatch):
    monkeypatch.setenv("AETHER_CHAINS_MEMORY", "0")
    hb, _ = make(tmp_path, tree, ["A thought."])
    hb.v2 = False
    hb.tick()
    assert isinstance(hb.active_chain, ThoughtChain) and hb.active_chain.total_steps == 3


def test_stacked_kind_words_come_off_a_topic_and_out_of_a_memory():
    from mind.chains import bare_topic, untangle
    assert bare_topic("Taking up again: Re-checking: What comes back with: why the sky is blue") == "why the sky is blue"
    assert untangle("Taking up again: Something I wrote down (idea to explore): Re-checking: why the sky is blue"
                    ) == "Taking up again: why the sky is blue"
    assert untangle('Re-checking: blue "Something I wrote down (idea to expl" It is still open.'
                    ) == 'Re-checking: blue "" It is still open.'


def test_the_stream_shows_a_memory_once_and_not_one_recalled_beside_it():
    from mind.events import Event, EventType, Origin, stream_window
    m = lambda ref: Event(type=EventType.MEMORY, origin=Origin.SYSTEM, text=ref, ref=ref)
    events = [m("a"), m("b"), m("a"), m("c")]
    assert [e.ref for e in stream_window(events, {"c"}, 12)] == ["b", "a"]
    assert [e.ref for e in stream_window(events, set(), 2)] == ["a", "c"]


def test_a_reply_sees_only_her_own_moments_that_bear_on_the_talk():
    from mind.events import Event, EventType, Origin, bears_on_the_talk, stream_window
    ev = lambda t, ref, **meta: Event(type=t, origin=Origin.SYSTEM, text=ref, ref=ref, meta=meta)
    events = [ev(EventType.USER_SPEECH, "he"), ev(EventType.MEMORY, "near"), ev(EventType.MEMORY, "far"),
              ev(EventType.THOUGHT, "chain_1_x"), ev(EventType.THOUGHT, "chain_2_x", about_the_talk=True),
              ev(EventType.SPEECH, "she")]
    keep = bears_on_the_talk(lambda e: {"near": 0.85, "far": 0.66}.get(e.ref), 0.78)
    assert [e.ref for e in stream_window(events, set(), 12, keep)] == ["he", "near", "chain_2_x", "she"]
