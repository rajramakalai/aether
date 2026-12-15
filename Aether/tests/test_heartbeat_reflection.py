"""Her idle thoughts are about what she actually found out, given only the finding and her memories; with nothing new
she stays quiet, a failed model call is not a thought, and the question she arrives at goes on her list."""
import sys
import time
from pathlib import Path

import numpy as np
import pytest

AETHER_DIR = Path(__file__).resolve().parent.parent
if str(AETHER_DIR) not in sys.path:
    sys.path.insert(0, str(AETHER_DIR))

from core.conscious_heartbeat import MAX_STEPS, QUIET_AFTER_MASTER_S, ConsciousHeartbeatEngine
from core.thought_trace_store import ThoughtTraceStore
from explorer.ledger import DONE, OPEN, GoalLedger

NOW = time.time()


class Basin:
    chemicals = {"curious": 0.5}

    def step_time(self):
        pass

    def inject_impulse(self, impulse, weight=1.0):
        pass


class Embedder:
    embedder_id = "test"

    def embed(self, texts):
        return np.stack([np.eye(4, dtype=np.float32)[len(t) % 4] for t in texts])


class Mind:
    def __init__(self, circular=False):
        self.embedder, self.basin, self.circular, self.notes = Embedder(), Basin(), circular, []

    def surface(self, text):
        return {"story_xml": "<memory>I asked about Kokoro last week.</memory>", "felt_xml": ""}

    def note(self, *a, **kw):
        self.notes.append(a)

    def progress(self, chain_id, thought):
        return {"outcome": "CIRCULAR_REPETITION" if self.circular else "DEEPENING_INSIGHT", "dopamine_delta": -0.05,
                "is_impasse": self.circular, "novelty": 0.4}

    def felt(self):
        return [{"key": "analytical_focus", "probability": 0.7}]


class Bus:
    def __init__(self):
        self.events = []

    def emit(self, kind, data):
        self.events.append((kind, data))


def scripted(*replies):
    calls = []

    def llm(messages, **kw):
        calls.append(messages)
        reply = replies[min(len(calls) - 1, len(replies) - 1)]
        return {"success": bool(reply), "content": reply or "", "model": "test-model", "latency_ms": 5.0,
                "error": None if reply else "all providers down"}
    llm.calls = calls
    return llm


@pytest.fixture()
def world(tmp_path):
    led = GoalLedger(str(tmp_path / "explorer.db"), "test")
    gid, _ = led.add("Can Kokoro stream?", np.ones(4, dtype=np.float32) / 2, 0.6, why="release from GitHub: Kokoro 1.2")
    led.close(gid, DONE, finding="Kokoro 1.2 streams audio in 120 ms chunks.", lesson="Turn streaming on.")
    led.file_under(gid, "self")
    return led, gid, ThoughtTraceStore(tmp_path / "traces.db")


def engine(world, llm, mind=None):
    led, gid, store = world
    return ConsciousHeartbeatEngine(Bus(), ledger=led, mind=mind or Mind(), llm=llm, clock=lambda: NOW, trace_store=store)


def test_she_thinks_over_a_real_finding_with_only_what_she_found_and_remembers(world):
    llm = scripted("This means I could speak sooner.", "It does not say how it runs on Windows.",
                   "Streaming looks worth trying.\nNEXT: Does Kokoro streaming work on Windows?")
    hb = engine(world, llm)
    thoughts = [hb.tick() for _ in range(MAX_STEPS)]
    assert thoughts[0] == "This means I could speak sooner." and thoughts[2] == "Streaming looks worth trying."
    prompt = llm.calls[0][1]["content"]
    assert "Kokoro 1.2 streams audio in 120 ms chunks." in prompt and "Grow into myself" in prompt
    assert "I asked about Kokoro last week." in prompt                  # her own memories, nothing else
    assert "Do not add facts" in llm.calls[0][0]["content"]
    led, gid, store = world
    asked = [g for g in led.goals((OPEN,)) if g["question"] == "Does Kokoro streaming work on Windows?"]
    assert asked and asked[0]["parent_id"] == gid                       # the next question is a real follow-up
    assert hb.active_chain.is_completed and hb.tick() is None           # thought over once, then quiet


def test_with_nothing_new_or_while_master_talks_she_stays_quiet(world, tmp_path):
    led = GoalLedger(str(tmp_path / "empty.db"), "test")
    llm = scripted("anything")
    hb = ConsciousHeartbeatEngine(Bus(), ledger=led, mind=Mind(), llm=llm, clock=lambda: NOW,
                                  trace_store=ThoughtTraceStore(tmp_path / "t.db"))
    assert hb.tick() is None and hb.resting == "nothing new to think over" and not llm.calls
    hb2 = engine(world, llm)
    hb2.interrupt_with_stimulus("hey Aether")
    assert hb2.tick() is None and hb2.resting == "attending to Master"
    hb2.last_master_time = NOW - QUIET_AFTER_MASTER_S - 1
    assert hb2.tick() == "anything"


def test_a_failed_model_call_is_not_recorded_as_a_thought(world):
    led, gid, store = world
    hb = engine(world, scripted(None))
    assert hb.tick() is None
    assert store.get_stats()["total_traces"] == 0


def test_going_in_circles_ends_the_train_of_thought_without_a_question(world):
    led, gid, store = world
    hb = engine(world, scripted("Same thought.\nNEXT: Something?"), mind=Mind(circular=True))
    hb.tick()
    assert hb.active_chain.is_completed and hb.active_chain.is_impasse
    assert led.goals((OPEN,)) == []


def test_a_thought_leaves_reasoning_models_room_to_answer(world):
    budgets = []

    def llm(messages, **kw):
        budgets.append(kw["max_tokens"])
        return {"success": True, "content": "A thought.", "model": "test-model", "latency_ms": 5.0}
    engine(world, llm).tick()
    assert budgets == [1000]            # 250 went entirely on their reasoning: no reply, two models wasted per step


@pytest.fixture(autouse=True)
def the_fixed_script(monkeypatch):
    """These tests describe the fixed three-step script, kept when doc 03+04 is switched off."""
    monkeypatch.setenv("AETHER_CHAINS_MEMORY", "0")
