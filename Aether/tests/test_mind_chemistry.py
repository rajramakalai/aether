"""Scripted-scenario tests for chemistry, iris, loop guard, events and memory deterioration (no models needed)."""
import sys
from pathlib import Path

AETHER_DIR = Path(__file__).resolve().parent.parent
if str(AETHER_DIR) not in sys.path:
    sys.path.insert(0, str(AETHER_DIR))

from mind.affect import BASELINE
from mind.chemistry import Chemistry
from mind.events import EventStream, EventType, Origin
from mind.iris import Iris, LoopGuard


class Clock:
    def __init__(self): self.t = 1000.0
    def __call__(self): return self.t
    def advance(self, s): self.t += s


def make():
    clk = Clock()
    return Chemistry(clock=clk), clk


def test_alarm_fades_fast_to_baseline():
    c, clk = make()
    c.inject_impulse({"alarm": 0.9})
    assert c.chemicals["alarm"] > 0.8
    clk.advance(200)
    c.step_time()
    assert c.chemicals["alarm"] < 0.05


def test_reassurance_cuts_alarm_and_transforms_into_relief():
    c, clk = make()
    c.inject_impulse({"alarm": 0.8})
    c.step_time()
    before = dict(c.chemicals)
    moved = c.apply_cue("SAFE")
    assert moved["alarm->sooth"] > 0.3
    assert c.chemicals["alarm"] < before["alarm"] - 0.3
    assert c.chemicals["sooth"] > before["sooth"] + 0.3


def test_conflicting_emotions_inhibit_each_other():
    c, clk = make()
    c.chemicals["anger"] = 0.8
    c.chemicals["bonding"] = 0.95
    alone, _ = make()
    alone.chemicals["anger"] = 0.8
    clk.advance(30); c.step_time()
    alone._clock.advance(30); alone.step_time()
    assert c.chemicals["anger"] < alone.chemicals["anger"]


def test_friction_resolved_becomes_pride():
    c, _ = make()
    c.chemicals["friction"] = 0.8
    pride_before = c.chemicals["pride"]
    c.apply_cue("RESOLVED")
    assert c.chemicals["pride"] > pride_before + 0.15
    assert c.chemicals["friction"] < 0.7


def test_injection_budget_stops_runaway_feedback():
    c, clk = make()
    for _ in range(50):
        c.inject_impulse({"alarm": 0.5, "anger": 0.5})
    total_above = sum(max(0.0, c.chemicals[k] - BASELINE[k]) for k in ("alarm", "anger"))
    assert total_above <= c.cfg.injection_budget_per_s + 0.05


def test_sustained_strain_builds_fatigue():
    c, clk = make()
    c.chemicals["alarm"] = 0.9
    c.chemicals["anger"] = 0.9
    start = c.chemicals["fatigue"]
    for _ in range(40):
        c.chemicals["alarm"] = 0.9; c.chemicals["anger"] = 0.9
        clk.advance(10); c.step_time()
    assert c.chemicals["fatigue"] > start + 0.1


def test_iris_closes_fast_under_overload_and_reopens_slowly():
    c, clk = make()
    iris = Iris(clock=clk)
    calm = iris.update(c.chemicals, [])
    assert not calm.locked and calm.top_k == 3
    for k in ("alarm", "anger", "pain", "friction", "sadness"):
        c.chemicals[k] = 0.9
    for _ in range(5):
        clk.advance(1)
        for _ in range(5): iris.note_resurface()
        locked = iris.update(c.chemicals, [1.0] * 7)
    assert locked.locked and locked.top_k == 1 and locked.gain_scale < 0.3 and locked.tau > 0.5
    # Calm returns, but the iris reopens only gradually.
    c2, _ = make()
    clk.advance(3)
    still = iris.update(c2.chemicals, [])
    assert still.overload > 0.3
    clk.advance(300)
    assert not iris.update(c2.chemicals, []).locked


def test_loop_guard_refractory_then_habituation():
    clk = Clock()
    g = LoopGuard(clock=clk)
    assert g.gain("m1") == 1.0
    clk.advance(5);   assert g.gain("m1") == 0.0          # refractory
    clk.advance(30);  assert g.gain("m1") == 0.5          # allowed again, habituated
    clk.advance(30);  assert g.gain("m1") == 0.25
    assert g.gain("m2") == 1.0                             # other memories unaffected


def test_events_are_typed_and_rendered_with_origin():
    s = EventStream()
    s.add(EventType.USER_SPEECH, Origin.MASTER, "do you remember the proxy bug?")
    s.add(EventType.MEMORY, Origin.HINDBRAIN, "websocket upgrade headers fix", ref="g_123")
    s.add(EventType.THOUGHT, Origin.FOREBRAIN, "that was the Nginx header thing <maybe>")
    out = s.render_recent()
    assert '<master_said origin="master">' in out
    assert '<surfaced_memory origin="on_its_own" ref="g_123">' in out
    assert '<my_thought origin="you">' in out and "&lt;maybe&gt;" in out
    assert [e.type for e in s.recent(types=[EventType.MEMORY])] == [EventType.MEMORY]
