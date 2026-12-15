"""Feelings and behaviours (design doc 02): each owner rule, and why each behaviour fired. No models are called."""
import sys
from pathlib import Path

AETHER_DIR = Path(__file__).resolve().parent.parent
if str(AETHER_DIR) not in sys.path:
    sys.path.insert(0, str(AETHER_DIR))

import pytest

from mind.affect import BASELINE
from mind.chemistry import Chemistry
from mind.feelings import NOT_BUILT, FeelingLog, Feelings


class Clock:
    def __init__(self): self.t = 1000.0
    def __call__(self): return self.t
    def advance(self, s): self.t += s


@pytest.fixture
def world(tmp_path, monkeypatch):
    monkeypatch.delenv("AETHER_FEELINGS_V2", raising=False)
    clk = Clock()
    chem = Chemistry(clock=clk)
    feel = Feelings(lambda: chem, FeelingLog(str(tmp_path / "feelings_log.db")), clock=clk)
    return chem, feel, clk


def chain(verdict, **answers):
    return {"verdict": verdict, "reason": verdict, "answers": answers}


def test_curiosity_never_builds_fatigue(world):
    chem, _, clk = world
    for _ in range(40):
        chem.chemicals["curious"] = 1.0
        clk.advance(10); chem.step_time()
    assert chem.chemicals["fatigue"] < 1e-6


def test_switched_off_curiosity_builds_fatigue_as_before(world, monkeypatch):
    chem, _, clk = world
    monkeypatch.setenv("AETHER_FEELINGS_V2", "0")
    for _ in range(40):
        chem.chemicals["curious"] = 1.0
        clk.advance(10); chem.step_time()
    assert chem.chemicals["fatigue"] > 0.1


def test_strain_still_builds_fatigue(world):
    chem, _, clk = world
    for _ in range(40):
        chem.chemicals["alarm"] = 0.9; chem.chemicals["anger"] = 0.9
        clk.advance(10); chem.step_time()
    assert chem.chemicals["fatigue"] > 0.1


def test_rising_curiosity_lowers_fatigue(world):
    chem, _, _ = world
    chem.chemicals["fatigue"] = 0.5
    chem.add_charge({"curious": 0.2}, 1.0)
    assert chem.chemicals["fatigue"] == pytest.approx(0.5 - 0.5 * 0.2, abs=1e-3)


def test_rising_fatigue_lowers_curiosity_but_not_below_rest(world):
    chem, _, _ = world
    chem.chemicals["curious"] = BASELINE["curious"] + 0.1
    chem.add_charge({"fatigue": 0.1}, 1.0)
    assert chem.chemicals["curious"] == pytest.approx(BASELINE["curious"] + 0.05, abs=1e-3)
    chem.add_charge({"fatigue": 0.5}, 1.0)
    assert chem.chemicals["curious"] == pytest.approx(BASELINE["curious"], abs=1e-6)   # the floor (assumed)


def test_topic_change_halves_fatigue(world):
    chem, feel, _ = world
    chem.chemicals["fatigue"] = 0.4
    feel.on_topic_change("the clock", "dinner")
    assert chem.chemicals["fatigue"] == pytest.approx(0.2, abs=1e-3)
    row = feel.log.recent(1)[0]
    assert row["name"] == "topic change" and row["detail"]["fatigue_after"] == pytest.approx(0.2, abs=1e-3)


def test_no_progress_adds_fatigue_and_progress_lifts_curiosity(world):
    chem, feel, _ = world
    feel.on_verdict("chain", chain("no_progress"), {"ref": "c1"})
    assert chem.chemicals["fatigue"] == pytest.approx(0.15, abs=1e-3)
    before = chem.chemicals["curious"]
    feel.on_verdict("chain", chain("progress"), {"ref": "c1"})
    assert chem.chemicals["curious"] > before
    assert chem.chemicals["fatigue"] < 0.15                       # the rise in curiosity eased it


@pytest.mark.parametrize("verdict", ["unknown", "cannot_tell"])
def test_unknown_and_cannot_tell_move_nothing(world, verdict):
    chem, feel, _ = world
    before = dict(chem.chemicals)
    feel.on_verdict("chain", chain(verdict, contradicts_memory=0.9, rests_on_source=0.1), {})
    feel.on_verdict("connection", {"verdict": verdict}, {})
    assert chem.chemicals == before and feel.doubt() == 0.0 and feel.log.recent() == []


def test_aha_only_from_a_confirmed_connection(world):
    chem, feel, _ = world
    base = chem.chemicals["curious"]
    feel.on_verdict("connection", {"verdict": "no_connection", "reason": "no"}, {})
    assert chem.chemicals["curious"] == base and feel.signal("aha") == 0.0
    feel.on_verdict("connection", {"verdict": "connects", "reason": "yes"}, {})
    assert chem.chemicals["curious"] > base + 0.2 and feel.signal("aha") == 1.0


def test_surfacing_alone_gives_no_curiosity(world):
    chem, feel, _ = world
    base = chem.chemicals["curious"]
    feel.on_surfaced(3)
    assert chem.chemicals["curious"] <= base
    assert chem.chemicals["fatigue"] == pytest.approx(0.03, abs=1e-3)


def test_turns_and_steps_cost_effort(world):
    chem, feel, _ = world
    feel.on_reply_turn()
    feel.on_thought_step("c1")
    assert chem.chemicals["fatigue"] == pytest.approx(0.05, abs=1e-3)


def test_doubt_outlives_confusion(world):
    chem, feel, clk = world
    feel.on_verdict("chain", chain("no_progress", contradicts_memory=0.8, rests_on_source=0.9), {})
    assert feel.doubt() == pytest.approx(0.30, abs=1e-3)
    chem.chemicals["confusion"] = 0.6
    clk.advance(300); chem.step_time()
    assert chem.chemicals["confusion"] < 0.01                     # confusion is gone after five minutes
    assert feel.doubt() > 0.25                                    # doubt is not


def test_lingering_confusion_fires_stuck(world):
    chem, feel, clk = world
    chem.chemicals["confusion"] = 0.9
    feel.tick()
    assert chem.chemicals["fatigue"] < 1e-6                       # just confused, not yet lingering
    clk.advance(10); chem.chemicals["confusion"] = 0.9; feel.tick()
    clk.advance(11); chem.chemicals["confusion"] = 0.9; feel.tick()
    assert chem.chemicals["fatigue"] > 0.1
    assert any(r["name"] == "STUCK" for r in feel.log.recent())
    assert feel.doubt() > 0


def test_behaviour_fires_with_its_reason_and_unbuilt_action_does_nothing(world):
    chem, feel, clk = world
    chem.chemicals["fatigue"] = 0.7
    fired = feel.tick()
    assert [f["name"] for f in fired] == ["high fatigue"]
    assert fired[0]["reason"].startswith("fatigue 0.7") and fired[0]["outcome"] == NOT_BUILT
    row = feel.log.recent(1, kind="behaviour")[0]
    assert row["outcome"] == NOT_BUILT and row["detail"]["action"] == "stop_digging_then_ask_or_rest"
    assert feel.tick() == []                                      # cooldown
    clk.advance(601); chem.chemicals["fatigue"] = 0.7
    assert [f["name"] for f in feel.tick()] == ["high fatigue"]


def test_a_registered_action_runs(world):
    chem, feel, _ = world
    seen = []
    feel.register_action("stop_digging_then_ask_or_rest", lambda rule, why: seen.append(why) or "stopped")
    chem.chemicals["fatigue"] = 0.7
    assert feel.tick()[0]["outcome"] == "stopped" and seen


def test_switched_off_feelings_do_nothing(world, monkeypatch):
    chem, feel, _ = world
    monkeypatch.setenv("AETHER_FEELINGS_V2", "0")
    before = dict(chem.chemicals)
    feel.on_reply_turn(); feel.on_verdict("chain", chain("no_progress"), {})
    chem.chemicals["fatigue"] = 0.9
    assert feel.tick() is None and feel.log.recent() == []


def test_curiosity_never_drops_below_rest_so_iris_sees_no_extra_load(world):
    chem, feel, _ = world
    for _ in range(10):
        feel.on_verdict("chain", chain("no_progress"), {})
    assert chem.chemicals["curious"] >= BASELINE["curious"] - 1e-9
