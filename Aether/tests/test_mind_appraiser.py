"""
Appraiser tests. The first group uses the real embedder (does zero-shot appraisal tell states apart?).
The second drives the loop with scripted distributions and a fake clock (impulse, habituation, cues).
"""
import sys
from pathlib import Path

import pytest

AETHER_DIR = Path(__file__).resolve().parent.parent
TESTS_DIR = Path(__file__).resolve().parent
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))
if str(AETHER_DIR) not in sys.path:
    sys.path.insert(0, str(AETHER_DIR))

from core.state_of_mind import CANONICAL_STATES
from mind.appraiser import AppraisalLoop, FastAppraiser, build_window
from mind.chemistry import Chemistry
from mind.embedder import get_embedder


# ---------------- real embedder: can it tell states apart? ----------------
@pytest.fixture(scope="module")
def appraiser():
    return FastAppraiser(get_embedder())


@pytest.mark.parametrize("text,expected", [
    ("The production server just crashed and customers are locked out, everything is failing!", "acute_alarm_dread"),
    ("Thank you so much, I really appreciate everything you do for me.", "relational_warmth"),
    ("My friend passed away this morning, I can't stop thinking about it.", "somber_sorrow"),
    ("Wait, I don't understand, who are you talking to? That doesn't make sense.", "perplexed_clarification"),
    ("I have been repeating the same thing for hours and I'm exhausted.", "cognitive_fatigue"),
    ("It is amazing that a mind can emerge from simple parts, it's almost poetic.", "awe_transcendence"),
])
def test_zero_shot_appraisal_picks_the_right_state(appraiser, text, expected):
    dist = appraiser.appraise(text)
    assert max(dist, key=dist.get) == expected, sorted(dist.items(), key=lambda kv: -kv[1])[:3]


def test_a_neutral_question_is_flat(appraiser):
    from mind.appraiser import NEUTRAL_KEY
    dist = appraiser.appraise("What time does the pharmacy close today?")
    assert dist[NEUTRAL_KEY] > max(dist[k] for k in appraiser.keys)    # "nothing stirring" wins outright


def test_window_shrinks_memory_share_when_iris_closes():
    gists = ["memory one", "memory two", "memory three"]
    assert build_window("now", gists, [], 1.0).count("memory") == 3
    assert build_window("now", gists, [], 0.2).count("memory") <= 1


# ---------------- scripted loop: impulse conversion ----------------
class Clock:
    def __init__(self): self.t = 1000.0
    def __call__(self): return self.t
    def advance(self, s): self.t += s


class ScriptedAppraiser:
    """Returns a fixed distribution per window text instead of calling a model."""
    def __init__(self, table):
        self.keys, self.states, self.table = list(CANONICAL_STATES), CANONICAL_STATES, table

    def appraise(self, window):
        top = self.table.get(window)
        if top is None:
            return {k: 1.0 / len(self.keys) for k in self.keys}
        rest = (1.0 - top[1]) / (len(self.keys) - 1)
        return {k: (top[1] if k == top[0] else rest) for k in self.keys}


def make(table):
    clk = Clock()
    chem = Chemistry(clock=clk)
    return AppraisalLoop(ScriptedAppraiser(table), chem, clock=clk), chem, clk


def test_alarming_window_raises_alarm_then_stops_injecting_when_nothing_changes():
    loop, chem, clk = make({"crash": ("acute_alarm_dread", 0.8)})
    loop.set_window("crash")
    clk.advance(0.25); first = loop.tick()
    assert chem.chemicals["alarm"] > 0.4 and first.impulse["alarm"] > 0.3
    levels = []
    for _ in range(6):             # the same situation re-read repeatedly must not keep stacking
        clk.advance(0.25); r = loop.tick(); levels.append(r.impulse.get("alarm", 0.0))
    assert levels[-1] < first.impulse["alarm"] * 0.25


def test_neutral_window_injects_nothing():
    loop, chem, clk = make({})
    loop.set_window("what time does the pharmacy close")
    before = dict(chem.chemicals)
    clk.advance(0.25); r = loop.tick()
    assert r.neutral and r.impulse == {}
    assert all(abs(chem.chemicals[k] - before[k]) < 1e-6 for k in before)


def test_reassurance_after_shock_fires_safe_cue_and_alarm_becomes_relief():
    loop, chem, clk = make({"crash": ("acute_alarm_dread", 0.8), "fixed": ("cathartic_relief", 0.7)})
    loop.set_window("crash"); clk.advance(0.25); loop.tick()
    alarm_before, sooth_before = chem.chemicals["alarm"], chem.chemicals["sooth"]
    loop.set_window("fixed"); clk.advance(1.0); r = loop.tick()
    assert "SAFE" in r.cues
    assert chem.chemicals["alarm"] < alarm_before - 0.2
    assert chem.chemicals["sooth"] > sooth_before + 0.2


def test_cue_has_a_cooldown():
    loop, chem, clk = make({"crash": ("acute_alarm_dread", 0.8), "fixed": ("cathartic_relief", 0.7)})
    loop.set_window("crash"); clk.advance(0.25); loop.tick()
    loop.set_window("fixed"); clk.advance(1.0); assert "SAFE" in loop.tick().cues
    chem.chemicals["alarm"] = 0.7                      # a second scare right after
    clk.advance(1.0); assert "SAFE" not in loop.tick().cues   # cooldown (10 s) still running
    clk.advance(15.0); chem.step_time(); chem.chemicals["alarm"] = 0.7   # a fresh scare after the cooldown
    assert "SAFE" in loop.tick().cues


# ---------------- held-out accuracy (guards against regressions and against example leakage) ----------------
def test_heldout_accuracy_with_examples_beats_descriptions_alone():
    from heldout_appraisal_set import HELDOUT
    from mind.state_examples import EXAMPLES
    leaked = {s for v in EXAMPLES.values() for s in v} & {t for _, t in HELDOUT}
    assert not leaked, f"held-out sentences copied into the examples: {leaked}"
    emb = get_embedder()

    def accuracy(use_examples):
        a = FastAppraiser(emb, use_examples=use_examples)
        hits = 0
        for want, text in HELDOUT:
            d = a.appraise(text)
            hits += max(d, key=d.get) == want
        return hits / len(HELDOUT)

    with_ex, without = accuracy(True), accuracy(False)
    assert with_ex >= 0.90, with_ex
    assert with_ex > without


def test_everyday_talk_reads_as_neutral_and_feeling_is_not_lost(appraiser):
    from heldout_appraisal_set import HELDOUT, HELDOUT_NEUTRAL
    from mind.appraiser import NEUTRAL_KEY
    from mind.state_examples import EXAMPLES, NEUTRAL_EXAMPLES
    assert not set(HELDOUT_NEUTRAL) & set(NEUTRAL_EXAMPLES), "held-out neutral sentences copied into the examples"
    m = appraiser.cfg.neutral_margin

    def neutral(d):
        top = max(d[k] for k in appraiser.keys)
        return top < m or d[NEUTRAL_KEY] > top

    assert sum(neutral(appraiser.appraise(t)) for t in HELDOUT_NEUTRAL) >= 9
    assert sum(neutral(appraiser.appraise(t)) for _, t in HELDOUT) == 0   # real feeling must never be flattened


def test_loop_treats_the_neutral_prototype_as_neutral_and_ignores_it_for_impulses():
    from mind.appraiser import NEUTRAL_KEY
    loop, chem, clk = make({})
    loop.appraiser.appraise = lambda w: {**{k: 0.01 for k in loop.appraiser.keys}, "perplexed_clarification": 0.2, NEUTRAL_KEY: 0.6}
    loop.set_window("what is the capital of australia")
    before = dict(chem.chemicals)
    clk.advance(0.25); r = loop.tick()
    assert r.neutral and r.impulse == {}
    assert all(abs(chem.chemicals[k] - before[k]) < 1e-6 for k in before)
