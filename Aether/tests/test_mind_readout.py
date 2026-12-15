import sys
from pathlib import Path

AETHER_DIR = Path(__file__).resolve().parent.parent
if str(AETHER_DIR) not in sys.path:
    sys.path.insert(0, str(AETHER_DIR))

from mind.affect import BASELINE
from mind.readout import read_state


def chem(**over):
    c = dict(BASELINE)
    c.update(over)
    return c


def top(c):
    return read_state(c)[0]["key"]


def test_a_resting_mind_reads_as_grounded_equanimity():
    assert top(chem()) == "equanimous_groundedness"
    assert read_state(chem())[0]["probability"] > 0.9


def test_slightly_stirred_mind_still_reads_calm():
    assert top(chem(curious=0.55, pride=0.62)) == "equanimous_groundedness"


def test_shock_reads_as_alarm_family():
    assert top(chem(alarm=0.9, friction=0.5, pain=0.4, equanimity=0.3)) in ("acute_alarm_dread", "vigilant_caution")


def test_relief_reads_as_relief_or_warmth():
    assert top(chem(sooth=0.8, equanimity=0.9, bonding=0.85)) in ("cathartic_relief", "relational_warmth")


def test_grief_reads_as_sorrow():
    assert top(chem(sadness=0.85, pain=0.5, bonding=0.8, equanimity=0.4)) == "somber_sorrow"


def test_pride_and_mastery():
    assert top(chem(pride=0.95, equanimity=0.7, curious=0.5)) == "technical_mastery"


def test_weak_mixed_state_reads_as_calm_and_is_not_dominant():
    # Real chemistry from a live run after "the handshake is finally up, thank you": many small leftovers.
    weak = read_state(chem(alarm=0.11, anger=0.13, friction=0.16, fatigue=0.07, sadness=0.05, contrition=0.09,
                           sooth=0.15, confusion=0.1, equanimity=0.49, bonding=0.6))
    assert weak[0]["key"] == "equanimous_groundedness" and weak[0]["dominant"] is False
    assert weak[0]["probability"] > 0.8


def test_clear_state_is_dominant():
    assert read_state(chem(alarm=0.9, friction=0.5, pain=0.4, equanimity=0.3))[0]["dominant"] is True
