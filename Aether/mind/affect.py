"""
Affect plumbing for the v2 hindbrain.

A memory stores a *charge*: the felt state at encoding minus the resting
baseline. When the memory surfaces, a scaled copy of its charge is added to the
live endocrine basin, so the emotion is inherited from experience instead of
being computed from the text.
"""
from typing import Dict

from core.endocrine_basin import EndocrineBasin

BASELINE: Dict[str, float] = dict(EndocrineBasin().chemicals)
CHANNELS = list(BASELINE)


def charge_from(chemicals: Dict[str, float]) -> Dict[str, float]:
    """Felt state -> signed charge relative to baseline (near-zero entries dropped)."""
    out = {c: round(chemicals.get(c, BASELINE[c]) - BASELINE[c], 4) for c in CHANNELS}
    return {c: v for c, v in out.items() if abs(v) >= 0.01}


def apply_charge(basin: EndocrineBasin, charge: Dict[str, float], strength: float) -> None:
    """Adds strength * charge to the basin's chemicals, clamped to [0, 1]."""
    basin.step_time()
    for ch, v in charge.items():
        if ch in basin.chemicals:
            basin.chemicals[ch] = max(0.0, min(1.0, basin.chemicals[ch] + strength * v))


def congruence(mood: Dict[str, float], charge: Dict[str, float]) -> float:
    """
    Mood-congruent recall weight in [0.5, 1.5]: a memory whose charge points the
    same way as the current deviation from baseline is easier to recall.
    """
    dev = {c: mood.get(c, BASELINE[c]) - BASELINE[c] for c in CHANNELS}
    dot = sum(dev[c] * charge.get(c, 0.0) for c in CHANNELS)
    nd = sum(v * v for v in dev.values()) ** 0.5
    nc = sum(v * v for v in charge.values()) ** 0.5
    if nd < 1e-6 or nc < 1e-6:
        return 1.0
    return 1.0 + 0.5 * dot / (nd * nc)
