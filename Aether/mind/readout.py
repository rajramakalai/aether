"""
Felt-state readout: which state of mind do the current hormones add up to?

The old matrix (`StateOfMindEngine.translate_chemicals_to_state`) compares *absolute* levels, so a
near-resting chemistry (pride, curiosity and bonding all sitting at their resting values) looks like
"Sublime Awe". This readout compares *deviation from rest*, and blends in a resting state of mind
(grounded equanimity) when the deviation is small, the way a calm mind feels calm.
"""
import math
from typing import Any, Dict, List

from core.state_of_mind import CANONICAL_STATES
from mind.affect import BASELINE, CHANNELS

REST_STATE = "equanimous_groundedness"
REST_DEVIATION = 0.25        # deviation magnitude at which the mind no longer reads as resting
TEMPERATURE = 0.18           # sharper than 0.25 so clear single emotions (e.g. contrition=0.46) clear DOMINANT_MIN while mixed leftovers still read calm
DOMINANT_MIN = 0.22          # below this the top state is too weak to name as the felt state


def _target_deviation(profile: Dict[str, float]) -> Dict[str, float]:
    tgt = {c: profile.get(c, BASELINE[c]) - BASELINE[c] for c in CHANNELS}   # unlisted channels: state does not care
    # The profiles were written as absolute levels, so most list pride below its resting 0.60 without meaning "less
    # pride". Read as deviations, raised pride then counted against every curious state but awe, and her ordinary
    # exploring mood (curious and a bit proud) read as "Sublime Awe" 59% of the time (2026-12-11: a tok/s benchmark
    # was "35% awe"). Low pride is not what any state is made of here; contrition, sorrow and the rest have their own
    # channels.
    tgt["pride"] = max(0.0, tgt["pride"])
    return tgt


def read_state(chemicals: Dict[str, float], top_k: int = 3, states=CANONICAL_STATES) -> List[Dict[str, Any]]:
    dev = {c: chemicals.get(c, BASELINE[c]) - BASELINE[c] for c in CHANNELS}
    dev_mag = math.sqrt(sum(v * v for v in dev.values()))
    scores: Dict[str, float] = {}
    for key, st in states.items():
        tgt = _target_deviation(st.chemical_profile)
        tgt_mag = math.sqrt(sum(v * v for v in tgt.values()))
        dot = sum(dev[c] * tgt[c] for c in CHANNELS)
        scores[key] = dot / (dev_mag * tgt_mag) if dev_mag > 1e-9 and tgt_mag > 1e-9 else 0.0
    exp = {k: math.exp(v / TEMPERATURE) for k, v in scores.items()}
    total = sum(exp.values())
    probs = {k: v / total for k, v in exp.items()}
    w = min(1.0, dev_mag / REST_DEVIATION)             # 0 = at rest, 1 = clearly moved
    probs = {k: w * p for k, p in probs.items()}
    probs[REST_STATE] = probs.get(REST_STATE, 0.0) + (1.0 - w)
    ranked = sorted(probs.items(), key=lambda kv: -kv[1])
    dominant = ranked[0][1] >= DOMINANT_MIN
    if not dominant:
        # A weak, mixed state is not a feeling worth naming; the mind defaults to its calm disposition.
        others = [kv for kv in ranked if kv[0] != REST_STATE]
        ranked = [(REST_STATE, 1.0 - others[0][1])] + others     # calm = how little stands out
    out = []
    for key, p in ranked[:top_k]:
        st = states[key]
        out.append({"key": key, "name": st.name, "icon": st.icon, "probability": round(p, 3),
                    "percentage": int(round(p * 100)), "guideline": st.linguistic_guideline,
                    "dominant": dominant})
    return out
