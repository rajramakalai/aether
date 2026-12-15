"""
Iris: overload contracts attention, and the loop guard stops emotional spirals.

Overload L in [0, 1] blends emotional deviation, how full the active-memory buffer
is, and how often memories keep resurfacing. The iris closes quickly and reopens
slowly (hysteresis). A narrower iris means: fewer, only strongly relevant memories;
less memory emotion injected; a smaller appraisal window.

LoopGuard limits how often one memory may inject emotion: a refractory period, then
geometric habituation for repeats.
"""
import math
import time
from dataclasses import dataclass
from typing import Callable, Dict, List

from mind.affect import BASELINE
from mind.config import DEFAULT, IrisConfig


@dataclass
class IrisState:
    overload: float        # smoothed L
    tau: float             # current aperture, tau_open..tau_locked
    gain_scale: float      # multiply memory affect injection by this (1 open, 0 closed)
    top_k: int             # how many memories may surface
    window_scale: float    # share of the appraisal window given to memories (1 open, small when locked)
    locked: bool


def _smoothstep(x: float, lo: float, hi: float) -> float:
    t = max(0.0, min(1.0, (x - lo) / (hi - lo)))
    return t * t * (3.0 - 2.0 * t)


class Iris:
    def __init__(self, cfg: IrisConfig = DEFAULT.iris, clock: Callable[[], float] = time.time):
        self.cfg = cfg
        self._clock = clock
        self._L = 0.0
        self._t = clock()
        self._resurfaced: List[float] = []

    def note_resurface(self) -> None:
        """Call whenever a memory surfaces that was already active or recently active."""
        self._resurfaced.append(self._clock())

    def _emotion_load(self, chemicals: Dict[str, float]) -> float:
        dev = sum(abs(chemicals[c] - BASELINE[c]) for c in chemicals if c != "equanimity")
        dev += max(0.0, BASELINE["equanimity"] - chemicals["equanimity"])
        return min(1.0, dev / 2.0)

    def update(self, chemicals: Dict[str, float], active_activations: List[float]) -> IrisState:
        cfg, now = self.cfg, self._clock()
        dt = max(0.0, now - self._t)
        self._t = now
        self._resurfaced = [t for t in self._resurfaced if now - t <= cfg.resurface_window_s]
        raw = (cfg.w_emotion * self._emotion_load(chemicals)
               + cfg.w_memory * min(1.0, sum(active_activations) / cfg.memory_capacity)
               + cfg.w_resurface * min(1.0, len(self._resurfaced) / cfg.resurface_norm))
        rate = cfg.attack_per_s if raw > self._L else cfg.release_per_s
        self._L += (raw - self._L) * (1.0 - math.exp(-rate * dt)) if dt > 0 else 0.0
        closed = _smoothstep(self._L, cfg.ramp_lo, cfg.ramp_hi)
        return IrisState(
            overload=round(self._L, 4),
            tau=cfg.tau_open + (cfg.tau_locked - cfg.tau_open) * closed,
            gain_scale=1.0 - closed,
            top_k=max(1, round(3 - 2 * closed)),
            window_scale=1.0 - 0.8 * closed,
            locked=closed > 0.5,
        )


class LoopGuard:
    """Gain in [0, 1] for a memory about to inject emotion; 0 inside its refractory period."""

    def __init__(self, cfg: IrisConfig = DEFAULT.iris, clock: Callable[[], float] = time.time):
        self.cfg = cfg
        self._clock = clock
        self._history: Dict[str, List[float]] = {}

    def gain(self, node_id: str) -> float:
        now = self._clock()
        recent = [t for t in self._history.get(node_id, []) if now - t <= self.cfg.habituation_window_s]
        if recent and now - recent[-1] < self.cfg.refractory_s:
            self._history[node_id] = recent
            return 0.0
        g = self.cfg.habituation_factor ** len(recent)
        self._history[node_id] = recent + [now]
        return g
