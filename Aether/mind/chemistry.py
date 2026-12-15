"""
Chemistry: the simulated hormone pool, with fast fading, mutual inhibition and
transformation between emotions.

`Chemistry` is a drop-in subclass of `core.endocrine_basin.EndocrineBasin`, so the
heartbeat, the cockpit and the old code keep working (`.chemicals`, `step_time`,
`inject_impulse`, `get_snapshot`). What it adds:

  - every channel relaxes to its baseline with its own time constant (config.tau_s)
  - conflicting emotions suppress each other (config.inhibitions)
  - an appraisal cue (SAFE, RESOLVED, OWN_ERROR, ...) turns part of one emotion into
    another (config.transformations)
  - fatigue accrues from sustained alarm, anger and curiosity (with feelings v2, doc 02: from alarm and anger only;
    rising curiosity lowers fatigue, rising fatigue lowers curiosity down to her resting level, and a topic change
    halves fatigue)
  - a per-second budget caps total injection, so no feedback loop can run away

Time is explicit: pass a `clock` callable to make behaviour deterministic in tests.
"""
import math
import time
from typing import Callable, Dict, List, Optional, Tuple

from core.endocrine_basin import EndocrineBasin
from mind.affect import BASELINE
from mind.config import DEFAULT, ChemistryConfig
from mind.feelings import feelings_v2

MAX_SUBSTEP_S = 1.0
MAX_SUBSTEPS = 60


class Chemistry(EndocrineBasin):
    def __init__(self, cfg: ChemistryConfig = DEFAULT.chemistry, clock: Callable[[], float] = time.time):
        super().__init__()
        self.cfg = cfg
        self._clock = clock
        self.last_update_time = clock()
        self._injections: List[Tuple[float, float]] = []   # (time, amount) within the last second

    # ---- helpers -----------------------------------------------------------------
    def activation(self, channel: str) -> float:
        """How far a channel is above its resting level (equanimity counts its absolute level)."""
        c = self.chemicals[channel]
        return c if channel == "equanimity" else max(0.0, c - BASELINE[channel])

    def _clamp(self) -> None:
        for k, v in self.chemicals.items():
            self.chemicals[k] = max(0.0, min(1.0, v))

    # ---- time ----------------------------------------------------------------------
    def step_time(self, current_time: Optional[float] = None) -> Dict[str, float]:
        now = self._clock() if current_time is None else current_time
        dt = max(0.0, now - self.last_update_time)
        self.last_update_time = now
        if dt > 0:
            steps = min(MAX_SUBSTEPS, max(1, int(math.ceil(dt / MAX_SUBSTEP_S))))
            h = dt / steps
            v2 = feelings_v2()
            for _ in range(steps):
                self._substep(h, v2)
        self._clamp()
        return dict(self.chemicals)

    def _substep(self, h: float, v2: bool = False) -> None:
        ch = self.chemicals
        # 1. Relax toward baseline.
        for name, tau in self.cfg.tau_s.items():
            base = BASELINE[name]
            ch[name] = base + (ch[name] - base) * math.exp(-h / tau)
        # 2. Mutual inhibition, computed from levels before any change this substep.
        levels = {name: self.activation(name) for name in ch}
        # As a suppressor a channel counts only what is raised above its resting level: a resting mind must not
        # add suppression on top of the fading that is already in the time constants.
        raised = {name: max(0.0, ch[name] - BASELINE[name]) for name in ch}
        for rule in self.cfg.inhibitions:
            drop = rule.strength * self.cfg.inhibition_rate * raised[rule.suppressor] * levels[rule.suppressed] * h
            floor = 0.0 if rule.suppressed == "equanimity" else BASELINE[rule.suppressed]
            ch[rule.suppressed] = max(floor, ch[rule.suppressed] - drop)
        # 3. Fatigue accrues from sustained strain. Feelings v2 (doc 02): curiosity never builds fatigue.
        strain = levels["alarm"] + levels["anger"] + (0.0 if v2 else levels["curious"])
        ch["fatigue"] += self.cfg.fatigue_accrual_rate * strain * h

    # ---- input ---------------------------------------------------------------------
    def _budget_scale(self, total: float) -> float:
        now = self._clock()
        self._injections = [(t, a) for t, a in self._injections if now - t < 1.0]
        if total <= 0:
            return 1.0
        left = max(0.0, self.cfg.injection_budget_per_s - sum(a for _, a in self._injections))
        scale = min(1.0, left / total)
        self._injections.append((now, total * scale))
        return scale

    # ---- doc 02: curiosity and fatigue move each other ----------------------------------
    def _levels(self) -> Tuple[float, float]:
        return self.chemicals["curious"], self.chemicals["fatigue"]

    def _cross(self, before: Tuple[float, float]) -> None:
        """After a change: a rise in curiosity lowers fatigue, a rise in fatigue lowers curiosity. Curiosity never goes
        below her resting level this way (Master kept that floor as final on 8 Dec 2026). Applied once, so it cannot
        echo."""
        if not feelings_v2():
            return
        d_cur = self.chemicals["curious"] - before[0]
        d_fat = self.chemicals["fatigue"] - before[1]
        if d_cur > 0:
            self.chemicals["fatigue"] = max(0.0, self.chemicals["fatigue"] - self.cfg.curious_eases_fatigue * d_cur)
        if d_fat > 0:
            floor = BASELINE["curious"]
            if self.chemicals["curious"] > floor:
                self.chemicals["curious"] = max(floor, self.chemicals["curious"] - self.cfg.fatigue_dampens_curious * d_fat)

    def scale_fatigue(self, factor: float) -> Tuple[float, float]:
        """Doc 02: a topic change halves fatigue. Returns (before, after)."""
        self.step_time()
        before = self.chemicals["fatigue"]
        self.chemicals["fatigue"] = max(0.0, min(1.0, before * factor))
        return before, self.chemicals["fatigue"]

    def inject_impulse(self, impulse: Dict[str, float], weight: float = 1.0):
        """Basin-compatible entry point; the injection budget is applied first."""
        self.step_time()
        before = self._levels()
        total = sum(max(0.0, v) for v in impulse.values()) * weight
        scale = self._budget_scale(total)
        scaled = {k: v * scale for k, v in impulse.items()}
        out = super().inject_impulse(scaled, weight)
        self._cross(before)
        return out

    def add_charge(self, charge: Dict[str, float], strength: float) -> Dict[str, float]:
        """Adds a (possibly signed) memory charge, under the same budget. Returns what was applied."""
        self.step_time()
        before = self._levels()
        total = sum(max(0.0, v) for v in charge.values()) * strength   # only raising a channel spends budget
        scale = self._budget_scale(total)
        applied = {}
        for name, v in charge.items():
            if name in self.chemicals:
                delta = v * strength * scale
                self.chemicals[name] = max(0.0, min(1.0, self.chemicals[name] + delta))
                applied[name] = delta
        self._cross(before)
        return applied

    # ---- transformation ------------------------------------------------------------
    def apply_cue(self, cue: str) -> Dict[str, float]:
        """
        An appraisal cue converts part of a source emotion into a target emotion.
        Returns {"source->target": amount_moved}. Amounts are computed from the
        activation before the cue, so two rules on one source do not compound.
        """
        self.step_time()
        before = self._levels()
        moves = [(r.source, r.target, r.fraction * self.activation(r.source))
                 for r in self.cfg.transformations if r.cue == cue]
        drained: Dict[str, float] = {}
        report: Dict[str, float] = {}
        for src, dst, amount in moves:
            drained[src] = drained.get(src, 0.0) + amount
            self.chemicals[dst] = min(1.0, self.chemicals[dst] + amount)
            report[f"{src}->{dst}"] = round(amount, 4)
        for src, amount in drained.items():
            floor = 0.0 if src == "equanimity" else BASELINE[src]
            self.chemicals[src] = max(floor, self.chemicals[src] - amount)
        self._cross(before)
        return report
