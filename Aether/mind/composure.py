"""
Composure: one inner body, per-person held feelings, shared fatigue, and slow guest residue.

Her inner Chemistry is `self`: every cause enters it unchanged so the heartbeat, rest,
behaviours, iris and cockpit keep reading her whole person. Next to it run shadow Chemistry
copies:
  - `common`: shared causes only (effort, tasks, her own thinking, ambient).
  - `views[person]`: shared causes plus that person's own causes (`"master"` always exists).

A thread-local `caused_by(person)` context manager attributes mutations without leaking across
pooled threads. Fatigue is one body: synced from inner to every shadow after every operation.
Guests leave a slow residue (peak held share, 6 h half-life on wall time) that returns at
`return_gain` (0.5) when they speak again after at least `return_after_s` (300 s), is consumed
and replaced on return, and softens on calming cues under that person's attribution.

When only the owner (`"master"`) and shared causes (`None`) occur, `views["master"]` receives
the exact same operations with the exact same frozen per-operation timestamp as inner, so solo
behaviour is identical bit for bit.
"""
from contextlib import contextmanager
import threading
import time
from typing import Callable, Dict, List, Optional, Tuple

from mind.chemistry import Chemistry
from mind.config import DEFAULT, ChemistryConfig, ComposureConfig


class Composure(Chemistry):
    def __init__(
        self,
        cfg: ChemistryConfig = DEFAULT.chemistry,
        clock: Callable[[], float] = time.time,
        comp_cfg: ComposureConfig = DEFAULT.composure,
        wall: Callable[[], float] = time.time,
    ):
        self._real_clock = clock
        self._wall = wall
        self.comp_cfg = comp_cfg
        self._lock = threading.RLock()
        self._tls = threading.local()
        self._in_op = False
        t0 = clock()
        self._op_now: Optional[float] = t0
        try:
            super().__init__(cfg=cfg, clock=self._effective_clock)
            self.common = Chemistry(cfg=cfg, clock=self._effective_clock)
            self.views: Dict[str, Chemistry] = {
                "master": Chemistry(cfg=cfg, clock=self._effective_clock),
            }
        finally:
            self._op_now = None
        self.residue: Dict[str, Dict[str, Tuple[float, float]]] = {}
        self.last_spoke: Dict[str, float] = {}

    def _effective_clock(self) -> float:
        return self._op_now if self._op_now is not None else self._real_clock()

    # ---- attribution ---------------------------------------------------------------
    @contextmanager
    def caused_by(self, person: Optional[str]):
        """Tag mutations on this thread as caused by `person` (None / "" = shared)."""
        prev = getattr(self._tls, "who", None)
        self._tls.who = person or None
        try:
            yield
        finally:
            self._tls.who = prev

    def _current_who(self) -> Optional[str]:
        return getattr(self._tls, "who", None)

    def _eligible_residue(self, person: Optional[str]) -> bool:
        if not person or person == "unknown":
            return False
        if person == "master" and not self.comp_cfg.residue_for_owner:
            return False
        return True

    def _ensure_view(self, person: str) -> Chemistry:
        v = self.views.get(person)
        if v is None:
            v = Chemistry(cfg=self.cfg, clock=self._effective_clock)
            v.chemicals = dict(self.common.chemicals)
            v.last_update_time = self.common.last_update_time
            v._injections = list(self.common._injections)
            self.views[person] = v
        return v

    def _targets(self, who: Optional[str]) -> List[Chemistry]:
        if who is None:
            return [self.common, *self.views.values()]
        return [self._ensure_view(who)]

    # ---- synchronized stepping, fatigue & residue ----------------------------------
    def _step_all(self, now: float) -> None:
        Chemistry.step_time(self, now)
        self.common.step_time(now)
        for v in self.views.values():
            v.step_time(now)

    def _sync_fatigue(self) -> None:
        fat = self.chemicals["fatigue"]
        self.common.chemicals["fatigue"] = fat
        for v in self.views.values():
            v.chemicals["fatigue"] = fat

    def _update_residue(self) -> None:
        wnow = self._wall()
        hl = max(1.0, float(self.comp_cfg.residue_half_life_s))
        for p, view in self.views.items():
            if not self._eligible_residue(p):
                continue
            res = self.residue.setdefault(p, {})
            for ch in self.comp_cfg.residue_channels:
                share = max(0.0, view.chemicals[ch] - self.common.chemicals[ch])
                if ch in res:
                    prev_r, prev_t = res[ch]
                    dt_w = max(0.0, wnow - prev_t)
                    decayed = prev_r * (0.5 ** (dt_w / hl))
                else:
                    decayed = 0.0
                val = max(decayed, share)
                if val > 1e-9:
                    res[ch] = (val, wnow)
                else:
                    res.pop(ch, None)

    def _after_op(self) -> None:
        self._sync_fatigue()
        self._update_residue()

    # ---- Chemistry overrides -------------------------------------------------------
    def step_time(self, current_time: Optional[float] = None) -> Dict[str, float]:
        if self._in_op:
            return Chemistry.step_time(self, self._op_now if current_time is None else current_time)
        with self._lock:
            now = self._real_clock() if current_time is None else current_time
            prev_op, prev_in = self._op_now, self._in_op
            self._op_now, self._in_op = now, True
            try:
                self._step_all(now)
                self._after_op()
                return dict(self.chemicals)
            finally:
                self._op_now, self._in_op = prev_op, prev_in

    def scale_fatigue(self, factor: float) -> Tuple[float, float]:
        with self._lock:
            now = self._real_clock()
            prev_op, prev_in = self._op_now, self._in_op
            self._op_now, self._in_op = now, True
            try:
                self._step_all(now)
                out = Chemistry.scale_fatigue(self, factor)
                who = self._current_who()
                for t in self._targets(who):
                    t.scale_fatigue(factor)
                self._after_op()
                return out
            finally:
                self._op_now, self._in_op = prev_op, prev_in

    def inject_impulse(self, impulse: Dict[str, float], weight: float = 1.0):
        with self._lock:
            now = self._real_clock()
            prev_op, prev_in = self._op_now, self._in_op
            self._op_now, self._in_op = now, True
            try:
                self._step_all(now)
                out = Chemistry.inject_impulse(self, impulse, weight)
                who = self._current_who()
                if self._eligible_residue(who):
                    self.last_spoke.setdefault(who, self._wall())
                for t in self._targets(who):
                    t.inject_impulse(impulse, weight)
                self._after_op()
                return out
            finally:
                self._op_now, self._in_op = prev_op, prev_in

    def add_charge(self, charge: Dict[str, float], strength: float) -> Dict[str, float]:
        with self._lock:
            now = self._real_clock()
            prev_op, prev_in = self._op_now, self._in_op
            self._op_now, self._in_op = now, True
            try:
                self._step_all(now)
                out = Chemistry.add_charge(self, charge, strength)
                who = self._current_who()
                if self._eligible_residue(who):
                    self.last_spoke.setdefault(who, self._wall())
                for t in self._targets(who):
                    t.add_charge(charge, strength)
                self._after_op()
                return out
            finally:
                self._op_now, self._in_op = prev_op, prev_in

    def add_charge_each(self, fn: Callable[[Dict[str, float]], Dict[str, float]]) -> Dict[str, float]:
        """Compute per-basin impulse via `fn(chem)` so each view gets its own counterfactual gap."""
        with self._lock:
            now = self._real_clock()
            prev_op, prev_in = self._op_now, self._in_op
            self._op_now, self._in_op = now, True
            try:
                self._step_all(now)
                inner_imp = fn(self.chemicals)
                out = Chemistry.add_charge(self, inner_imp, 1.0) if inner_imp else {}
                who = self._current_who()
                if self._eligible_residue(who):
                    self.last_spoke.setdefault(who, self._wall())
                for t in self._targets(who):
                    t_imp = fn(t.chemicals)
                    if t_imp:
                        t.add_charge(t_imp, 1.0)
                self._after_op()
                return out
            finally:
                self._op_now, self._in_op = prev_op, prev_in

    def apply_cue(self, cue: str) -> Dict[str, float]:
        with self._lock:
            now = self._real_clock()
            prev_op, prev_in = self._op_now, self._in_op
            self._op_now, self._in_op = now, True
            try:
                self._step_all(now)
                report = Chemistry.apply_cue(self, cue)
                who = self._current_who()
                for t in self._targets(who):
                    t.apply_cue(cue)
                if self._eligible_residue(who) and who in self.residue:
                    wnow = self._wall()
                    hl = max(1.0, float(self.comp_cfg.residue_half_life_s))
                    fracs: Dict[str, float] = {}
                    for r in self.cfg.transformations:
                        if r.cue == cue:
                            fracs[r.source] = fracs.get(r.source, 0.0) + r.fraction
                    res = self.residue[who]
                    for src, frac in fracs.items():
                        if src in res:
                            prev_r, prev_t = res[src]
                            decayed = prev_r * (0.5 ** (max(0.0, wnow - prev_t) / hl))
                            kept = decayed * max(0.0, 1.0 - frac)
                            if kept > 1e-9:
                                res[src] = (kept, wnow)
                            else:
                                res.pop(src, None)
                self._after_op()
                return report
            finally:
                self._op_now, self._in_op = prev_op, prev_in

    # ---- views & return ------------------------------------------------------------
    def chemicals_for(self, person: Optional[str] = "master") -> Dict[str, float]:
        """What `person` meets. `None` returns inner; unknown/anonymous `""` returns common."""
        with self._lock:
            self.step_time()
            if person is None or (person == "master" and len(self.views) == 1):
                return dict(self.chemicals)
            basin = self.views.get(person, self.common)
            return dict(basin.chemicals)

    def held_from(self, listener: str = "master") -> List[Tuple[str, Dict[str, float]]]:
        """Positive `view_p - common` for every person other than `listener`, largest peak first."""
        with self._lock:
            self.step_time()
            out: List[Tuple[str, Dict[str, float]]] = []
            for p, view in self.views.items():
                if p == listener:
                    continue
                shares = {
                    ch: round(view.chemicals[ch] - self.common.chemicals[ch], 4)
                    for ch in view.chemicals
                    if ch != "fatigue" and (view.chemicals[ch] - self.common.chemicals[ch]) > 0.01
                }
                if shares:
                    out.append((p, shares))
            out.sort(key=lambda item: max(item[1].values()), reverse=True)
            return out

    def on_return(self, person: Optional[str]) -> Dict[str, float]:
        """When a guest speaks again after >= return_after_s, re-inject decayed residue at return_gain."""
        if not self._eligible_residue(person):
            return {}
        assert person is not None
        with self._lock:
            now = self._real_clock()
            prev_op, prev_in = self._op_now, self._in_op
            self._op_now, self._in_op = now, True
            try:
                self._step_all(now)
                self._after_op()
                wnow = self._wall()
                prev_spoke = self.last_spoke.get(person)
                self.last_spoke[person] = wnow
                if prev_spoke is None:
                    return {}
                gap = wnow - prev_spoke
                if gap < self.comp_cfg.return_after_s:
                    return {}
                res = self.residue.get(person)
                if not res:
                    return {}
                view = self._ensure_view(person)
                hl = max(1.0, float(self.comp_cfg.residue_half_life_s))
                topup: Dict[str, float] = {}
                for ch in self.comp_cfg.residue_channels:
                    if ch not in res:
                        continue
                    prev_r, prev_t = res[ch]
                    r_dec = prev_r * (0.5 ** (max(0.0, wnow - prev_t) / hl))
                    share_now = max(0.0, view.chemicals[ch] - self.common.chemicals[ch])
                    delta = max(0.0, self.comp_cfg.return_gain * r_dec - share_now)
                    if delta > 1e-6:
                        topup[ch] = delta
                if topup:
                    Chemistry.add_charge(self, topup, 1.0)
                    view.add_charge(topup, 1.0)
                    self._sync_fatigue()
                # Consume and replace residue with the post-return active shares.
                for ch in self.comp_cfg.residue_channels:
                    post_share = max(0.0, view.chemicals[ch] - self.common.chemicals[ch])
                    if post_share > 1e-9:
                        res[ch] = (post_share, wnow)
                    else:
                        res.pop(ch, None)
                return topup
            finally:
                self._op_now, self._in_op = prev_op, prev_in
