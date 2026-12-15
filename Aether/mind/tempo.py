"""
Tempo: the speed of the inner life.

The mind runs on its own clock. `scale` 1.0 is real time; below 1.0 the mind lives in slow motion (feelings fade
more slowly in wall-clock terms, thoughts follow each other further apart, and each stage of processing lingers so a
person can watch it and react); above 1.0 it is fast-forwarded. A paused mind is frozen: nothing decays, no thought
begins, until it is resumed or told to take one step.

Everything that has a time constant (chemistry, iris, working-memory buffer, appraisal) reads `tempo.now()` instead
of the wall clock, so one switch changes all of it consistently. Model latency and the embedder are real work and
do not slow down; slow motion adds visible dwell between stages instead.
"""
import threading
import time
from typing import Any, Callable, Dict, Optional

from pydantic import BaseModel

# Named paces, roughly how fast different minds take things in.
PROFILES: Dict[str, float] = {
    "machine": 1.0,
    "quick_human": 0.5,
    "human": 0.25,
    "contemplative": 0.1,
    "dreamlike": 0.05,
    "fast_forward": 4.0,
}
MIN_SCALE, MAX_SCALE = 0.02, 8.0
DWELL_BASE_S = 0.8        # how long a stage lingers at scale 0.5 per unit of slowdown (see dwell())
DWELL_MAX_S = 8.0


class TempoState(BaseModel):
    scale: float
    paused: bool
    profile: Optional[str]
    mind_time_s: float
    pending_steps: int


class Tempo:
    def __init__(self, wall: Callable[[], float] = time.monotonic, sleeper: Callable[[float], None] = time.sleep):
        self._wall, self._sleeper = wall, sleeper
        self._lock = threading.Lock()
        self._scale = 1.0
        self._paused = False
        self._virtual = 0.0
        self._last_wall = wall()
        self._steps = 0
        self._wake = threading.Condition(self._lock)

    # ---- the clock ------------------------------------------------------------------
    def _advance(self) -> None:
        w = self._wall()
        if not self._paused:
            self._virtual += (w - self._last_wall) * self._scale
        self._last_wall = w

    def now(self) -> float:
        """Mind time in seconds. Equals wall time at scale 1; frozen while paused."""
        with self._lock:
            self._advance()
            return self._virtual

    # ---- control ----------------------------------------------------------------------
    @property
    def scale(self) -> float:
        return self._scale

    @property
    def paused(self) -> bool:
        return self._paused

    def set_scale(self, scale: float) -> None:
        with self._wake:
            self._advance()
            self._scale = max(MIN_SCALE, min(MAX_SCALE, float(scale)))
            self._wake.notify_all()

    def set_profile(self, name: str) -> None:
        if name not in PROFILES:
            raise KeyError(name)
        self.set_scale(PROFILES[name])

    def pause(self) -> None:
        with self._wake:
            self._advance()
            self._paused = True

    def resume(self) -> None:
        with self._wake:
            self._advance()
            self._paused = False
            self._wake.notify_all()

    def step(self) -> None:
        """Lets one waiting thought through while paused (and shortens any current wait)."""
        with self._wake:
            self._steps += 1
            self._wake.notify_all()

    def state(self) -> TempoState:
        with self._lock:
            self._advance()
            prof = next((n for n, s in PROFILES.items() if abs(s - self._scale) < 1e-9), None)
            return TempoState(scale=round(self._scale, 4), paused=self._paused, profile=prof,
                              mind_time_s=round(self._virtual, 3), pending_steps=self._steps)

    # ---- waiting ------------------------------------------------------------------------
    def wall_interval(self, mind_seconds: float, floor: float = 0.05, ceiling: float = 2.0) -> float:
        """Wall-clock sleep for a loop that wants `mind_seconds` of mind time between ticks."""
        return max(floor, min(ceiling, mind_seconds / self._scale))

    def sleep(self, mind_seconds: float, stop: Optional[threading.Event] = None, slice_s: float = 0.1) -> bool:
        """
        Waits `mind_seconds` of mind time (so longer in slow motion, indefinitely while paused).
        A `step()` ends the wait early. Returns False if `stop` was set.
        """
        with self._wake:
            self._advance()
            target = self._virtual + mind_seconds
        while True:
            if stop is not None and stop.is_set():
                return False
            with self._wake:
                self._advance()
                if self._steps > 0:
                    self._steps -= 1
                    return True
                if not self._paused and self._virtual >= target:
                    return True
                self._wake.wait(slice_s)

    def dwell(self, stage_s: float = DWELL_BASE_S) -> float:
        """
        Slow motion only: lets a processing stage linger so it can be seen. At scale 1 or faster this is free.
        Returns the wall seconds waited. A paused mind waits here until resumed or stepped.
        """
        with self._wake:
            self._advance()
            if self._paused:
                stalled = True
            else:
                stalled = False
                wait = 0.0 if self._scale >= 1.0 else min(DWELL_MAX_S, stage_s * (1.0 / self._scale - 1.0))
        t0 = self._wall()
        if stalled:
            self.sleep(0.0)                       # blocks while paused; a step or resume releases it
        elif wait > 0:
            self._sleeper(wait)
        return self._wall() - t0


_tempo: Optional[Tempo] = None
_tempo_lock = threading.Lock()


def get_tempo() -> Tempo:
    global _tempo
    with _tempo_lock:
        if _tempo is None:
            _tempo = Tempo()
        return _tempo
