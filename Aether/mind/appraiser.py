from contextlib import nullcontext
"""
Fast appraiser: judges the *state of mind* of what is happening, many times a second,
and converts changes in that judgement into chemical impulses.

Models judge states of mind, never chemistry. Here the judge is zero-shot similarity to
the 15 state descriptions with the local embedder (one embedding per changed window, then
a matrix product). A slower LLM reappraisal can be layered on top later.

Pipeline per tick:
    window text -> distribution over states -> change vs expected (phasic) + sustained pull
    -> impulse toward each state's chemical profile -> Chemistry.add_charge (budgeted)
    -> cue rules (SAFE, RESOLVED, ...) convert emotions via Chemistry.apply_cue
"""
import hashlib
import math
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np

from core.state_of_mind import CANONICAL_STATES
from mind.chemistry import Chemistry
from mind.config import DEFAULT, AppraiserConfig
from mind.state_examples import EXAMPLES, NEUTRAL_EXAMPLES

NEUTRAL_KEY = "_neutral"     # pseudo-state: nothing emotionally significant is happening


class FastAppraiser:
    def __init__(self, embedder, states=CANONICAL_STATES, cfg: AppraiserConfig = DEFAULT.appraiser,
                 use_examples: bool = True, cache_dir: Optional[Path] = None):
        self.embedder, self.states, self.cfg = embedder, states, cfg
        self.keys = list(states)
        self.use_examples = use_examples
        self._cache_dir = Path(cache_dir) if cache_dir is not None else None
        self._protos: Optional[np.ndarray] = None
        self._cache: Dict[str, Dict[str, float]] = {}

    def _proto_cache_path(self, texts: List[str]) -> Optional[Path]:
        emb_id = str(getattr(self.embedder, "embedder_id", "") or "")
        if self._cache_dir is not None:
            cdir = self._cache_dir
        elif emb_id and ("embeddinggemma" in emb_id.lower() or "/" in emb_id):
            cdir = Path(__file__).resolve().parent.parent / "data"
            if not cdir.exists():
                return None
        else:
            return None
        h = hashlib.sha256(f"{emb_id}|{int(self.use_examples)}|".encode("utf-8") + chr(10).join(texts).encode("utf-8")).hexdigest()[:16]
        return cdir / f"appraiser_protos_{h}.npy"

    def _prototypes(self) -> np.ndarray:
        """One unit vector per state (mean of its description and example situations), plus a last row for 'nothing stirring'."""
        if self._protos is None:
            texts, owner = [], []
            for i, k in enumerate(self.keys):
                group = [f"{self.states[k].name}. {self.states[k].description}"]
                if self.use_examples:
                    group += EXAMPLES.get(k, [])
                texts += group
                owner += [i] * len(group)
            if self.use_examples:
                texts += NEUTRAL_EXAMPLES
                owner += [len(self.keys)] * len(NEUTRAL_EXAMPLES)
            rows = len(self.keys) + (1 if self.use_examples else 0)
            cache_path = self._proto_cache_path(texts)
            loaded = None
            if cache_path is not None and cache_path.exists():
                try:
                    arr = np.load(cache_path)
                    dim = getattr(self.embedder, "dim", None)
                    if arr.ndim == 2 and arr.shape[0] == rows and (not dim or arr.shape[1] == dim) and np.isfinite(arr).all():
                        loaded = arr.astype(np.float32, copy=False)
                except Exception:
                    loaded = None
            if loaded is not None:
                self._protos = loaded
            else:
                vecs = self.embedder.embed(texts)
                protos = np.zeros((rows, vecs.shape[1]), dtype=np.float32)
                for v, i in zip(vecs, owner):
                    protos[i] += v
                self._protos = (protos / np.linalg.norm(protos, axis=1, keepdims=True)).astype(np.float32, copy=False)
                if cache_path is not None:
                    try:
                        cache_path.parent.mkdir(parents=True, exist_ok=True)
                        tmp = cache_path.with_suffix(".tmp.npy")
                        np.save(tmp, self._protos)
                        os.replace(tmp, cache_path)
                    except Exception:
                        pass
        return self._protos

    def appraise(self, window: str) -> Dict[str, float]:
        """Probability of each state of mind for this window of experience."""
        if window in self._cache:
            return self._cache[window]
        sims = self._prototypes() @ self.embedder.embed([window])[0]
        p = np.exp((sims - sims.max()) / self.cfg.temperature)
        p /= p.sum()
        names = self.keys + ([NEUTRAL_KEY] if len(p) > len(self.keys) else [])
        dist = {k: float(v) for k, v in zip(names, p)}
        if len(self._cache) > 64:
            self._cache.clear()
        self._cache[window] = dist
        return dist


def build_window(percept: str, memory_gists: List[str], thoughts: List[str], window_scale: float = 1.0,
                 cfg: AppraiserConfig = DEFAULT.appraiser) -> str:
    """What the appraiser reads: the percept, a few active memories (fewer when the iris is closed), recent thoughts."""
    n = int(round(cfg.max_memory_gists * max(0.0, min(1.0, window_scale))))
    parts = [percept] + [g[: cfg.gist_chars] for g in memory_gists[:n]] + [t[: cfg.gist_chars] for t in thoughts[-2:]]
    return " ".join(p for p in parts if p)


@dataclass
class TickResult:
    distribution: Dict[str, float]
    impulse: Dict[str, float]
    cues: Dict[str, Dict[str, float]] = field(default_factory=dict)
    neutral: bool = False


class AppraisalLoop:
    def __init__(self, appraiser: FastAppraiser, chemistry: Chemistry, cfg: AppraiserConfig = DEFAULT.appraiser,
                 clock: Callable[[], float] = time.time, lock: Optional[threading.RLock] = None, tempo=None):
        self.appraiser, self.chem, self.cfg, self._clock = appraiser, chemistry, cfg, clock
        self._tempo = tempo
        self._lock = lock or threading.RLock()
        n = len(appraiser.keys)
        self._expected = {k: 1.0 / n for k in appraiser.keys}     # what the mind expects before anything happens
        self._window = ""
        self._person: Optional[str] = None
        self._window_at = self._t = clock()
        self._last_cue: Dict[str, float] = {}
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self.last: Optional[TickResult] = None

    def set_window(self, text: str, again_is_new: bool = False, person: Optional[str] = None) -> None:
        """again_is_new: the same words from outside (Master saying it again) are a new moment; her own thought read
        again (a thought step tried again after a failed call) is not, and neither renews nor resets anything."""
        with self._lock:
            if text == self._window and not again_is_new and person == self._person:
                return
            now = self._clock()
            # what she expected from the last moment wears off after a long quiet, so a feeling coming back then moves
            # her as it would the first time
            quiet = max(0.0, now - self._window_at - self.cfg.expect_after_s)
            kept = 0.5 ** (quiet / self.cfg.expect_half_life_s)
            prior = 1.0 / len(self._expected)
            for k in self._expected:
                self._expected[k] = prior + (self._expected[k] - prior) * kept
            self._window, self._person, self._window_at = text, person, now

    def tick(self) -> TickResult:
        with self._lock:
            now = self._clock()
            dt = max(0.0, now - self._t)
            self._t = now
            dist = self.appraiser.appraise(self._window) if self._window else dict(self._expected)
            top_state = max(dist[k] for k in self.appraiser.keys)
            neutral = top_state < self.cfg.neutral_margin or dist.get(NEUTRAL_KEY, 0.0) > top_state
            impulse: Dict[str, float] = {}
            cues: Dict[str, Dict[str, float]] = {}
            # the moment fades from mind: once nothing new has come for a while, it stops pulling at her
            fresh = 0.5 ** (max(0.0, now - self._window_at) / self.cfg.window_half_life_s)
            if not neutral:
                ctx = self.chem.caused_by(self._person) if hasattr(self.chem, "caused_by") else nullcontext()
                with ctx:
                    self.chem.step_time()
                    # Cues first: conversion (alarm -> relief) must see the emotion as it was before this
                    # tick's impulse, which would otherwise drain it directly.
                    cues = self._fire_cues(dist, now)
                    weights: Dict[str, float] = {}
                    for k in self.appraiser.keys:
                        p = dist[k]
                        delta = max(0.0, p - self._expected[k])
                        weight = self.cfg.phasic_gain * delta + self.cfg.sustain_gain_per_s * dt * p * fresh
                        if weight > 1e-4:
                            weights[k] = weight

                    def impulse_for(chem: Dict[str, float]) -> Dict[str, float]:
                        imp: Dict[str, float] = {}
                        for k, w in weights.items():
                            for ch, target in self.appraiser.states[k].chemical_profile.items():
                                # Raise the channel toward the state's profile, in proportion to how strongly it is judged.
                                # Appraisal never lowers a channel: that is done by fading, mutual inhibition and cues.
                                gap = target - chem[ch]
                                if gap > 0:
                                    imp[ch] = imp.get(ch, 0.0) + w * gap
                        return imp

                    impulse = impulse_for(self.chem.chemicals)
                    if weights:
                        if hasattr(self.chem, "add_charge_each"):
                            self.chem.add_charge_each(impulse_for)
                        elif impulse:
                            self.chem.add_charge(impulse, 1.0)
            rate = 1.0 - math.exp(-self.cfg.ema_rate_per_s * dt) if dt > 0 else 0.0
            for k in self._expected:
                self._expected[k] += (dist[k] - self._expected[k]) * rate
            self.last = TickResult(dist, impulse, cues, neutral)
            return self.last

    def _fire_cues(self, dist: Dict[str, float], now: float) -> Dict[str, Dict[str, float]]:
        fired: Dict[str, Dict[str, float]] = {}
        for rule in self.cfg.cue_rules:
            if now - self._last_cue.get(rule.cue, -1e9) < self.cfg.cue_cooldown_s:
                continue
            if sum(dist.get(s, 0.0) for s in rule.states) < rule.min_prob:
                continue
            if self.chem.activation(rule.channel) < rule.min_activation:
                continue
            moved = self.chem.apply_cue(rule.cue)
            if moved:
                self._last_cue[rule.cue] = now
                fired[rule.cue] = moved
        return fired

    # ---- background loop ------------------------------------------------------------
    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()

        def run():
            interval = 1.0 / max(0.5, self.cfg.hz)
            tempo = self._tempo
            while not self._stop.wait(tempo.wall_interval(interval) if tempo else interval):
                if tempo is not None and tempo.paused:
                    continue                # a paused mind does not appraise
                try:
                    self.tick()
                except Exception as exc:     # a failed tick must never kill the loop
                    print(f"[appraiser] tick failed: {exc}", flush=True)

        self._thread = threading.Thread(target=run, name="aether-appraiser", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
