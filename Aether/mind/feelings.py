"""
Feelings and behaviours (design doc 02).

Her feelings move with everything she does, through cheap signals only (no model is asked anything to compute them):
- each reply turn and each step of thought costs a little effort (fatigue);
- each memory that newly surfaces costs a little effort; surfacing alone never raises curiosity (the memory's own
  remembered feeling is already added by resonance);
- the overseer's verdicts (doc 01, core/overseer.listen): a chain judged "no_progress" adds fatigue, "progress" lifts
  curiosity, and two memories judged to "connect" give the aha rush. "unknown" and "cannot_tell" move nothing;
- a topic change (mind/topics.TopicTracker) halves fatigue;
- lingering confusion fires the STUCK cue, which turns part of the confusion into fatigue.
Between curiosity and fatigue, mind/chemistry.py applies the owner's rules: curiosity never builds fatigue, rising
curiosity lowers fatigue, and rising fatigue lowers curiosity, never below her resting level (Master kept that floor
and both shares as final on 8 Dec 2026).

Doubt is its own slower signal (doubt_tau_s, 30 minutes), because confusion fades in about 45 seconds. It rises when a
judged chain's thoughts contradict a memory or do not rest on what she had, and when confusion lingers.

Behaviours come from a separate list (FeelingsConfig.behaviours). Every firing is logged with why it fired. An action
nobody has built yet is logged as "action not built" and nothing is done: nothing pretends to act. Later docs plug
actions in with register_action().

The four guards (no lying, correcting a known error, step limits, keeping promises) stay outside the emotions (assumed
until the owner answers): nothing here can loosen them.

Switch: AETHER_FEELINGS_V2=0 turns all of this off, and chemistry goes back to the old fatigue rule.
"""
import json
import math
import os
import sqlite3
import threading
import time
from typing import Any, Callable, Dict, List, Optional

from mind.affect import BASELINE
from mind.config import DEFAULT, BehaviourRule, FeelingsConfig

NOT_BUILT = "action not built"


def feelings_v2() -> bool:
    return os.getenv("AETHER_FEELINGS_V2", "1") != "0"


class FeelingLog:
    """Why her feelings moved and which behaviours fired, kept next to the event log."""

    KEEP = 20000

    def __init__(self, db_path: str):
        self.db_path = str(db_path)
        self._lock = threading.Lock()
        self._writes = 0
        with self._conn() as c:
            c.execute("CREATE TABLE IF NOT EXISTS feelings_log (id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, "
                      "kind TEXT, name TEXT, reason TEXT, outcome TEXT, detail TEXT)")

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=10.0)
        conn.row_factory = sqlite3.Row
        return conn

    def add(self, kind: str, name: str, reason: str, outcome: str = "", detail: Optional[Dict[str, Any]] = None) -> None:
        with self._lock, self._conn() as c:
            c.execute("INSERT INTO feelings_log (ts, kind, name, reason, outcome, detail) VALUES (?,?,?,?,?,?)",
                      (time.time(), kind, name, reason, outcome, json.dumps(detail or {})))
            self._writes += 1
            if self._writes % 500 == 0:
                c.execute("DELETE FROM feelings_log WHERE id < (SELECT MAX(id) FROM feelings_log) - ?", (self.KEEP,))

    def recent(self, n: int = 50, kind: Optional[str] = None) -> List[Dict[str, Any]]:
        q, args = "SELECT * FROM feelings_log", []
        if kind:
            q, args = q + " WHERE kind = ?", [kind]
        with self._conn() as c:
            rows = c.execute(q + " ORDER BY id DESC LIMIT ?", args + [n]).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["detail"] = json.loads(d["detail"] or "{}")
            out.append(d)
        return out


def _safe(fn):
    """A feeling signal must never break a reply or a thought."""
    def wrapper(self, *a, **kw):
        if not feelings_v2():
            return None
        try:
            return fn(self, *a, **kw)
        except Exception as e:
            print(f"[feelings] {fn.__name__} failed: {type(e).__name__}: {e}", flush=True)
            return None
    wrapper.__name__ = fn.__name__
    return wrapper


class Feelings:
    def __init__(self, basin: Callable[[], Any], log: FeelingLog, cfg: FeelingsConfig = DEFAULT.feelings,
                 clock: Callable[[], float] = time.time, lock: Optional[threading.RLock] = None):
        self._basin, self.log, self.cfg, self._clock = basin, log, cfg, clock
        self._lock = lock or threading.RLock()
        self._doubt, self._doubt_t = 0.0, clock()
        self._aha_at = -1e18
        self._confused_since: Optional[float] = None
        self._last_stuck = -1e18
        self._last_fired: Dict[str, float] = {}
        self._actions: Dict[str, Callable[[BehaviourRule, str], str]] = {}

    # ---- the signals she has --------------------------------------------------------------------
    def doubt(self) -> float:
        dt = max(0.0, self._clock() - self._doubt_t)
        return self._doubt * math.exp(-dt / self.cfg.doubt_tau_s)

    def signal(self, name: str, person: Optional[str] = None) -> Optional[float]:
        """Current value of a behaviour signal, or None if there is no such signal."""
        basin = self._basin()
        ch = (basin.chemicals_for(person)
              if person is not None and hasattr(basin, "chemicals_for") else basin.chemicals)
        if name == "doubt":
            return self.doubt()
        if name == "aha":
            return 1.0 if self._clock() - self._aha_at <= self.cfg.aha_window_s else 0.0
        if name == "unease":    # assumed reading of "nagging unease": the strongest of alarm, friction and contrition
            return max(max(0.0, ch[c] - BASELINE[c]) for c in ("alarm", "friction", "contrition"))
        if name in ch:
            return ch[name] if name == "equanimity" else max(0.0, ch[name] - BASELINE[name])
        return None

    # ---- what moves them --------------------------------------------------------------------------
    def _nudge(self, name: str, impulse: Dict[str, float], reason: str, **detail: Any) -> Dict[str, float]:
        basin = self._basin()
        with self._lock:
            before = {k: round(v, 4) for k, v in basin.chemicals.items()}
            if hasattr(basin, "add_charge"):
                basin.add_charge(impulse, 1.0)
            else:
                from mind.affect import apply_charge
                apply_charge(basin, impulse, 1.0)
            moved = {k: round(basin.chemicals[k] - before[k], 4) for k in basin.chemicals
                     if abs(basin.chemicals[k] - before[k]) >= 1e-4}
        self.log.add("signal", name, reason, "", {"asked": impulse, "moved": moved, **detail})
        return moved

    def _raise_doubt(self, amount: float, reason: str) -> None:
        with self._lock:
            now = self._clock()
            self._doubt, self._doubt_t = min(1.0, self.doubt() + amount), now
        self.log.add("signal", "doubt", reason, "", {"raised_by": amount, "doubt": round(self._doubt, 4)})

    @_safe
    def on_reply_turn(self) -> None:
        self._nudge("reply turn", self.cfg.reply_turn, "she answered Master: each reply costs a little effort")

    @_safe
    def on_thought_step(self, chain_id: str = "") -> None:
        self._nudge("thought step", self.cfg.thought_step, "a step of thought costs a little effort", ref=chain_id)

    @_safe
    def on_surfaced(self, count: int) -> None:
        if count > 0:
            impulse = {k: v * count for k, v in self.cfg.per_surfaced_memory.items()}
            self._nudge("surfaced", impulse, f"{count} memories surfaced: recalling costs a little effort, and "
                                             f"surfacing alone is no reward", count=count)

    @_safe
    def on_low_energy(self, amount: float, reason: str, mental: float) -> None:
        """Doc 09: her mental energy (real provider quota) is low, which tires her a little."""
        self._nudge("low energy", {"fatigue": amount}, reason, mental_energy=round(mental, 4))

    @_safe
    def on_topic_change(self, old: str = "", new: str = "") -> None:
        basin = self._basin()
        with self._lock:
            if hasattr(basin, "scale_fatigue"):
                before, after = basin.scale_fatigue(self.cfg.topic_change_fatigue_factor)
            else:
                basin.step_time()
                before = basin.chemicals["fatigue"]
                basin.chemicals["fatigue"] = after = before * self.cfg.topic_change_fatigue_factor
        self.log.add("signal", "topic change", f'the talk moved from "{old}" to "{new}": fatigue halves', "",
                     {"fatigue_before": round(before, 4), "fatigue_after": round(after, 4)})

    @_safe
    def on_verdict(self, kind: str, verdict: Dict[str, Any], context: Dict[str, Any]) -> None:
        """overseer.listen() hook. Only chain "progress"/"no_progress" and connection "connects" move anything."""
        v = (verdict or {}).get("verdict")
        ref = (context or {}).get("ref", "")
        why = f"overseer: {verdict.get('reason', v)}"
        if kind == "chain" and v in ("progress", "no_progress"):
            self._nudge(v.replace("_", " "), self.cfg.progress if v == "progress" else self.cfg.no_progress, why, ref=ref)
            answers = verdict.get("answers") or {}
            c, r = answers.get("contradicts_memory"), answers.get("rests_on_source")
            if isinstance(c, (int, float)) and c >= 0.5:
                self._raise_doubt(self.cfg.doubt_if_contradicts, f"her thoughts contradict a memory ({c:.2f}); {why}")
            if isinstance(r, (int, float)) and r < 0.5:
                self._raise_doubt(self.cfg.doubt_if_unsupported, f"her thoughts do not rest on what she had ({r:.2f}); {why}")
        elif kind == "reply" and v in ("supported", "unsupported"):
            # Doc 06: a reply she gave is checked against the memories she had. Only doubt moves: being unsure of
            # what she said is what sends her back over it, not tiredness or reward.
            answers = verdict.get("answers") or {}
            c, r = answers.get("contradicts_memory"), answers.get("rests_on_source")
            if isinstance(c, (int, float)) and c >= 0.5:
                self._raise_doubt(self.cfg.doubt_if_contradicts, f"what she told Master contradicts a memory ({c:.2f}); {why}")
            if isinstance(r, (int, float)) and r < 0.5:
                self._raise_doubt(self.cfg.doubt_if_unsupported, f"what she told Master doesn't rest on what she had ({r:.2f}); {why}")
        elif kind == "connection" and v == "connects":
            self._aha_at = self._clock()
            self._nudge("aha", self.cfg.aha, f"two memories truly connect; {why}", ref=ref)

    # ---- every tick: lingering uncertainty, then behaviours ------------------------------------
    @_safe
    def tick(self) -> List[Dict[str, Any]]:
        basin = self._basin()
        now = self._clock()
        with self._lock:
            basin.step_time()
            conf = max(0.0, basin.chemicals["confusion"] - BASELINE["confusion"])
            stuck = None
            if conf < self.cfg.stuck_confusion:
                self._confused_since = None
            elif self._confused_since is None:
                self._confused_since = now
            elif (now - self._confused_since >= self.cfg.stuck_after_s and now - self._last_stuck >= self.cfg.stuck_cooldown_s
                  and hasattr(basin, "apply_cue")):
                self._last_stuck = now
                stuck = (now - self._confused_since, basin.apply_cue("STUCK"))
        if stuck is not None:
            self.log.add("signal", "STUCK", f"confusion {conf:.2f} lingered {stuck[0]:.0f}s: part of it becomes fatigue",
                         "", {"moved": stuck[1]})
            self._raise_doubt(self.cfg.doubt_if_stuck, "uncertainty lingered (STUCK fired)")
        return self._behave(now)

    def register_action(self, action: str, fn: Callable[[BehaviourRule, str], str]) -> None:
        """Later docs plug real actions in here. fn(rule, reason) returns a short outcome."""
        self._actions[action] = fn

    def _behave(self, now: float) -> List[Dict[str, Any]]:
        fired = []
        for rule in self.cfg.behaviours:
            value = self.signal(rule.signal)
            if value is None or value < rule.min:
                continue
            if now - self._last_fired.get(rule.name, -1e18) < rule.cooldown_s:
                continue
            self._last_fired[rule.name] = now
            reason = f"{rule.signal} {value:.2f} >= {rule.min:.2f}"
            fn = self._actions.get(rule.action)
            if fn is None:
                outcome = NOT_BUILT
            else:
                try:
                    outcome = str(fn(rule, reason) or "done")
                except Exception as e:
                    outcome = f"failed: {type(e).__name__}: {e}"
            self.log.add("behaviour", rule.name, reason, outcome, {"action": rule.action, "tends_to": rule.tends_to})
            fired.append({"name": rule.name, "reason": reason, "outcome": outcome})
        return fired

    # ---- for the console --------------------------------------------------------------------------
    def state(self, n: int = 30) -> Dict[str, Any]:
        on = feelings_v2()
        rows = []
        for rule in self.cfg.behaviours:
            v = self.signal(rule.signal)
            rows.append({"name": rule.name, "signal": rule.signal, "min": rule.min, "now": None if v is None else round(v, 4),
                         "action": rule.action, "tends_to": rule.tends_to,
                         "built": rule.action in self._actions})
        return {"enabled": on, "doubt": round(self.doubt(), 4),
                "fatigue": round(self._basin().chemicals["fatigue"], 4),
                "curious": round(self._basin().chemicals["curious"], 4),
                "behaviours": rows, "recent": self.log.recent(n)}
