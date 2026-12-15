"""
Which models on a route are worth trying right now (owner's ask, 2026-11-23: pick models by what she is doing, for
conversation and for the background workhorse, without adding latency).

llm_routes.json already says which models serve each role, in order. What it did not have was memory: every call
started from the top, so a model that had just timed out was waited on again. Over 2026-11-20..23 the explorer's first
model failed 255 of 1,037 calls, about 59 s each (4.2 hours), and two verifier models answered 3 of 277.

This remembers, across calls, how each model just did:
- HTTP 429: benched for the provider's Retry-After, else 60 s (the whole provider, or one model of a router)
- HTTP 401/402/403: benched 30 min (a key or credit problem does not clear in seconds)
- unreachable, timed out or HTTP 5xx: benched 2 min, doubling with each failure in a row, at most 30 min
- answered: forgotten
A benched model is skipped while any model on its route is not benched; when all are, they are tried as before.
In memory, per process (the server and the explorer each learn their own); a lookup is a dict read.
"""
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

QUOTA_S = 60.0
ACCOUNT_S = 1800.0
FAIL_FIRST_S = 120.0
FAIL_MAX_S = 1800.0

_lock = threading.Lock()
_bench: Dict[str, Dict[str, Any]] = {}      # key -> {"until", "fails", "why"}


def _retry_after(limits: Optional[Dict[str, Any]]) -> Optional[float]:
    for k, v in (limits or {}).items():
        if k.lower() == "retry-after":
            try:
                return max(1.0, min(float(v), 3600.0))
            except (TypeError, ValueError):
                return None
    return None


def note(key: str, attempt: Dict[str, Any], now: Optional[float] = None) -> None:
    """What one attempt says about the model (or provider) under `key`."""
    now = now or time.time()
    result, status = str(attempt.get("result") or ""), attempt.get("status")
    with _lock:
        if result == "answered":
            _bench.pop(key, None)
            return
        if status == 429:
            hold, why = _retry_after(attempt.get("limits")) or QUOTA_S, "429"
        elif status in (401, 402, 403):
            hold, why = ACCOUNT_S, f"HTTP {status}"
        elif result == "unreachable" or (isinstance(status, int) and status >= 500):
            fails = _bench.get(key, {}).get("fails", 0) + 1
            hold, why = min(FAIL_FIRST_S * 2 ** (fails - 1), FAIL_MAX_S), result if result == "unreachable" else f"HTTP {status}"
            _bench[key] = {"until": now + hold, "fails": fails, "why": why}
            return
        else:       # an empty, cut-off or non-JSON reply says nothing about whether it is up
            return
        _bench[key] = {"until": now + hold, "fails": _bench.get(key, {}).get("fails", 0), "why": why}


def benched(key: str, now: Optional[float] = None) -> Optional[Tuple[float, str]]:
    """(seconds left, why) while this key is benched, else None."""
    now = now or time.time()
    with _lock:
        b = _bench.get(key)
        if not b or b["until"] <= now:
            return None
        return b["until"] - now, b["why"]


def all_benched(keys: List[str], now: Optional[float] = None) -> bool:
    return bool(keys) and all(benched(k, now) for k in keys)


def status(now: Optional[float] = None) -> Dict[str, Dict[str, Any]]:
    now = now or time.time()
    with _lock:
        return {k: {"for_s": round(b["until"] - now), "why": b["why"], "fails_in_a_row": b["fails"]}
                for k, b in _bench.items() if b["until"] > now}


def forget() -> None:
    with _lock:
        _bench.clear()
