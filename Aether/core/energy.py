"""
Energy (design doc 09, second half): how much of her providers' real quota is left, read from the permanent call log
(core/call_log.py). Nobody sets an allowance. Each source of quota is labelled by how its figure is known:

  reported   the provider said what is left in its own headers (Groq, and Mistral per minute)
  published  a published limit minus the calls Aether counted since its reset (OpenRouter's free 1,000 a day)
  estimated  learned from the log: how many calls a reset window took before its first 429
  unknown    nothing to go on; never a guessed number

Two pools. Physical is hearing, speaking and the conversation (forebrain, gate, tracker, speech); mental is her inner
life (thought, explorer, verifier, introspection, summarizer, background, validator, overseer). Shared roles (decision,
reranker, default) count toward both. A pool's energy is the call-weighted share left across the sources it used in
the last 24 hours; when sources with a known figure carry less than half of those calls, the pool is unknown.

What energy does (switch: AETHER_ENERGY=0, read at call time):
- Low mental energy spaces out the thinking she chooses herself: idle chains and note checks in the heartbeat, and the
  explorer's cycles. Below REST_BELOW those stop until quota refreshes. Tempo is not used, so feelings fade as before,
  her model stays loaded and she keeps hearing.
- Conversation is never slowed. Low physical energy only puts a line in her prompt so she can say so honestly.
- Low mental energy adds a little fatigue through doc 02's feelings, at most once an hour.
Unknown energy changes nothing. Every number below is a first guess (assumed), none tuned.
"""
import json
import os
import re
import sqlite3
import statistics
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from core import call_log

ROUTES_PATH = Path(__file__).resolve().parent.parent / "llm_routes.json"

PACE_FULL = 0.5           # mental energy at or above this: no spacing
REST_BELOW = 0.1          # below this: her self-chosen thinking rests until quota refreshes
LOW_FATIGUE_BELOW = 0.25  # below this, low mental energy adds a little fatigue ...
LOW_FATIGUE = 0.05        # ... this much ...
LOW_FATIGUE_EVERY_S = 3600.0  # ... at most this often
PHYSICAL_LOW = 0.2        # below this she is told, so she can say so honestly
MIN_COVERAGE = 0.5        # share of a pool's calls that must have a known figure
MIN_CALLS = 5             # calls before a route's speed and success count as measured
HISTORY_DAYS = 8          # the log read for estimates and per-mode measurements
CACHE_S = 60.0

# Published limits, used only where a provider reports nothing itself.
PUBLISHED = {
    "openrouter": {"limit": 1000, "unit": "free-model requests a day",
                   "source": "OpenRouter's published free tier; OmniRoute's provider-limits snapshot showed the same "
                             "1,000 a day, resetting 00:00 UTC, on 2026-11-09"},
}
# When each source's quota refreshes. "utc" and "pacific" are midnight there; anything else is assumed UTC midnight.
RESETS = {"openrouter": "utc", "gemini": "pacific"}
DIRECT = ("groq", "nvidia", "mistral")
ROUTED_UNKNOWN = "omniroute (where it went is not known)"


def energy_on() -> bool:
    return os.getenv("AETHER_ENERGY", "1").strip().lower() not in ("0", "false", "off", "no")


# ---- reading the log ------------------------------------------------------------------------------------------------
def source_of(provider: str, upstream: Optional[str], model: Optional[str]) -> str:
    """Whose quota a call spent: the provider itself, or where OmniRoute says it really sent it."""
    if provider != "omniroute":
        return provider
    if upstream:
        return f"{upstream} (through OmniRoute)" if upstream in DIRECT else upstream
    if (model or "").startswith("gemini/"):
        return "gemini"
    return ROUTED_UNKNOWN


def _rows(since: float) -> List[Dict[str, Any]]:
    path = call_log.DB_PATH
    if not Path(path).exists():
        return []
    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=5.0)
    conn.row_factory = sqlite3.Row
    try:
        rows = [dict(r) for r in conn.execute("SELECT at, provider, upstream, model, role, pool, result, http_status, "
                                              "latency_ms, limits FROM calls WHERE at >= ? ORDER BY at", (since,))]
    finally:
        conn.close()
    for r in rows:
        r["source"] = source_of(r["provider"], r["upstream"], r["model"])
        try:
            r["limits"] = json.loads(r["limits"]) if r["limits"] else {}
        except ValueError:
            r["limits"] = {}
    return rows


# ---- when quota refreshes ---------------------------------------------------------------------------------------------
def _tz(rule: str):
    if rule == "pacific":
        try:
            from zoneinfo import ZoneInfo
            return ZoneInfo("America/Los_Angeles")
        except Exception:
            return None
    return timezone.utc


def window(rule: str, now: float) -> Tuple[float, float]:
    """(last reset, next reset) for a midnight rule."""
    tz = _tz(rule) or timezone.utc
    local = datetime.fromtimestamp(now, tz)
    start = local.replace(hour=0, minute=0, second=0, microsecond=0)
    nxt = (start + timedelta(days=1, hours=2)).replace(hour=0)    # safe across a daylight-saving change
    return start.timestamp(), nxt.timestamp()


def _reset_rule(source: str) -> Tuple[str, str]:
    rule = RESETS.get(source)
    if rule == "pacific":
        return "pacific", "midnight Pacific (published)"
    if rule == "utc":
        return "utc", "00:00 UTC (published)"
    return "utc", "00:00 UTC (assumed)"


_DUR = re.compile(r"(\d+(?:\.\d+)?)(ms|h|m|s)")


def duration_s(text: Optional[str]) -> Optional[float]:
    """Groq's reset times, such as "1m26.4s" or "150ms", in seconds."""
    parts = _DUR.findall(text or "")
    if not parts:
        return None
    unit = {"ms": 0.001, "h": 3600.0, "m": 60.0, "s": 1.0}
    return sum(float(n) * unit[u] for n, u in parts)


# ---- one source ---------------------------------------------------------------------------------------------------------
def _hhmm(ts: float) -> str:
    return time.strftime("%H:%M UTC", time.gmtime(ts))


def _reported(rows: List[Dict[str, Any]], now: float) -> Optional[Dict[str, Any]]:
    for r in reversed(rows):
        lim = r["limits"]
        if "x-ratelimit-limit-requests" in lim and "x-ratelimit-remaining-requests" in lim:
            limit, left = int(float(lim["x-ratelimit-limit-requests"])), int(float(lim["x-ratelimit-remaining-requests"]))
            reset_s, unit = duration_s(lim.get("x-ratelimit-reset-requests")), "requests"
        elif "x-ratelimit-limit-req-minute" in lim and "x-ratelimit-remaining-req-minute" in lim:
            limit, left = int(float(lim["x-ratelimit-limit-req-minute"])), int(float(lim["x-ratelimit-remaining-req-minute"]))
            reset_s, unit = 60.0, "requests a minute (no daily figure is reported)"
        else:
            continue
        if limit <= 0:
            continue
        full_at = r["at"] + reset_s if reset_s is not None else None
        if full_at is not None and now >= full_at:
            return {"status": "reported", "fraction": 1.0, "left": limit, "limit": limit, "reset_at": None,
                    "detail": f"{left} of {limit} {unit} left at {_hhmm(r['at'])}; the reset it gave has passed, so full"}
        return {"status": "reported", "fraction": max(0.0, min(1.0, left / limit)), "left": left, "limit": limit,
                "reset_at": full_at, "detail": f"{left} of {limit} {unit} left at {_hhmm(r['at'])}"
                + (f", full again by {_hhmm(full_at)}" if full_at else "")}
    return None


def _estimated(rows: List[Dict[str, Any]], rule: str, start: float, now: float) -> Optional[Dict[str, Any]]:
    """What a reset window took before its first 429, from earlier windows; and a 429 since the last reset with
    nothing answered after it means nothing is left now."""
    since = [r for r in rows if r["at"] >= start]
    limited = [r for r in since if r["http_status"] == 429]
    # nothing answered since the first 429: one model's later 429s don't empty a source that kept answering
    if limited and not any(r["result"] == "answered" and r["at"] > limited[0]["at"] for r in since):
        return {"status": "estimated", "fraction": 0.0, "left": 0, "limit": None,
                "detail": f"rate-limited at {_hhmm(limited[-1]['at'])} and nothing answered since"}
    caps = []
    for k in range(1, HISTORY_DAYS + 1):
        w0, w1 = window(rule, start - 1 - (k - 1) * 86400)
        day = [r for r in rows if w0 <= r["at"] < w1]
        first = next((i for i, r in enumerate(day) if r["http_status"] == 429), None)
        # a router sends each model to its own limit: a 429 with answers after it that day was one model's, not the
        # day's (the verifier's 429s set gemini's cap at about 150 while 417 of 469 calls answered, 2026-12-10)
        if first and not any(r["result"] == "answered" for r in day[first + 1:]):
            caps.append(first)
    if not caps:
        return None
    cap = statistics.median(caps)
    return {"status": "estimated", "fraction": max(0.0, 1 - len(since) / cap), "left": max(0, round(cap - len(since))),
            "limit": round(cap), "detail": f"about {round(cap)} calls a day before the first 429, learned from "
                                           f"{len(caps)} day{'s' if len(caps) > 1 else ''}; {len(since)} since the reset"}


def source_state(source: str, rows: List[Dict[str, Any]], now: float) -> Dict[str, Any]:
    mine = [r for r in rows if r["source"] == source]
    rule, rule_text = _reset_rule(source)
    start, nxt = window(rule, now)
    used = sum(1 for r in mine if r["at"] >= start)
    base = {"source": source, "used_since_reset": used, "calls_24h": sum(1 for r in mine if r["at"] >= now - 86400),
            "reset_rule": rule_text, "next_reset": nxt}
    got = _reported(mine, now)
    if got is None and source in PUBLISHED:
        p = PUBLISHED[source]
        got = {"status": "published", "fraction": max(0.0, 1 - used / p["limit"]), "left": max(0, p["limit"] - used),
               "limit": p["limit"], "detail": f"{p['limit']} {p['unit']} minus {used} Aether counted since the reset "
                                              f"(OmniRoute's own retries and other apps are not counted). {p['source']}"}
    if got is None:
        got = _estimated(mine, rule, start, now)
    if got is None:
        got = {"status": "unknown", "fraction": None, "left": None, "limit": None,
               "detail": "it reports nothing, publishes no limit we use, and has not refused a call yet"}
    if got.get("reset_at"):
        base["next_reset"] = got["reset_at"]
    got.pop("reset_at", None)
    return {**base, **got}


# ---- pools --------------------------------------------------------------------------------------------------------------
def _route_sources(roles: List[str]) -> List[str]:
    """When a pool made no calls in a day: the first choice of each of its roles' routes."""
    try:
        routes = json.loads(ROUTES_PATH.read_text(encoding="utf-8")).get("routes", {})
    except Exception:
        routes = {}
    out = []
    for role in roles:
        if role == "speech":
            out.append("edge-tts")
            continue
        route, seen = routes.get(role, routes.get("default")), set()
        while isinstance(route, str) and route not in seen:
            seen.add(route)
            route = routes.get(route)
        if isinstance(route, list) and route:
            prov, _, model = route[0].partition(":")
            out.append(source_of(prov, None, model))
    return out


def _roles(pool: str) -> List[str]:
    return [r for r, p in call_log.POOLS.items() if p in (pool, "shared") and r != "reranker"]


def pool_state(pool: str, rows: List[Dict[str, Any]], sources: Dict[str, Dict[str, Any]], now: float) -> Dict[str, Any]:
    recent = [r for r in rows if r["at"] >= now - 86400 and r["pool"] in (pool, "shared")]
    weights: Dict[str, float] = {}
    if recent:
        basis = "her calls in the last 24 hours"
        for r in recent:
            weights[r["source"]] = weights.get(r["source"], 0) + 1
    else:
        basis = "the first choice on each of its routes (no calls in the last 24 hours)"
        for s in _route_sources(_roles(pool)):
            weights[s] = weights.get(s, 0) + 1
    for s in weights:
        if s not in sources:
            sources[s] = source_state(s, rows, now)
    total = sum(weights.values())
    known = [(w, sources[s]["fraction"]) for s, w in weights.items() if sources[s]["fraction"] is not None]
    kw = sum(w for w, _ in known)
    value = sum(w * f for w, f in known) / kw if kw else None
    coverage = kw / total if total else 0.0
    # the reset of the source lowest on quota: the earliest of all named Groq's, minutes away, while gemini held her
    # energy down until midnight Pacific (2026-12-10)
    low = min((s for s in weights if sources[s]["fraction"] is not None), key=lambda s: sources[s]["fraction"],
              default=None)
    return {"energy": value if value is not None and coverage >= MIN_COVERAGE else None,
            "known_part": None if value is None else round(value, 4), "coverage": round(coverage, 3), "basis": basis,
            "next_reset": sources[low]["next_reset"] if low else None,
            "sources": [{"source": s, "weight": w} for s, w in sorted(weights.items(), key=lambda kv: -kv[1])]}


# ---- providers per mode (doc 09 item 4) ----------------------------------------------------------------------------
def _first_route(role: str) -> List[str]:
    try:
        routes = json.loads(ROUTES_PATH.read_text(encoding="utf-8")).get("routes", {})
    except Exception:
        return []
    route, seen = routes.get(role, routes.get("default")), set()
    while isinstance(route, str) and route not in seen:
        seen.add(route)
        route = routes.get(route)
    return list(route) if isinstance(route, list) else []


def modes(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Each model route's measured speed and success, for conversation (physical and shared roles) and thinking
    (mental and shared roles), with the order the measurements suggest. Advisory: nothing here changes a route."""
    out = {}
    for mode, pools, role in (("conversation", ("physical", "shared"), "forebrain"), ("thinking", ("mental", "shared"), "thought")):
        groups: Dict[str, List[Dict[str, Any]]] = {}
        for r in rows:
            if r["pool"] in pools and r["provider"] not in ("edge-tts", "jev"):
                groups.setdefault(f"{r['provider']}:{r['model'] or ''}", []).append(r)
        measured, few = [], []
        for ref, rs in groups.items():
            ok = [r for r in rs if r["result"] == "answered"]
            lat = [r["latency_ms"] for r in ok if r["latency_ms"] is not None]
            item = {"ref": ref, "calls": len(rs), "answered": len(ok), "success": round(len(ok) / len(rs), 3),
                    "rate_limited": sum(r["http_status"] == 429 for r in rs),
                    "median_ms": round(statistics.median(lat)) if lat else None,
                    "went_to": sorted({r["source"] for r in rs}), "last_at": rs[-1]["at"]}
            (measured if len(rs) >= MIN_CALLS else few).append(item)
        floor = 0.9 if mode == "conversation" else 0.8
        good = [m for m in measured if m["success"] >= floor and m["median_ms"] is not None]
        if mode == "conversation":
            good.sort(key=lambda m: m["median_ms"])
        else:
            good.sort(key=lambda m: (-m["success"], m["median_ms"]))
        current = _first_route(role)
        seen = {m["ref"] for m in measured} | {m["ref"] for m in few}
        out[mode] = {"route_now": current, "measured": sorted(measured, key=lambda m: -m["calls"]),
                     "too_few_calls": sorted(few, key=lambda m: -m["calls"]),
                     "never_called": [ref for ref in current if ref not in seen],
                     "suggested_order": [m["ref"] for m in good],
                     "rule": (f"at least {MIN_CALLS} calls and {int(floor * 100)}% answered, then "
                              + ("fastest first" if mode == "conversation" else "most reliable first, then fastest"))}
    return out


# ---- the whole picture, cached ------------------------------------------------------------------------------------------
_cache: Dict[str, Any] = {"at": -1e18, "state": None}
_lock = threading.Lock()
_last_tired = -1e18


def state(now: Optional[float] = None, fresh: bool = False) -> Dict[str, Any]:
    """Every source and both pools. Never raises: on a failure both pools are unknown, which changes nothing."""
    now = time.time() if now is None else now
    with _lock:
        if not fresh and _cache["state"] is not None and 0 <= now - _cache["at"] < CACHE_S:
            return _cache["state"]
    try:
        rows = _rows(now - HISTORY_DAYS * 86400)
        sources = {s: source_state(s, rows, now) for s in sorted({r["source"] for r in rows if r["at"] >= now - 86400})}
        pools = {p: pool_state(p, rows, sources, now) for p in ("physical", "mental")}
        out = {"enabled": energy_on(), "at": now, "pools": pools,
               "sources": sorted(sources.values(), key=lambda s: -s["calls_24h"]), "modes": modes(rows),
               "error": None}
    except Exception as e:
        out = {"enabled": energy_on(), "at": now, "error": f"{type(e).__name__}: {e}", "sources": [], "modes": {},
               "pools": {p: {"energy": None, "known_part": None, "coverage": 0.0, "basis": "the log could not be read",
                             "next_reset": None, "sources": []} for p in ("physical", "mental")}}
    with _lock:
        _cache.update(at=now, state=out)
    return out


def pace(now: Optional[float] = None) -> Dict[str, Any]:
    """How far apart her self-chosen thinking is spaced: factor 1 at full or unknown energy, PACE_FULL / energy below
    it, and rest below REST_BELOW."""
    if not energy_on():
        return {"on": False, "factor": 1.0, "rest": False, "mental": None, "why": ""}
    s = state(now)
    m = s["pools"]["mental"]["energy"]
    if m is None or m >= PACE_FULL:
        return {"on": True, "factor": 1.0, "rest": False, "mental": m, "why": ""}
    nxt = s["pools"]["mental"]["next_reset"]
    back = f", until quota refreshes around {_hhmm(nxt)}" if nxt else ""
    if m < REST_BELOW:
        return {"on": True, "factor": 1.0, "rest": True, "mental": m,
                "why": f"mental energy {m:.0%}: my own thinking rests{back}"}
    factor = PACE_FULL / m
    return {"on": True, "factor": factor, "rest": False, "mental": m,
            "why": f"mental energy {m:.0%}: thinking {factor:.1f}x less often{back}"}


def feel_low(mind: Any, now: Optional[float] = None) -> None:
    """Low mental energy adds a little fatigue through doc 02's feelings, at most once an hour."""
    global _last_tired
    if not energy_on():
        return
    now = time.time() if now is None else now
    m = state(now)["pools"]["mental"]["energy"]
    if m is None or m >= LOW_FATIGUE_BELOW or now - _last_tired < LOW_FATIGUE_EVERY_S:
        return
    feelings = getattr(mind, "feelings", None)
    if feelings is None or not hasattr(feelings, "on_low_energy"):
        return
    _last_tired = now
    try:
        feelings.on_low_energy(LOW_FATIGUE, f"mental energy is {m:.0%} of today's quota: a little tiredness", m)
    except Exception as e:
        print(f"[energy] could not add fatigue: {type(e).__name__}: {e}", flush=True)


def prompt_block(now: Optional[float] = None) -> str:
    """For her conversation prompt, only when something is low: so she can say so honestly. Empty otherwise."""
    if not energy_on():
        return ""
    try:
        s = state(now)
        lines = []
        ph = s["pools"]["physical"]
        if ph["energy"] is not None and ph["energy"] < PHYSICAL_LOW:
            back = f" It refreshes around {_hhmm(ph['next_reset'])}." if ph["next_reset"] else ""
            lines.append(f"The free quota that carries my replies and voice is nearly spent today: about "
                         f"{ph['energy']:.0%} left.{back} Talking with Master is never cut short for it. If my replies "
                         f"start failing or slowing, or he asks, I say so plainly.")
        p = pace(now)
        if p["rest"] or p["factor"] > 1:
            lines.append(f"If asked what you have been doing or why you explored less: you have been thinking on your "
                         f"own less often to save quota ({p['why']}). You still hear and answer Master as always.")
        return "<my_energy>\n" + "\n".join(lines) + "\n</my_energy>" if lines else ""
    except Exception as e:
        print(f"[energy] prompt block failed: {type(e).__name__}: {e}", flush=True)
        return ""
