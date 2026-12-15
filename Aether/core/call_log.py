"""
The permanent call log (design doc 09): one row for every request Aether sends to a model or voice provider, kept for
good, unlike the trace ring buffer (core/call_trace.py), which overwrites old calls. No message text is kept: when,
which provider and model, for what role and energy pool, tokens in and out, how it went, how long it took, and the
rate-limit headers the provider sent back. A value the provider did not give stays NULL, never a guess.

Writers: the language-model gateway (core/omniroute_client.py), the rerankers (core/decision_router.py) and Edge-TTS
(server.py). Read it with scripts/call_report.py.
"""
import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Dict, Iterable, Optional
from urllib.parse import urlparse

DB_PATH = Path(__file__).resolve().parent.parent / "data" / "call_log.db"

# Physical energy: hearing, speaking and the conversation itself. Mental: her inner life. "shared" roles serve both
# (the decision model and rerankers judge turns in conversation and steps of her thinking alike).
POOLS = {
    "forebrain": "physical", "gate": "physical", "tracker": "physical", "speech": "physical",
    "thought": "mental", "explorer": "mental", "verifier": "mental", "introspection": "mental",
    "summarizer": "mental", "background": "mental", "validator": "mental", "overseer": "mental", "judge": "mental",
    "decision": "shared", "reranker": "shared", "default": "shared",
}

# Response headers kept: anything about rate limits or quota, plus OmniRoute's note of where it really sent the call.
_KEEP = ("ratelimit", "rate-limit", "retry-after", "quota")
_OMNI = ("x-omniroute-provider", "x-omniroute-model", "x-omniroute-fallback-attempts", "x-omniroute-response-cost")

_lock = threading.Lock()
_conn: Optional[sqlite3.Connection] = None
_conn_path: Optional[Path] = None


def pool_of(role: str) -> str:
    return POOLS.get(role, "unknown")


def limit_headers(headers: Any) -> Dict[str, str]:
    """The rate-limit and routing headers of a response, names in lower case; {} when there are none."""
    try:
        items = list(headers.items()) if headers is not None else []
    except Exception:
        return {}
    kept = {}
    for k, v in items:
        name = str(k).lower()
        if any(s in name for s in _KEEP) or name in _OMNI:
            kept[name] = str(v)
    return kept


def _connect() -> sqlite3.Connection:
    global _conn, _conn_path
    if _conn is None or _conn_path != DB_PATH:
        DB_PATH.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(DB_PATH), timeout=5.0, check_same_thread=False)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("""CREATE TABLE IF NOT EXISTS calls (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            at REAL NOT NULL,              -- unix time the request was sent
            day TEXT NOT NULL,             -- UTC date of `at`
            provider TEXT NOT NULL,        -- who Aether sent it to (omniroute, groq, edge-tts ...)
            upstream TEXT,                 -- where a router really sent it, from its headers; NULL when not told
            model TEXT,                    -- the model asked for
            served_model TEXT,             -- the model a router says answered; NULL when not told
            role TEXT NOT NULL,
            pool TEXT NOT NULL,            -- physical, mental, shared or unknown
            tokens_in INTEGER,             -- NULL when the reply did not say
            tokens_out INTEGER,
            result TEXT NOT NULL,
            http_status INTEGER,
            latency_ms REAL,
            limits TEXT                    -- JSON of the rate-limit headers; NULL when none came back
        )""")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_calls_day ON calls(day)")
        conn.commit()
        _conn, _conn_path = conn, DB_PATH
    return _conn


def _int(v: Any) -> Optional[int]:
    try:
        return int(v) if v is not None else None
    except (TypeError, ValueError):
        return None


def log(*, provider: str, role: str, result: str, model: str = "", at: Optional[float] = None,
        tokens_in: Optional[int] = None, tokens_out: Optional[int] = None, http_status: Optional[int] = None,
        latency_ms: Optional[float] = None, limits: Optional[Dict[str, str]] = None) -> None:
    """Writes one call. Never raises: a broken log must not break a call, so a failure is printed instead."""
    at = time.time() if at is None else at
    limits = limits or {}
    row = (at, time.strftime("%Y-%m-%d", time.gmtime(at)), provider, limits.get("x-omniroute-provider"), model or None,
           limits.get("x-omniroute-model"), role, pool_of(role), _int(tokens_in), _int(tokens_out), result,
           _int(http_status), latency_ms, json.dumps(limits, sort_keys=True) if limits else None)
    try:
        with _lock:
            conn = _connect()
            conn.execute("INSERT INTO calls (at, day, provider, upstream, model, served_model, role, pool, tokens_in,"
                         " tokens_out, result, http_status, latency_ms, limits) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                         row)
            conn.commit()
    except Exception as e:
        print(f"[call_log] could not log a {provider} call: {type(e).__name__}: {e}", flush=True)


def log_attempts(role: str, attempts: Iterable[Dict[str, Any]]) -> None:
    """The gateway's attempts for one call: a row for each request actually sent (skipped models sent nothing)."""
    for a in attempts:
        if "url" not in a:
            continue
        usage = a.get("usage") or {}
        log(provider=a["ref"].split(":", 1)[0], model=a["ref"].split(":", 1)[1] if ":" in a["ref"] else "",
            role=role, result=a.get("result", "unknown"), at=a.get("at"), tokens_in=usage.get("prompt_tokens"),
            tokens_out=usage.get("completion_tokens"), http_status=a.get("status"), latency_ms=a.get("latency_ms"),
            limits=a.get("limits"))


def provider_of_url(url: str) -> str:
    """nvidia, jina, voyage ... from a provider's address."""
    host = urlparse(url).hostname or url
    parts = host.split(".")
    return parts[-2] if len(parts) >= 2 else host
