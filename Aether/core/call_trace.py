"""
Every model call Aether makes goes into the trace ring buffer (thought_traces.db, the last MAX_TRACES_CAP), whoever made it and
however it went: the language-model gateway (core/omniroute_client.py) and the rerankers (core/decision_router.py)
hand each call here. Recording never holds the caller up: a call is put on a queue and a background thread writes
it. If the queue is ever full the call is not recorded, and the next one that is says how many were lost.
"""
import atexit
import queue
import threading
import time
from typing import Any, Dict, List, Optional

LLM_CALL, RERANK_CALL = "LLM_CALL", "RERANK_CALL"
QUEUE_SIZE = 5000
TEXT_CAP = 20000          # characters kept of any one prompt or reply

_q: "queue.Queue[Dict[str, Any]]" = queue.Queue(maxsize=QUEUE_SIZE)
_lost = 0
_lost_lock = threading.Lock()
_worker: Optional[threading.Thread] = None
_worker_lock = threading.Lock()
_store = None             # set by tests; otherwise the shared trace store


def _cut(s: Any) -> str:
    s = s if isinstance(s, str) else str(s or "")
    return s if len(s) <= TEXT_CAP else s[:TEXT_CAP] + f"... [{len(s) - TEXT_CAP} more characters]"


def record(category: str, *, role: str, ok: bool, summary: str, model: str = "", latency_ms: float = 0.0,
           messages: Optional[List[Dict[str, Any]]] = None, reply: str = "", detail: Optional[Dict[str, Any]] = None
           ) -> None:
    """Queues one call for the trace buffer and returns at once."""
    global _lost
    entry = {"category": category, "role": role, "ok": ok, "summary": summary, "model": model,
             "latency_ms": latency_ms, "messages": messages or [], "reply": reply, "detail": detail or {},
             "at": time.time()}
    _ensure_worker()
    try:
        _q.put_nowait(entry)
    except queue.Full:
        with _lost_lock:
            _lost += 1


def _ensure_worker() -> None:
    global _worker
    if _worker is not None and _worker.is_alive():
        return
    with _worker_lock:
        if _worker is None or not _worker.is_alive():
            _worker = threading.Thread(target=_drain, name="call-trace-writer", daemon=True)
            _worker.start()


def _write(e: Dict[str, Any]) -> None:
    global _lost
    store = _store
    if store is None:
        from core.thought_trace_store import get_thought_trace_store
        store = get_thought_trace_store()
    with _lost_lock:
        lost, _lost = _lost, 0
    detail = dict(e["detail"], role=e["role"], ok=e["ok"], called_at=e["at"])
    if lost:
        detail["calls_not_recorded_before_this"] = lost
    store.record_trace(
        category=e["category"], thought=e["summary"],
        conversation_chain=[{**m, "content": _cut(m.get("content"))} for m in e["messages"]],
        raw_response=_cut(e["reply"]), model=e["model"] or "none answered", latency_ms=e["latency_ms"],
        telemetry_snapshot={"role": e["role"], "ok": e["ok"]}, llm_call=detail, turn_type=e["role"])


def _drain() -> None:
    while True:
        e = _q.get()
        try:
            _write(e)
        except Exception as ex:          # the buffer itself failing must not stop later calls being recorded
            print(f"[call_trace] could not record a {e.get('category')} call: {ex}", flush=True)
        finally:
            _q.task_done()


def flush(timeout: float = 5.0) -> bool:
    """Waits (up to timeout) until every queued call is written. For tests and process exit."""
    end = time.time() + timeout
    while _q.unfinished_tasks and time.time() < end:
        time.sleep(0.02)
    return not _q.unfinished_tasks


atexit.register(flush, 2.0)
