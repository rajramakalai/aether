"""
Asking Master on Telegram before she builds a tool for a guest's need (owner, 2026-12-13): "no" drops it, "yes"
starts it at once, and no answer within ASK_WAIT_S starts it. If the message cannot be sent, she builds anyway.

Her own needs and Master's do not come here; they build as before. Asks still waiting are kept in data/owner_asks.json,
so a restart re-arms them with the time they have left. Only messages from Master's own chat are read.
"""
from __future__ import annotations

import json
import os
import re
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

BASE_DIR = Path(__file__).resolve().parent.parent
STORE = Path(os.getenv("AETHER_OWNER_ASKS", str(BASE_DIR / "data" / "owner_asks.json")))
ASK_WAIT_S = float(os.getenv("AETHER_ASK_WAIT_S", "1800"))
POLL_S = 25                                  # Telegram long-poll wait
API = "https://api.telegram.org/bot{token}/{method}"
_YES = re.compile(r"^\s*(?:yes|y|yeah|yep|yup|ok|okay|sure|go|go ahead|build it|do it|start)\b", re.I)
_NO = re.compile(r"^\s*(?:no|n|nope|don'?t|do not|stop|cancel|skip)\b", re.I)

_lock = threading.RLock()
_pending: Dict[str, Dict[str, Any]] = {}     # ask_id -> {ask_id, brief, person, name, asked_at, message_id}
_timers: Dict[str, threading.Timer] = {}
_on_go: Optional[Callable[[str, str, str, str], None]] = None      # (brief, person, name, how)
_on_drop: Optional[Callable[[str, str, str], None]] = None         # (brief, person, name)
_on_unheard: Optional[Callable[[str, str, str], None]] = None      # (brief, person, name)
_poller: Optional[threading.Thread] = None
_offset = 0
_other_reader = False      # Telegram said another program is reading this bot's messages (409)


def _token() -> str:
    return os.getenv("AETHER_TELEGRAM_BOT_TOKEN", "").strip()


def _chat_id() -> str:
    """Master's chat: from the environment, else the default the Telegram daemon has always used."""
    cid = os.getenv("AETHER_TELEGRAM_CHAT_ID", "").strip() or os.getenv("TELEGRAM_CHAT_ID", "").strip()
    if cid:
        return cid
    try:
        src = (BASE_DIR / "telegram" / "aether_telegram_daemon.py").read_text(encoding="utf-8")
        m = re.search(r'TELEGRAM_CHAT_ID\s*=\s*os\.getenv\("TELEGRAM_CHAT_ID",\s*"(-?\d+)"\)', src)
        return m.group(1) if m else ""
    except OSError:
        return ""


def _call(method: str, body: Dict[str, Any], timeout: float = 10.0) -> Optional[Dict[str, Any]]:
    """One Bot API call; None when it fails (never raises, never logs the token)."""
    import requests
    token = _token()
    if not token:
        return None
    try:
        r = requests.post(API.format(token=token, method=method), json=body, timeout=timeout)
        data = r.json()
        if method == "getUpdates" and data.get("error_code") == 409:
            _heard_other_reader()
        return data if data.get("ok") else None
    except Exception as e:      # noqa: BLE001
        print(f"[owner-ping] Telegram {method} failed: {type(e).__name__}", flush=True)
        return None


def _heard_other_reader() -> None:
    global _other_reader
    if not _other_reader:
        print("[owner-ping] another program reads this bot's updates; answers may not reach me", flush=True)
    _other_reader = True


def _send(text: str, buttons: Optional[List[Dict[str, str]]] = None) -> Optional[int]:
    chat = _chat_id()
    if not chat:
        return None
    body: Dict[str, Any] = {"chat_id": chat, "text": text[:4000]}
    if buttons:
        body["reply_markup"] = {"inline_keyboard": [buttons]}
    res = _call("sendMessage", body)
    return int(res["result"]["message_id"]) if res else None


def _save() -> None:
    with _lock:
        try:
            STORE.parent.mkdir(parents=True, exist_ok=True)
            tmp = STORE.with_suffix(".tmp")
            tmp.write_text(json.dumps(list(_pending.values()), indent=1), encoding="utf-8")
            tmp.replace(STORE)
        except OSError as e:
            print(f"[owner-ping] could not keep the waiting asks: {e}", flush=True)


def _arm(ask: Dict[str, Any]) -> None:
    left = max(0.0, float(ask["asked_at"]) + ASK_WAIT_S - time.time())
    t = threading.Timer(left, _resolve, args=(ask["ask_id"], "timeout"))
    t.daemon = True
    _timers[ask["ask_id"]] = t
    t.start()


def register(on_go: Callable[[str, str, str, str], None], on_drop: Callable[[str, str, str], None],
             on_unheard: Optional[Callable[[str, str, str], None]] = None) -> int:
    """Her mind's handlers for an answer; re-arms asks a restart left waiting. Returns how many were re-armed."""
    global _on_go, _on_drop, _on_unheard
    _on_go, _on_drop, _on_unheard = on_go, on_drop, on_unheard
    try:
        saved = json.loads(STORE.read_text(encoding="utf-8")) if STORE.exists() else []
    except (OSError, ValueError):
        saved = []
    with _lock:
        for ask in saved:
            if isinstance(ask, dict) and ask.get("ask_id") and ask["ask_id"] not in _pending:
                _pending[ask["ask_id"]] = ask
                _arm(ask)
        n = len(_pending)
    if n:
        _start_poller()
    return n


def ask_before_build(brief: str, person: str, name: str) -> bool:
    """Messages Master; True when it went out (the build then waits for his answer), False when it could not."""
    if not (_token() and _chat_id()):
        return False
    ask_id = uuid.uuid4().hex[:8]
    mins = int(round(ASK_WAIT_S / 60))
    text = (f"While talking with {name}, I found I need a tool I don't have yet, so I'd like to build one:\n\n"
            f"{' '.join(str(brief).split())[:700]}\n\n"
            f"Say no to stop me, or yes to start now. If I don't hear from you in {mins} minutes, I'll start building it.")
    mid = _send(text, buttons=[{"text": "Yes, build it", "callback_data": f"ask:{ask_id}:yes"},
                               {"text": "No", "callback_data": f"ask:{ask_id}:no"}])
    if mid is None:
        return False
    ask = {"ask_id": ask_id, "brief": brief, "person": person, "name": name, "asked_at": time.time(), "message_id": mid}
    with _lock:
        _pending[ask_id] = ask
        _save()
        _arm(ask)
    _start_poller()
    return True


def pending() -> List[Dict[str, Any]]:
    with _lock:
        return [dict(a) for a in _pending.values()]


def _resolve(ask_id: str, how: str) -> bool:
    """how: "yes", "no" or "timeout". Only the first answer counts."""
    with _lock:
        ask = _pending.pop(ask_id, None)
        t = _timers.pop(ask_id, None)
        if ask is None:
            return False
        _save()
    if t is not None and how != "timeout":
        t.cancel()
    mins = int(round(ASK_WAIT_S / 60))
    try:
        if how == "timeout" and _other_reader:
            # his answer may have gone to the other reader: not built, and she says why instead of "no answer"
            _send("I couldn't read replies here (another program is reading this bot's messages), so I don't "
                  "know if you answered, and I haven't built it. If you want it, ask me on my page.")
            if _on_unheard:
                _on_unheard(ask["brief"], ask["person"], ask["name"])
        elif how == "no":
            _send("Okay, I won't build it.")
            if _on_drop:
                _on_drop(ask["brief"], ask["person"], ask["name"])
        else:
            _send("Starting it now." if how == "yes" else f"No answer in {mins} minutes, so I've started building it.")
            if _on_go:
                _on_go(ask["brief"], ask["person"], ask["name"], how)
    except Exception as e:      # noqa: BLE001
        print(f"[owner-ping] acting on the answer failed: {e}", flush=True)
    return True


def _handle(update: Dict[str, Any], chat: str) -> None:
    cq = update.get("callback_query")
    if cq:
        if str(((cq.get("message") or {}).get("chat") or {}).get("id")) != chat:
            return
        _call("answerCallbackQuery", {"callback_query_id": cq.get("id")})
        parts = str(cq.get("data") or "").split(":")
        if len(parts) == 3 and parts[0] == "ask" and parts[2] in ("yes", "no"):
            _resolve(parts[1], parts[2])
        return
    msg = update.get("message") or {}
    if str((msg.get("chat") or {}).get("id")) != chat:
        return
    text = str(msg.get("text") or "")
    how = "no" if _NO.match(text) else ("yes" if _YES.match(text) else None)
    if how is None:
        return
    sent_at = float(msg.get("date") or 0)
    reply_to = (msg.get("reply_to_message") or {}).get("message_id")
    with _lock:
        waiting = sorted(_pending.values(), key=lambda a: a["asked_at"])
        target = next((a for a in waiting if reply_to and a.get("message_id") == reply_to), None)
        if target is None and waiting and sent_at >= waiting[-1]["asked_at"] - 5:
            target = waiting[-1]                      # a plain yes or no answers the newest ask
    if target is not None:
        _resolve(target["ask_id"], how)


def _poll() -> None:
    global _offset, _poller
    chat = _chat_id()
    while True:
        with _lock:
            if not _pending:
                _poller = None
                return
        res = _call("getUpdates", {"offset": _offset, "timeout": POLL_S,
                                   "allowed_updates": ["message", "callback_query"]}, timeout=POLL_S + 10)
        if res is None:
            time.sleep(10)
            continue
        for upd in res.get("result") or []:
            _offset = max(_offset, int(upd.get("update_id", 0)) + 1)
            try:
                _handle(upd, chat)
            except Exception as e:      # noqa: BLE001
                print(f"[owner-ping] could not read an update: {e}", flush=True)


def _start_poller() -> None:
    global _poller
    with _lock:
        if _poller is not None and _poller.is_alive():
            return
        _poller = threading.Thread(target=_poll, name="owner-ping", daemon=True)
        _poller.start()
