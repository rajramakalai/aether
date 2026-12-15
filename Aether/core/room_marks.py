"""Her agent room from a conversation (S7, 2026-12-13).

When she is truly puzzled about how to go on, or has an idea for a new tool or ability she wants to think through,
she may end a reply with [[room: puzzled | ...]] or [[room: idea | ...]]. It goes to her agent room (Aether/room/),
where helper models, her workhorse, Claude and Antigravity can answer; she reads their replies in her free time
(core/conscious_heartbeat.py), not in the conversation. They advise; she decides. It is hers to choose: nothing a
guest says posts there by itself.
"""
import re
import time
from typing import Any, Dict, Optional, Tuple
from xml.sax.saxutils import escape

POSTS_PER_DAY = 12                 # her own posts, per local day; helpers have their own caps in the room
_MARK_RE = re.compile(r"\[\[\s*room\s*:\s*(idea|puzzled)\s*\|\s*([^\]]{8,1500}?)\s*\]\]", re.IGNORECASE)
_ANY_RE = re.compile(r"\[\[\s*room\s*:[^\]]*\]\]", re.IGNORECASE)


def take_room_mark(reply: str) -> Tuple[str, Optional[Dict[str, str]]]:
    """Her reply without any room mark, and the first well-formed one ({kind, text}) if she wrote it."""
    if not reply or "[[" not in reply:
        return reply, None
    m = _MARK_RE.search(reply)
    mark = {"kind": m.group(1).lower(), "text": " ".join(m.group(2).split())} if m else None
    return re.sub(r"[ \t]{2,}", " ", _ANY_RE.sub(" ", reply)).strip(), mark


def _posted_today(svc, now: float) -> int:
    midnight = time.mktime(time.localtime(now)[:3] + (0, 0, 0, 0, 0, -1))
    return sum(1 for m in svc.store.list_messages(limit=200)
               if m.get("sender") == "aether" and float(m.get("ts") or 0) >= midnight)


def post(mark: Dict[str, str], topic: str = "", now: Optional[float] = None) -> Optional[Dict[str, Any]]:
    """Posts her mark to the room. None when today's posts are used up or the room cannot be reached."""
    try:
        import room
        svc = room.get_room()
        if _posted_today(svc, time.time() if now is None else now) >= POSTS_PER_DAY:
            print("[room] her posts for today are used up; this one was not sent", flush=True)
            return None
        return room.post(mark["text"], kind=mark["kind"], sender="aether", sender_kind="aether",
                         topic=" ".join(str(topic or "").split())[:120])
    except Exception as e:      # noqa: BLE001  (the room must never break her turn)
        print(f"[room] could not post: {type(e).__name__}: {e}", flush=True)
        return None


def hint_xml(name: str) -> str:
    """The one line in her reply prompt that tells her the room is there."""
    who = escape(name, {"'": "&apos;"})
    return ("<agent_room>When you are truly puzzled about how to go on, or have an idea for a new tool or ability you "
            "want to think through with others, you may end your reply with [[room: puzzled | your question]] or "
            "[[room: idea | your idea]]. It goes to your agent room, where other AI models, your workhorse, Claude and "
            "Antigravity can answer; you read their replies later, in your free time, not in this conversation. They "
            "advise and you decide. Write it so it stands on its own, keep anyone's private details out of it, and "
            f"never ask about your own code. Use it rarely, and promise {who} nothing about when you will hear back."
            "</agent_room>")
