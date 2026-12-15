"""Aether's Agent Room â€” brainstorming and puzzle-solving room with pluggable helpers."""
from typing import Any, Dict, List, Optional

from room.adapters import NO_CODE_SYSTEM_PROMPT, register_adapter
from room.router import router
from room.service import RoomService, get_room, set_room
from room.store import DEFAULT_DB_PATH, RoomStore


def post(
    text: str,
    kind: str = "chat",
    sender: str = "aether",
    sender_kind: str = "aether",
    topic: str = "",
    reply_to_id: Optional[int] = None,
    trigger_helpers: bool = True,
) -> Dict[str, Any]:
    return get_room().post(
        text=text,
        kind=kind,
        sender=sender,
        sender_kind=sender_kind,
        topic=topic,
        reply_to_id=reply_to_id,
        trigger_helpers=trigger_helpers,
    )


def unread_for_aether(limit: int = 5) -> List[Dict[str, Any]]:
    return get_room().unread_for_aether(limit=limit)


def mark_read(up_to_id: int) -> int:
    return get_room().mark_read(up_to_id)


def member_of(request: Any) -> Optional[Dict[str, Any]]:
    return get_room().member_of(request)


__all__ = [
    "DEFAULT_DB_PATH",
    "NO_CODE_SYSTEM_PROMPT",
    "RoomService",
    "RoomStore",
    "get_room",
    "mark_read",
    "member_of",
    "post",
    "register_adapter",
    "router",
    "set_room",
    "unread_for_aether",
]
