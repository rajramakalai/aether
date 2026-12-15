"""Aether Agent Room service: posting, unread queue, token auth, and helper dispatch."""
import re
import threading
from typing import Any, Dict, List, Optional

from room.adapters import AdapterFn, get_adapter
from room.store import DEFAULT_DB_PATH, RoomStore


class RoomService:
    def __init__(
        self,
        db_path: str = DEFAULT_DB_PATH,
        seed_defaults: bool = True,
        adapters: Optional[Dict[str, AdapterFn]] = None,
    ):
        self.store = RoomStore(db_path=db_path, seed_defaults=seed_defaults)
        self._custom_adapters = dict(adapters or {})

    def _adapter_for(self, kind: str) -> Optional[AdapterFn]:
        if kind in self._custom_adapters:
            return self._custom_adapters[kind]
        return get_adapter(kind)

    @staticmethod
    def _is_mentioned(member: Dict[str, Any], text: str) -> bool:
        low = (text or "").lower()
        mid = member["member_id"].lower()
        first = (member.get("name") or mid).split()[0].lower()
        for handle in {mid, first}:
            if handle and re.search(rf"(?<![a-z0-9_])@{re.escape(handle)}\b", low):
                return True
        return False

    def should_answer(self, member: Dict[str, Any], msg: Dict[str, Any]) -> bool:
        if not member.get("enabled"):
            return False
        if msg.get("sender") == member["member_id"]:
            return False
        # Never allow automated helpers to ping-pong endlessly off each other.
        if msg.get("sender_kind") in ("model", "harness"):
            return False
        if msg.get("kind") == "system":
            return False
        mentioned = self._is_mentioned(member, msg.get("text", ""))
        if msg.get("sender_kind") == "agent" and not mentioned:
            return False
        when = member.get("when_to_answer", "puzzled")
        if when == "all":
            return msg.get("kind") in ("idea", "puzzled", "chat") or mentioned
        if when == "puzzled":
            return msg.get("kind") == "puzzled" or mentioned
        if when == "idea":
            return msg.get("kind") == "idea" or mentioned
        if when == "mention":
            return mentioned
        return False

    def _run_helper(self, member: Dict[str, Any], msg: Dict[str, Any], recent: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        adapter = self._adapter_for(member["kind"])
        if adapter is None:
            return None
        if not self.store.consume_daily_cap(member["member_id"]):
            return None
        try:
            reply_text = adapter(member, msg, recent)
        except Exception as exc:
            print(f"[room] helper {member['member_id']} failed: {type(exc).__name__}: {exc}", flush=True)
            return None
        if not reply_text or not reply_text.strip():
            return None
        self.store.touch_member(member["member_id"])
        return self.store.add_message(
            sender=member["member_id"],
            sender_kind=member["kind"],
            kind="reply",
            topic=msg.get("topic", ""),
            text=reply_text.strip(),
            reply_to_id=msg["id"],
            read_by_aether=False,
        )

    def post(
        self,
        text: str,
        kind: str = "chat",
        sender: str = "aether",
        sender_kind: str = "aether",
        topic: str = "",
        reply_to_id: Optional[int] = None,
        trigger_helpers: bool = True,
        sync_helpers: bool = False,
    ) -> Dict[str, Any]:
        msg = self.store.add_message(
            sender=sender,
            sender_kind=sender_kind,
            kind=kind,
            topic=topic,
            text=text,
            reply_to_id=reply_to_id,
        )
        if trigger_helpers and sender_kind in ("aether", "owner", "agent"):
            recent = self.store.list_messages(limit=10)
            candidates = [
                m for m in self.store.list_members()
                if (m["kind"] in ("model", "harness") or (m.get("config") or {}).get("webhook_url"))
                and self.should_answer(m, msg)
            ]
            for m in candidates:
                if sync_helpers:
                    self._run_helper(m, msg, recent)
                else:
                    threading.Thread(
                        target=self._run_helper,
                        args=(m, msg, recent),
                        name=f"aether-room-{m['member_id']}",
                        daemon=True,
                    ).start()
        return msg

    def unread_for_aether(self, limit: int = 5) -> List[Dict[str, Any]]:
        """Non-destructive peek of unread room messages for Aether."""
        return self.store.unread_for_aether(limit=limit)

    def mark_read(self, up_to_id: int) -> int:
        """Marks messages up to `up_to_id` as read after Aether has actually consumed them."""
        return self.store.mark_read(up_to_id)

    def member_of(self, request: Any) -> Optional[Dict[str, Any]]:
        """Checks X-Room-Token or `Authorization: Bearer room_...` against SHA-256 hashes in room.db."""
        headers = getattr(request, "headers", None) or {}
        tok = (headers.get("x-room-token") or headers.get("X-Room-Token") or "").strip()
        if not tok:
            auth = (headers.get("authorization") or headers.get("Authorization") or "").strip()
            if auth.lower().startswith("bearer "):
                cand = auth[7:].strip()
                if cand.startswith("room_"):
                    tok = cand
        if not tok or not tok.startswith("room_"):
            return None
        return self.store.lookup_by_token(tok)


_room_lock = threading.Lock()
_room: Optional[RoomService] = None


def get_room() -> RoomService:
    global _room
    with _room_lock:
        if _room is None:
            _room = RoomService()
        return _room


def set_room(service: Optional[RoomService]) -> None:
    """Overrides the process-wide room service (used in tests)."""
    global _room
    with _room_lock:
        _room = service
