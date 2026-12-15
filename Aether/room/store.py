"""SQLite persistence for Aether's Agent Room (data/room.db)."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import secrets
import sqlite3
import threading
import time
from typing import Any, Dict, List, Optional

DEFAULT_DB_PATH = str(Path(__file__).resolve().parent.parent / "data" / "room.db")

VALID_KINDS = ("model", "harness", "agent")
VALID_TRIGGERS = ("all", "puzzled", "idea", "mention")
VALID_MSG_KINDS = ("idea", "puzzled", "chat", "reply", "system")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS members (
    member_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    kind TEXT NOT NULL,
    config_json TEXT NOT NULL DEFAULT '{}',
    when_to_answer TEXT NOT NULL DEFAULT 'puzzled',
    daily_cap INTEGER NOT NULL DEFAULT 15,
    enabled INTEGER NOT NULL DEFAULT 1,
    token_sha256 TEXT UNIQUE,
    last_seen REAL,
    created_at REAL NOT NULL,
    revoked_at REAL
);
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    sender TEXT NOT NULL,
    sender_kind TEXT NOT NULL,
    kind TEXT NOT NULL DEFAULT 'chat',
    topic TEXT NOT NULL DEFAULT '',
    text TEXT NOT NULL,
    reply_to_id INTEGER,
    read_by_aether INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_room_messages_unread ON messages(read_by_aether, id);
CREATE TABLE IF NOT EXISTS usage (
    member_id TEXT NOT NULL,
    day TEXT NOT NULL,
    n INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (member_id, day)
);
"""

# Seeded defaults (no tokens are ever minted automatically; keys come from env at call time).
DEFAULT_MEMBERS: List[Dict[str, Any]] = [
    {
        "member_id": "claude_go",
        "name": "Claude (OpenCode Go)",
        "kind": "model",
        "config": {
            "provider": "opencode-go",
            "url": "https://opencode.ai/inference/go/openai/v1/chat/completions",
            "key_env": "OPENCODE_API_KEY",
            "model": "claude-haiku-5-5",
            "headers": {"x-opencode-session": "aether-room"},
            "timeout": 45,
        },
        "when_to_answer": "puzzled",
        "daily_cap": 15,
        "enabled": True,
    },
    {
        "member_id": "gemini_carbon",
        "name": "Gemini Carbon (Paid)",
        "kind": "model",
        "config": {
            "provider": "gemini-paid",
            "url": "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
            "key_env": "GEMINI_API_KEY",
            "model": "gemini-4-carbon",
            "body": {"reasoning_effort": "low"},
            "timeout": 45,
        },
        "when_to_answer": "puzzled",
        "daily_cap": 10,
        "enabled": True,
    },
    {
        "member_id": "workhorse",
        "name": "Workhorse",
        "kind": "harness",
        "config": {
            "url": "http://127.0.0.1:5016",
            "mode": "advisory",
            "timeout": 15,
        },
        "when_to_answer": "mention",
        "daily_cap": 10,
        "enabled": True,
    },
    {
        "member_id": "claude",
        "name": "Claude",
        "kind": "agent",
        "config": {"transport": "http-poll"},
        "when_to_answer": "all",
        "daily_cap": 50,
        "enabled": True,
    },
    {
        "member_id": "antigravity",
        "name": "Antigravity",
        "kind": "agent",
        "config": {"transport": "http-poll"},
        "when_to_answer": "all",
        "daily_cap": 50,
        "enabled": True,
    },
]


def _today_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def hash_room_token(raw_token: str) -> str:
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


class RoomStore:
    def __init__(self, db_path: str = DEFAULT_DB_PATH, seed_defaults: bool = True):
        self.db_path = str(db_path)
        self._lock = threading.RLock()
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        with self._conn() as c:
            c.executescript(_SCHEMA)
        if seed_defaults:
            self._seed_defaults()

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        return conn

    def _seed_defaults(self) -> None:
        now = time.time()
        with self._lock, self._conn() as c:
            for m in DEFAULT_MEMBERS:
                c.execute(
                    "INSERT OR IGNORE INTO members "
                    "(member_id, name, kind, config_json, when_to_answer, daily_cap, enabled, created_at) "
                    "VALUES (?,?,?,?,?,?,?,?)",
                    (
                        m["member_id"],
                        m["name"],
                        m["kind"],
                        json.dumps(m["config"]),
                        m["when_to_answer"],
                        int(m["daily_cap"]),
                        1 if m["enabled"] else 0,
                        now,
                    ),
                )

    @staticmethod
    def _member_dict(row: sqlite3.Row, used_today: int = 0) -> Dict[str, Any]:
        last_seen = row["last_seen"]
        online = bool(last_seen and (time.time() - float(last_seen) <= 300.0))
        return {
            "member_id": row["member_id"],
            "name": row["name"],
            "kind": row["kind"],
            "config": json.loads(row["config_json"] or "{}"),
            "when_to_answer": row["when_to_answer"],
            "daily_cap": int(row["daily_cap"]),
            "used_today": int(used_today),
            "enabled": bool(row["enabled"]),
            "has_token": bool(row["token_sha256"]) and row["revoked_at"] is None,
            "last_seen": last_seen,
            "online": online,
            "created_at": row["created_at"],
            "revoked_at": row["revoked_at"],
        }

    @staticmethod
    def _msg_dict(row: sqlite3.Row) -> Dict[str, Any]:
        return {
            "id": int(row["id"]),
            "ts": float(row["ts"]),
            "sender": row["sender"],
            "sender_kind": row["sender_kind"],
            "kind": row["kind"],
            "topic": row["topic"],
            "text": row["text"],
            "reply_to_id": row["reply_to_id"],
            "read_by_aether": bool(row["read_by_aether"]),
        }

    # ---- members -------------------------------------------------------------------
    def list_members(self) -> List[Dict[str, Any]]:
        day = _today_utc()
        with self._lock, self._conn() as c:
            rows = c.execute(
                "SELECT m.*, COALESCE(u.n, 0) AS used_today "
                "FROM members m LEFT JOIN usage u ON m.member_id = u.member_id AND u.day = ? "
                "ORDER BY m.kind, m.member_id",
                (day,),
            ).fetchall()
        return [self._member_dict(r, r["used_today"]) for r in rows]

    def get_member(self, member_id: str) -> Optional[Dict[str, Any]]:
        day = _today_utc()
        with self._lock, self._conn() as c:
            r = c.execute(
                "SELECT m.*, COALESCE(u.n, 0) AS used_today "
                "FROM members m LEFT JOIN usage u ON m.member_id = u.member_id AND u.day = ? "
                "WHERE m.member_id = ?",
                (day, member_id),
            ).fetchone()
        return self._member_dict(r, r["used_today"]) if r else None

    def upsert_member(
        self,
        member_id: str,
        name: str,
        kind: str,
        config: Optional[Dict[str, Any]] = None,
        when_to_answer: str = "puzzled",
        daily_cap: int = 15,
        enabled: bool = True,
    ) -> Dict[str, Any]:
        mid = "".join(ch for ch in member_id.strip().lower() if ch.isalnum() or ch in ("_", "-"))[:40]
        if not mid:
            raise ValueError("member_id must contain letters or digits")
        if kind not in VALID_KINDS:
            raise ValueError(f"kind must be one of {VALID_KINDS}")
        if when_to_answer not in VALID_TRIGGERS:
            raise ValueError(f"when_to_answer must be one of {VALID_TRIGGERS}")
        cap = max(0, min(500, int(daily_cap)))
        now = time.time()
        cfg_json = json.dumps(config or {})
        with self._lock, self._conn() as c:
            exists = c.execute("SELECT 1 FROM members WHERE member_id = ?", (mid,)).fetchone()
            if exists:
                c.execute(
                    "UPDATE members SET name=?, kind=?, config_json=?, when_to_answer=?, daily_cap=?, enabled=? "
                    "WHERE member_id=?",
                    (name.strip()[:80] or mid, kind, cfg_json, when_to_answer, cap, 1 if enabled else 0, mid),
                )
            else:
                c.execute(
                    "INSERT INTO members "
                    "(member_id, name, kind, config_json, when_to_answer, daily_cap, enabled, created_at) "
                    "VALUES (?,?,?,?,?,?,?,?)",
                    (mid, name.strip()[:80] or mid, kind, cfg_json, when_to_answer, cap, 1 if enabled else 0, now),
                )
        m = self.get_member(mid)
        assert m is not None
        return m

    def update_member(self, member_id: str, **fields: Any) -> Optional[Dict[str, Any]]:
        cur = self.get_member(member_id)
        if cur is None:
            return None
        name = fields.get("name", cur["name"])
        kind = fields.get("kind", cur["kind"])
        config = fields.get("config", cur["config"])
        when = fields.get("when_to_answer", cur["when_to_answer"])
        cap = fields.get("daily_cap", cur["daily_cap"])
        enabled = fields.get("enabled", cur["enabled"])
        return self.upsert_member(member_id, name, kind, config, when, cap, bool(enabled))

    def delete_member(self, member_id: str) -> bool:
        with self._lock, self._conn() as c:
            cur = c.execute("DELETE FROM members WHERE member_id = ?", (member_id,))
            return cur.rowcount > 0

    def mint_token(self, member_id: str) -> str:
        """Owner-only: mints a `room_...` token, stores only its SHA-256, returns raw token once."""
        if self.get_member(member_id) is None:
            raise KeyError(f"Unknown member: {member_id}")
        raw = "room_" + secrets.token_urlsafe(32)
        digest = hash_room_token(raw)
        with self._lock, self._conn() as c:
            c.execute(
                "UPDATE members SET token_sha256 = ?, revoked_at = NULL WHERE member_id = ?",
                (digest, member_id),
            )
        return raw

    def revoke_token(self, member_id: str) -> bool:
        now = time.time()
        with self._lock, self._conn() as c:
            cur = c.execute(
                "UPDATE members SET token_sha256 = NULL, revoked_at = ? WHERE member_id = ?",
                (now, member_id),
            )
            return cur.rowcount > 0

    def lookup_by_token(self, raw_token: str) -> Optional[Dict[str, Any]]:
        if not raw_token or not raw_token.startswith("room_"):
            return None
        digest = hash_room_token(raw_token)
        now = time.time()
        day = _today_utc()
        with self._lock, self._conn() as c:
            r = c.execute(
                "SELECT m.*, COALESCE(u.n, 0) AS used_today "
                "FROM members m LEFT JOIN usage u ON m.member_id = u.member_id AND u.day = ? "
                "WHERE m.token_sha256 = ? AND m.enabled = 1 AND m.revoked_at IS NULL",
                (day, digest),
            ).fetchone()
            if r is None:
                return None
            c.execute("UPDATE members SET last_seen = ? WHERE member_id = ?", (now, r["member_id"]))
            d = self._member_dict(r, r["used_today"])
            d["last_seen"] = now
            d["online"] = True
            return d

    def touch_member(self, member_id: str) -> None:
        with self._lock, self._conn() as c:
            c.execute("UPDATE members SET last_seen = ? WHERE member_id = ?", (time.time(), member_id))

    def consume_daily_cap(self, member_id: str) -> bool:
        """Atomically checks and increments a member's daily reply counter. False if at/over cap."""
        day = _today_utc()
        with self._lock, self._conn() as c:
            r = c.execute("SELECT daily_cap, enabled FROM members WHERE member_id = ?", (member_id,)).fetchone()
            if r is None or not r["enabled"]:
                return False
            cap = int(r["daily_cap"])
            if cap <= 0:
                return False
            u = c.execute("SELECT n FROM usage WHERE member_id = ? AND day = ?", (member_id, day)).fetchone()
            used = int(u["n"]) if u else 0
            if used >= cap:
                return False
            if u is None:
                c.execute("INSERT INTO usage (member_id, day, n) VALUES (?,?,1)", (member_id, day))
            else:
                c.execute("UPDATE usage SET n = n + 1 WHERE member_id = ? AND day = ?", (member_id, day))
            return True

    # ---- messages ------------------------------------------------------------------
    def add_message(
        self,
        *,
        sender: str,
        sender_kind: str,
        text: str,
        kind: str = "chat",
        topic: str = "",
        reply_to_id: Optional[int] = None,
        read_by_aether: Optional[bool] = None,
    ) -> Dict[str, Any]:
        clean = (text or "").strip()
        if not clean:
            raise ValueError("message text must not be empty")
        msg_kind = kind if kind in VALID_MSG_KINDS else "chat"
        read_flag = (sender == "aether") if read_by_aether is None else bool(read_by_aether)
        now = time.time()
        with self._lock, self._conn() as c:
            cur = c.execute(
                "INSERT INTO messages (ts, sender, sender_kind, kind, topic, text, reply_to_id, read_by_aether) "
                "VALUES (?,?,?,?,?,?,?,?)",
                (now, sender[:60], sender_kind[:30], msg_kind, (topic or "").strip()[:120], clean[:4000],
                 reply_to_id, 1 if read_flag else 0),
            )
            mid = cur.lastrowid
            row = c.execute("SELECT * FROM messages WHERE id = ?", (mid,)).fetchone()
        assert row is not None
        return self._msg_dict(row)

    def list_messages(
        self,
        *,
        limit: int = 50,
        since_id: Optional[int] = None,
        kind: Optional[str] = None,
        topic: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        lim = max(1, min(200, int(limit)))
        clauses = []
        params: List[Any] = []
        if since_id is not None:
            clauses.append("id > ?")
            params.append(int(since_id))
        if kind:
            clauses.append("kind = ?")
            params.append(kind)
        if topic:
            clauses.append("topic = ?")
            params.append(topic)
        where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        with self._lock, self._conn() as c:
            if since_id is not None:
                rows = c.execute(
                    f"SELECT * FROM messages {where} ORDER BY id ASC LIMIT ?",
                    (*params, lim),
                ).fetchall()
            else:
                rows = c.execute(
                    f"SELECT * FROM messages {where} ORDER BY id DESC LIMIT ?",
                    (*params, lim),
                ).fetchall()
                rows = list(reversed(rows))
        return [self._msg_dict(r) for r in rows]

    def unread_for_aether(self, limit: int = 5) -> List[Dict[str, Any]]:
        """Returns up to `limit` unread helper/owner messages oldest-first WITHOUT marking read."""
        lim = max(1, min(50, int(limit)))
        with self._lock, self._conn() as c:
            rows = c.execute(
                "SELECT * FROM messages WHERE read_by_aether = 0 AND sender != 'aether' "
                "ORDER BY id ASC LIMIT ?",
                (lim,),
            ).fetchall()
        return [self._msg_dict(r) for r in rows]

    def mark_read(self, up_to_id: int) -> int:
        with self._lock, self._conn() as c:
            cur = c.execute(
                "UPDATE messages SET read_by_aether = 1 WHERE id <= ? AND read_by_aether = 0",
                (int(up_to_id),),
            )
            return int(cur.rowcount)
