"""
The thread of today's conversation.

After each reply one small model call looks at the latest exchange and says whether it is still on the current
topic, which memories held in mind it is still about, and what has been said on the topic so far, in one line.
That gives her
- a sense of today (`today()`): one line per topic, oldest first, shown in every reply prompt, so she can recall
  what was talked about long after those messages left the conversation window;
- topic boundaries, so a finished topic is consolidated into memory as one episode instead of being cut by count;
- a judgement of which held memories the talk is still about.
If the model does not answer, nothing changes (the caller falls back to its own checks).
"""
import json
import re
import sqlite3
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Set

LLM = Callable[[str], str]


@dataclass
class Verdict:
    same_topic: bool
    topic: str
    summary: str
    still_about: Set[str] = field(default_factory=set)
    closed: Optional[Dict[str, Any]] = None      # the topic that just ended, if this exchange started a new one


class TopicLog:
    """Today's topics, persisted next to the event log so a restart keeps the day."""

    def __init__(self, db_path: str):
        self.db_path = str(db_path)
        self._lock = threading.Lock()
        with self._conn() as c:
            c.execute("CREATE TABLE IF NOT EXISTS topics (id INTEGER PRIMARY KEY AUTOINCREMENT, started REAL, ended REAL, "
                      "label TEXT, summary TEXT, turns INTEGER, first_event_id INTEGER, last_event_id INTEGER)")

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        return conn

    def current(self) -> Optional[Dict[str, Any]]:
        with self._conn() as c:
            r = c.execute("SELECT * FROM topics WHERE ended IS NULL ORDER BY id DESC LIMIT 1").fetchone()
        return dict(r) if r else None

    def open(self, label: str, summary: str, now: float, first_event_id: Optional[int],
             last_event_id: Optional[int]) -> None:
        with self._lock, self._conn() as c:
            c.execute("INSERT INTO topics (started, label, summary, turns, first_event_id, last_event_id) VALUES (?,?,?,?,?,?)",
                      (now, label, summary, 1, first_event_id, last_event_id))

    def extend(self, topic_id: int, summary: str, last_event_id: Optional[int]) -> None:
        with self._lock, self._conn() as c:
            c.execute("UPDATE topics SET summary = ?, turns = turns + 1, last_event_id = COALESCE(?, last_event_id) "
                      "WHERE id = ?", (summary, last_event_id, topic_id))

    def close(self, topic_id: int, now: float) -> None:
        with self._lock, self._conn() as c:
            c.execute("UPDATE topics SET ended = ? WHERE id = ?", (now, topic_id))

    def today(self, now: Optional[float] = None, limit: int = 12) -> List[Dict[str, Any]]:
        now = now or time.time()
        midnight = datetime.fromtimestamp(now).replace(hour=0, minute=0, second=0, microsecond=0).timestamp()
        with self._conn() as c:
            rows = c.execute("SELECT * FROM topics WHERE started >= ? ORDER BY id DESC LIMIT ?", (midnight, limit)).fetchall()
        return [dict(r) for r in reversed(rows)]

    def boundaries_after(self, event_id: int) -> Set[int]:
        """First event ids of topics that started after `event_id`: where one episode ends and the next begins."""
        with self._conn() as c:
            return {r[0] for r in c.execute("SELECT first_event_id FROM topics WHERE first_event_id > ?", (event_id,))}


def _json_object(text: str) -> Optional[dict]:
    m = re.search(r"\{.*\}", text or "", re.DOTALL)
    try:
        obj = json.loads(m.group(0)) if m else None
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        return None


def _speaker(user_text: str, speaker: Optional[str] = None) -> str:
    """Lines from another person or a testing agent are labelled clearly so they are never attributed to Master."""
    if speaker and str(speaker).strip().lower() not in ("master", "master (owner)"):
        return f"{str(speaker).strip()} (not Master)"
    lead = (user_text or "").lstrip()
    for mark, agent in (("(Claude)", "Claude"), ("(Antigravity", "Antigravity")):
        if lead.startswith(mark):
            return f"{agent} (an AI testing her, not Master)"
    return "Master"


class TopicTracker:
    def __init__(self, log: TopicLog, llm: LLM):
        self.log, self.llm = log, llm

    def update(self, user_text: str, reply: str, held: List[Dict[str, Any]], user_event_id: Optional[int] = None,
               reply_event_id: Optional[int] = None, now: Optional[float] = None,
               speaker: Optional[str] = None) -> Optional[Verdict]:
        now = now or time.time()
        cur = self.log.current()
        if cur and datetime.fromtimestamp(cur["started"]).date() != datetime.fromtimestamp(now).date():
            self.log.close(cur["id"], now)               # a new day starts a new thread
            cur = None
        listing = "\n".join(f'- id={m["memory_id"]}: {m["title"]}' for m in held) or "- none"
        prompt = (
            "You follow a conversation between Master and his companion Aether (she/her).\n"
            + (f'Current topic: "{cur["label"]}". So far: {cur["summary"]}\n' if cur else "No topic yet.\n")
            + f"Memories Aether is holding in mind:\n{listing}\n\n"
            f"Latest exchange:\n{_speaker(user_text, speaker=speaker)}: {user_text}\nAether: {reply}\n\n"
            "Is the latest exchange still on the current topic? A follow-up question, even a short one like "
            "\"when was that?\", stays on it; a new subject does not.\n"
            "Answer with JSON only:\n"
            '{"same_topic": true|false,\n'
            ' "topic": "a few words naming what the latest exchange is about",\n'
            ' "summary": "one sentence: what was said or decided on this topic so far, including the latest exchange; '
            'keep names, numbers and questions asked",\n'
            ' "still_about": ["ids of the held memories the latest exchange is still about"]}'
        )
        try:
            obj = _json_object(self.llm(prompt))
        except Exception:
            obj = None
        if obj is None or not str(obj.get("summary") or "").strip():
            return None
        summary = str(obj["summary"]).strip()[:300]
        label = str(obj.get("topic") or "").strip()[:80] or summary[:60]
        still = {str(x) for x in (obj.get("still_about") or []) if isinstance(x, (str, int))}
        same = bool(obj.get("same_topic")) and cur is not None
        if same:
            self.log.extend(cur["id"], summary, reply_event_id)
            return Verdict(True, cur["label"], summary, still)
        if cur:
            self.log.close(cur["id"], now)
        self.log.open(label, summary, now, user_event_id, reply_event_id)
        return Verdict(False, label, summary, still, closed=cur)
