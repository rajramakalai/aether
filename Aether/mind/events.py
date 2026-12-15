"""
Typed experience stream: everything that happens is an Event with a type and an origin,
so the forebrain, the memory writer and the cockpit can tell a memory from a thought
and a user action from something the hindbrain did.
"""
import json
import re
import sqlite3
import threading
import time
from collections import deque
from enum import Enum
from typing import Any, Callable, Deque, Dict, Iterable, List, Optional
from xml.sax.saxutils import escape

from pydantic import BaseModel, Field

from core.state_of_mind import FELT_WORDS, felt_phrase
from mind.chains import untangle


class EventType(str, Enum):
    USER_SPEECH = "user_speech"
    USER_TEXT = "user_text"
    USER_ACTION = "user_action"
    PERCEPT = "percept"
    THOUGHT = "thought"
    SPEECH = "speech"
    MEMORY = "memory"
    FEELING = "feeling"
    HELPER_CALL = "helper_call"        # reserved: subconscious helpers are a later improvement
    HELPER_RESULT = "helper_result"    # reserved
    TOOL_CALL = "tool_call"
    TOOL_RESULT = "tool_result"


class Origin(str, Enum):
    MASTER = "master"
    SENSOR = "sensor"
    FOREBRAIN = "forebrain"
    HINDBRAIN = "hindbrain"
    SYSTEM = "system"


class Event(BaseModel):
    id: Optional[int] = None                        # row id once persisted in the EventLog
    type: EventType
    origin: Origin
    text: str
    ts: float = Field(default_factory=time.time)
    ref: Optional[str] = None                       # node id, trace id, ... the event points at
    meta: Dict[str, Any] = Field(default_factory=dict)


TAG = {
    EventType.USER_SPEECH: "master_said", EventType.USER_TEXT: "master_typed",
    EventType.USER_ACTION: "master_action", EventType.PERCEPT: "percept",
    EventType.THOUGHT: "my_thought", EventType.SPEECH: "i_said",
    EventType.MEMORY: "surfaced_memory", EventType.FEELING: "feeling",
    EventType.HELPER_CALL: "helper_call", EventType.HELPER_RESULT: "helper_result",
    EventType.TOOL_CALL: "tool_call", EventType.TOOL_RESULT: "tool_result",
}


# Her prompt does not see the names of her internal parts: what came on its own says so, and what she
# thought or said is hers. The stored events and the cockpit keep the real origin.
PROMPT_ORIGIN = {"hindbrain": "on_its_own", "forebrain": "you"}
_FEELING_TEXT = re.compile(r"^(?P<name>.+) \((?P<pct>\d+)%\)$")


class EventLog:
    """Bounded, persistent record of events (SQLite ring buffer), the provenance trail for memories and the cockpit."""

    def __init__(self, db_path: str, max_rows: int = 5000):
        self.db_path, self.max_rows = str(db_path), max_rows
        self._lock = threading.Lock()
        with self._conn() as c:
            c.execute("CREATE TABLE IF NOT EXISTS events (id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, type TEXT, "
                      "origin TEXT, text TEXT, ref TEXT, meta TEXT)")
            c.execute("CREATE TABLE IF NOT EXISTS marks (name TEXT PRIMARY KEY, value INTEGER NOT NULL)")

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        return conn

    def append(self, ev: "Event") -> None:
        with self._lock, self._conn() as c:
            cur = c.execute("INSERT INTO events (ts,type,origin,text,ref,meta) VALUES (?,?,?,?,?,?)",
                            (ev.ts, ev.type.value, ev.origin.value, ev.text, ev.ref, json.dumps(ev.meta, default=str)))
            ev.id = cur.lastrowid
            c.execute("DELETE FROM events WHERE id <= (SELECT MAX(id) FROM events) - ?", (self.max_rows,))

    @staticmethod
    def _row_event(r) -> "Event":
        return Event(id=r["id"], type=EventType(r["type"]), origin=Origin(r["origin"]), text=r["text"], ts=r["ts"],
                     ref=r["ref"], meta=json.loads(r["meta"] or "{}"))

    def after(self, last_id: int, limit: int = 500) -> List["Event"]:
        """Events with id greater than last_id, oldest first."""
        with self._conn() as c:
            rows = c.execute("SELECT * FROM events WHERE id > ? ORDER BY id LIMIT ?", (last_id, limit)).fetchall()
        return [self._row_event(r) for r in rows]

    def by_ref(self, ref: str) -> List["Event"]:
        with self._conn() as c:
            rows = c.execute("SELECT * FROM events WHERE ref = ? ORDER BY id", (ref,)).fetchall()
        return [self._row_event(r) for r in rows]

    def get_mark(self, name: str, default: int = 0) -> int:
        with self._conn() as c:
            r = c.execute("SELECT value FROM marks WHERE name = ?", (name,)).fetchone()
        return r["value"] if r else default

    def set_mark(self, name: str, value: int) -> None:
        with self._lock, self._conn() as c:
            c.execute("INSERT INTO marks (name, value) VALUES (?, ?) ON CONFLICT(name) DO UPDATE SET value = excluded.value",
                      (name, value))

    def recent(self, n: int = 50, types: Optional[Iterable[EventType]] = None) -> List["Event"]:
        with self._conn() as c:
            rows = c.execute("SELECT * FROM events ORDER BY id DESC LIMIT ?", (n * 4 if types else n,)).fetchall()
        wanted = {t.value for t in types} if types else None
        evs = [self._row_event(r) for r in rows if wanted is None or r["type"] in wanted]
        return list(reversed(evs[:n]))


class EventStream:
    """A bounded, ordered window of recent events (the forebrain's working context)."""

    def __init__(self, max_events: int = 60, log: Optional[EventLog] = None, restore: bool = True):
        self._events: Deque[Event] = deque(maxlen=max_events)
        self.log = log
        if log is not None and restore:
            try:
                self._events.extend(log.recent(max_events))
            except Exception as e:      # noqa: BLE001  (a corrupt legacy row must never block startup)
                print(f"[events] could not restore recent stream: {e}", flush=True)

    def add(self, type: EventType, origin: Origin, text: str, ref: Optional[str] = None, **meta: Any) -> Event:
        ev = Event(type=type, origin=origin, text=text, ref=ref, meta=meta)
        self._events.append(ev)
        if self.log is not None:
            self.log.append(ev)
        return ev

    def recent(self, n: Optional[int] = None, types: Optional[Iterable[EventType]] = None) -> List[Event]:
        evs = [e for e in self._events if types is None or e.type in set(types)]
        return evs[-n:] if n else evs

    @staticmethod
    def render(events: Iterable[Event]) -> str:
        """Tagged text for a prompt; each line says what kind of thing it is and where it came from."""
        lines = []
        for e in events:
            ref = f' ref="{escape(e.ref)}"' if e.ref else ""
            when = f' when="{escape(e.meta["when"])}"' if e.meta.get("when") else ""    # how long ago a memory happened
            origin = PROMPT_ORIGIN.get(e.origin.value, e.origin.value)
            text = e.text
            m = _FEELING_TEXT.match(text) if e.type == EventType.FEELING and e.ref in FELT_WORDS else None
            if m:                                   # "Grounded Equanimity / Zen (84%)" reads as "You felt deeply settled."
                text = f"You felt {felt_phrase(e.ref, int(m['pct']) / 100)}."
            if e.type == EventType.MEMORY:
                text = untangle(text)
            speaker = e.meta.get("speaker") if isinstance(e.meta, dict) else None
            if speaker and e.type in (EventType.USER_SPEECH, EventType.USER_TEXT, EventType.PERCEPT):
                lines.append(f'<speaker_said origin="{origin}" who="{escape(str(speaker))}"{ref}{when}>{escape(text)}</speaker_said>')
            else:
                lines.append(f'<{TAG[e.type]} origin="{origin}"{ref}{when}>{escape(text)}</{TAG[e.type]}>')
        return "\n".join(lines)

    def render_recent(self, n: int = 20) -> str:
        return self.render(self.recent(n))


def stream_window(events: List[Event], recalled_now: Iterable[str], n: int,
                  keep: Optional[Callable[[Event], bool]] = None) -> List[Event]:
    """The last n moments, each surfaced memory once (its latest), only her latest feeling, without the memories in
    recalled_now, and only those `keep` lets through. Her idle thinking recalls the same few memories again and again;
    shown every time, they filled the window and pushed out what was said (seen 2026-12-07: one memory three times in a
    12-moment window). Her feeling flips between nearby states the same way (2026-12-10: 7 of the 12 moments were
    feelings)."""
    recalled_now, seen, kept = set(recalled_now), set(), []
    felt = False
    for e in reversed(events):
        if keep is not None and not keep(e):
            continue
        if e.type == EventType.FEELING:
            if felt:
                continue
            felt = True                 # a feeling is a state, not news: the latest one only
        if e.type == EventType.MEMORY and e.ref:
            if e.ref in recalled_now or e.ref in seen:
                continue
            seen.add(e.ref)
        kept.append(e)
        if len(kept) == n:
            break
    return list(reversed(kept))


_PERSON_SCOPED_TYPES = (
    EventType.FEELING,
    EventType.USER_SPEECH,
    EventType.USER_TEXT,
    EventType.USER_ACTION,
    EventType.PERCEPT,
    EventType.SPEECH,
    EventType.TOOL_CALL,
    EventType.TOOL_RESULT,
    EventType.HELPER_CALL,
    EventType.HELPER_RESULT,
)


def bears_on_the_talk(closeness: Callable[[Event], Optional[float]], at_least: float,
                      listener: Optional[str] = None) -> Callable[[Event], bool]:
    """For a reply to a listener: their words and hers always, and her feelings from the talk (meta in_talk); her own
    memories and thoughts only when they bear on the talk (closeness at least at_least) or when the thought was about
    the talk itself (meta about_the_talk). When `listener` is set, events attributed to another person are dropped;
    remote guests (`g:...`) fail closed and see only events explicitly attributed to them."""
    is_guest = bool(listener and listener.startswith("g:"))

    def keep(e: Event) -> bool:
        ev_person = e.meta.get("person")
        if listener is not None:
            if is_guest:
                if ev_person != listener:
                    return False
            else:
                if e.type in _PERSON_SCOPED_TYPES and ev_person is not None and ev_person != listener:
                    return False
                if e.type == EventType.MEMORY and ev_person is not None and ev_person != listener:
                    return False
        if e.type == EventType.FEELING:
            return bool(e.meta.get("in_talk"))    # felt in idle thinking: nothing without the thought behind it
        if e.type not in (EventType.MEMORY, EventType.THOUGHT) or e.meta.get("about_the_talk"):
            return True
        c = closeness(e)
        return c is not None and c >= at_least
    return keep
