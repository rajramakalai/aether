"""
Aether's own list of open questions, and the feed items she has already looked at.

A goal is a question with a reason, filed under the aspiration it serves (explorer/aspirations.py). It is open (not yet looked into), done (answered), parked (tried and
got nowhere), dormant (she did not get to it in time, or it was one too many; it rests until something new bears
on it) or dropped (merged or dropped when she looked over her questions). Every goal keeps its embedding, so a new
question close to an open or dormant one strengthens or wakes it instead of piling up, and a topic just explored can
rest.
"""
import json
import sqlite3
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

_SCHEMA = """
CREATE TABLE IF NOT EXISTS goals (
    goal_id TEXT PRIMARY KEY,
    question TEXT NOT NULL,
    why TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL,
    priority REAL NOT NULL,
    parent_id TEXT,
    source TEXT,
    created_at REAL NOT NULL,
    touched_at REAL NOT NULL,
    expires_at REAL,
    attempts INTEGER NOT NULL DEFAULT 0,
    finding TEXT,
    lesson TEXT,
    memory_node_id TEXT,
    embedding BLOB NOT NULL
);
CREATE TABLE IF NOT EXISTS seen_items (
    item_id TEXT PRIMARY KEY,
    source TEXT,
    title TEXT,
    seen_at REAL NOT NULL,
    interest REAL,
    picked INTEGER NOT NULL DEFAULT 0,
    embedding BLOB
);
CREATE TABLE IF NOT EXISTS tries (
    try_id INTEGER PRIMARY KEY AUTOINCREMENT,
    goal_id TEXT NOT NULL,
    ts REAL NOT NULL,
    method TEXT NOT NULL,
    arg TEXT,
    answered INTEGER,
    note TEXT
);
CREATE TABLE IF NOT EXISTS plans (
    plan_id INTEGER PRIMARY KEY AUTOINCREMENT,
    aspiration TEXT NOT NULL,
    ts REAL NOT NULL,
    knows TEXT,
    unknown TEXT
);
CREATE TABLE IF NOT EXISTS moves (
    move_id INTEGER PRIMARY KEY AUTOINCREMENT,
    plan_id INTEGER NOT NULL,
    aspiration TEXT NOT NULL,
    kind TEXT NOT NULL,
    text TEXT NOT NULL,
    why TEXT,
    based_on TEXT,
    status TEXT NOT NULL,
    goal_id TEXT,
    created_at REAL NOT NULL,
    touched_at REAL NOT NULL,
    note TEXT
);
CREATE TABLE IF NOT EXISTS proposals (
    proposal_id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    need TEXT NOT NULL,
    spec TEXT NOT NULL,
    status TEXT NOT NULL,
    issue INTEGER,
    created_at REAL NOT NULL,
    decided_at REAL,
    note TEXT
);
CREATE TABLE IF NOT EXISTS cycles (
    ts REAL NOT NULL,
    outcome TEXT NOT NULL,
    goal_id TEXT,
    detail TEXT
);
CREATE TABLE IF NOT EXISTS sparks (
    item_id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    url TEXT,
    status TEXT NOT NULL,
    becomes TEXT,
    note TEXT,
    read TEXT,
    goal_id TEXT,
    move_id INTEGER,
    tool TEXT,
    tries INTEGER NOT NULL DEFAULT 0,
    created_at REAL NOT NULL,
    touched_at REAL NOT NULL
);
"""

OPEN, DONE, PARKED, DROPPED = "open", "done", "parked", "dropped"
REASK_AFTER_DAYS = 7.0  # a question answered this recently is not asked again (her code may change; after that it may)
ANYONE = object()          # nearest(): goals asked by anyone, hers, Master's or a guest's
DORMANT = "dormant"      # not got to in time, or one too many: rests until something new bears on it
WAITING = "waiting"      # handed to a Society worker; the answer is not back yet


class GoalLedger:
    """`embedder_id` tags every vector written; vectors from another embedder are never compared with this one's."""

    def __init__(self, db_path: str, embedder_id: str = ""):
        self.db_path, self.embedder_id = str(db_path), embedder_id
        self._lock = threading.Lock()
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        with self._conn() as c:
            c.executescript(_SCHEMA)
            for table, col, kind in (("seen_items", "embedding", "BLOB"), ("seen_items", "embedder_id", "TEXT"),
                                     ("goals", "embedder_id", "TEXT"), ("goals", "task_id", "TEXT"),
                                     ("goals", "task_brief", "TEXT"), ("goals", "handed_at", "REAL"),
                                     ("goals", "aspiration", "TEXT"), ("moves", "raised_at", "REAL"),
                                     ("moves", "brief", "TEXT"), ("goals", "finding_embedding", "BLOB"),
                                     ("goals", "known", "INTEGER"), ("goals", "asked_by", "TEXT")):
                if col not in {r["name"] for r in c.execute(f"PRAGMA table_info({table})")}:
                    c.execute(f"ALTER TABLE {table} ADD COLUMN {col} {kind}")
            # Questions dropped only because they expired or were one too many (no finding) were never decided on.
            c.execute("UPDATE goals SET status = ? WHERE status = ? AND COALESCE(finding, '') = ''", (DORMANT, DROPPED))

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        return conn

    @staticmethod
    def _row(r: sqlite3.Row) -> Dict[str, Any]:
        d = dict(r)
        d["embedding"] = np.frombuffer(r["embedding"], dtype=np.float32)
        if d.get("finding_embedding") is not None:
            d["finding_embedding"] = np.frombuffer(d["finding_embedding"], dtype=np.float32)
        return d

    # ---- goals -------------------------------------------------------------------
    def add(self, question: str, vec: np.ndarray, priority: float, why: str = "", status: str = OPEN,
            parent_id: Optional[str] = None, source: Optional[str] = None, expires_in_days: Optional[float] = None,
            dedup_cosine: float = 0.85, now: Optional[float] = None, answered_within_days: float = REASK_AFTER_DAYS,
            asked_by: Optional[str] = None) -> tuple:
        """Returns (goal_id, created). A question close to an open one raises that one's priority instead, one close
        to a dormant one wakes it, and one close to a question answered within answered_within_days is not asked
        again (that question's id comes back). asked_by: the guest it was asked for ("g:<id>"); None is hers and
        Master's. A question is only ever matched with others asked by the same person, so what one asks never
        lands on another's question."""
        now = now or time.time()
        q_norm = " ".join((question or "").strip().lower().split())
        if status == OPEN and answered_within_days:
            # Fast exact-text match across all DONE goals in window before vector scan (audit E5).
            if q_norm:
                with self._conn() as c:
                    exact_done = c.execute(
                        "SELECT goal_id FROM goals WHERE status = ? AND embedder_id = ? AND touched_at >= ? AND lower(trim(question)) = ? "
                        "AND (? IS NULL OR goal_id != ?) AND asked_by IS ? ORDER BY touched_at DESC LIMIT 1",
                        (DONE, self.embedder_id, now - answered_within_days * 86400, q_norm, parent_id, parent_id,
                         asked_by),
                    ).fetchone()
                if exact_done:
                    return exact_done["goal_id"], False
            # the question it follows up is not one it repeats
            done = self.nearest(vec, statuses=(DONE,), since=now - answered_within_days * 86400, besides=parent_id,
                                asked_by=asked_by)
            if done and done[1] >= dedup_cosine:
                return done[0]["goal_id"], False
        if status == OPEN:
            if q_norm:
                with self._conn() as c:
                    exact_open = c.execute(
                        "SELECT goal_id, status, priority FROM goals WHERE status IN (?, ?) AND embedder_id = ? AND lower(trim(question)) = ? "
                        "AND asked_by IS ? ORDER BY touched_at DESC LIMIT 1",
                        (OPEN, DORMANT, self.embedder_id, q_norm, asked_by),
                    ).fetchone()
                if exact_open:
                    gid0 = exact_open["goal_id"]
                    if exact_open["status"] == DORMANT:
                        self.revive(gid0, expires_in_days, now)
                    with self._lock, self._conn() as c:
                        c.execute("UPDATE goals SET priority = ?, touched_at = ? WHERE goal_id = ?",
                                  (max(exact_open["priority"], priority) + 0.05, now, gid0))
                    return gid0, False
            twin = self.nearest(vec, statuses=(OPEN, DORMANT), asked_by=asked_by)
            if twin and twin[1] >= dedup_cosine:
                g = twin[0]
                if g["status"] == DORMANT:
                    self.revive(g["goal_id"], expires_in_days, now)
                with self._lock, self._conn() as c:
                    c.execute("UPDATE goals SET priority = ?, touched_at = ? WHERE goal_id = ?",
                              (max(g["priority"], priority) + 0.05, now, g["goal_id"]))
                return g["goal_id"], False
        gid = uuid.uuid4().hex[:12]
        expires = now + expires_in_days * 86400 if expires_in_days else None
        with self._lock, self._conn() as c:
            c.execute("INSERT INTO goals (goal_id, question, why, status, priority, parent_id, source, created_at, "
                      "touched_at, expires_at, embedding, embedder_id, asked_by) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                      (gid, question, why, status, priority, parent_id, source, now, now, expires,
                       np.asarray(vec, dtype=np.float32).tobytes(), self.embedder_id, asked_by))
        return gid, True

    def keep_finding_vec(self, goal_id: str, vec: np.ndarray, known: Optional[bool] = None) -> None:
        """The vector of what she found for this question (and whether she knew it already), to tell later findings
        that repeat it."""
        with self._lock, self._conn() as c:
            c.execute("UPDATE goals SET finding_embedding = ?, known = COALESCE(?, known) WHERE goal_id = ?",
                      (np.asarray(vec, dtype=np.float32).tobytes(), None if known is None else int(known), goal_id))

    def file_under(self, goal_id: str, aspiration: str) -> None:
        """Files a question under the aspiration (key) it serves; "" means none of them."""
        with self._lock, self._conn() as c:
            c.execute("UPDATE goals SET aspiration = ? WHERE goal_id = ?", (aspiration, goal_id))

    def unfiled(self) -> List[Dict[str, Any]]:
        with self._conn() as c:
            return [self._row(r) for r in c.execute("SELECT * FROM goals WHERE aspiration IS NULL").fetchall()]

    def get(self, goal_id: str) -> Optional[Dict[str, Any]]:
        with self._conn() as c:
            r = c.execute("SELECT * FROM goals WHERE goal_id = ?", (goal_id,)).fetchone()
        return self._row(r) if r else None

    def goals(self, statuses=(OPEN,), limit: int = 50, newest_first: bool = False,
              asked_by: Any = ANYONE) -> List[Dict[str, Any]]:
        marks = ",".join("?" * len(statuses))
        order = "touched_at DESC" if newest_first else "priority DESC, touched_at DESC"
        who, args = ("", ()) if asked_by is ANYONE else (" AND asked_by IS ?", (asked_by,))
        with self._conn() as c:
            rows = c.execute(f"SELECT * FROM goals WHERE status IN ({marks}){who} ORDER BY {order} "
                             f"LIMIT ?", (*statuses, *args, limit)).fetchall()
        return [self._row(r) for r in rows]

    def nearest(self, vec: np.ndarray, statuses=(OPEN, DONE, PARKED), since: Optional[float] = None,
                besides: Optional[str] = None, asked_by: Any = ANYONE):
        """(goal, cosine) of the closest goal in these states (touched after `since`, other than `besides`), or None.
        Scans all comparable embeddings across the full pool (lightweight two-column read) so lower-priority dormant
        and done goals past the top 1000 are never missed (audit 2026-12-11 E5)."""
        marks = ",".join("?" * len(statuses))
        params = [*statuses, self.embedder_id]
        sql = f"SELECT goal_id, embedding FROM goals WHERE status IN ({marks}) AND embedder_id = ? AND embedding IS NOT NULL"
        if since is not None:
            sql += " AND touched_at >= ?"
            params.append(since)
        if besides is not None:
            sql += " AND goal_id != ?"
            params.append(besides)
        if asked_by is not ANYONE:
            sql += " AND asked_by IS ?"
            params.append(asked_by)
        with self._conn() as c:
            rows = c.execute(sql, params).fetchall()
        if not rows:
            return None
        qvec = np.asarray(vec, dtype=np.float32)
        qlen = qvec.size
        ids, vecs = [], []
        for r in rows:
            v = np.frombuffer(r["embedding"], dtype=np.float32)
            if v.size == qlen:
                ids.append(r["goal_id"])
                vecs.append(v)
        if not vecs:
            return None
        sims = np.vstack(vecs) @ qvec
        i = int(np.argmax(sims))
        best = self.get(ids[i])
        return (best, float(sims[i])) if best is not None else None

    def comparable(self, goal: Dict[str, Any]) -> bool:
        """Whether a goal's vector came from this ledger's embedder."""
        return (goal.get("embedder_id") or "") == self.embedder_id

    def attempt(self, goal_id: str, now: Optional[float] = None) -> int:
        with self._lock, self._conn() as c:
            c.execute("UPDATE goals SET attempts = attempts + 1, touched_at = ? WHERE goal_id = ?",
                      (now or time.time(), goal_id))
            return c.execute("SELECT attempts FROM goals WHERE goal_id = ?", (goal_id,)).fetchone()[0]

    def close(self, goal_id: str, status: str, finding: str = "", lesson: str = "",
              memory_node_id: Optional[str] = None, now: Optional[float] = None) -> None:
        with self._lock, self._conn() as c:
            c.execute("UPDATE goals SET status = ?, finding = ?, lesson = ?, memory_node_id = ?, touched_at = ? "
                      "WHERE goal_id = ?", (status, finding, lesson, memory_node_id, now or time.time(), goal_id))

    def set_priority(self, goal_id: str, priority: float) -> None:
        with self._lock, self._conn() as c:
            c.execute("UPDATE goals SET priority = ? WHERE goal_id = ?", (priority, goal_id))

    def reword(self, goal_id: str, question: str, vec: np.ndarray) -> None:
        with self._lock, self._conn() as c:
            c.execute("UPDATE goals SET question = ?, embedding = ?, embedder_id = ? WHERE goal_id = ?",
                      (question, np.asarray(vec, dtype=np.float32).tobytes(), self.embedder_id, goal_id))

    def recent_outcomes(self, n: int) -> List[str]:
        """Outcomes of her last n explorations (reviews and errors left out), newest first."""
        with self._conn() as c:
            return [r[0] for r in c.execute("SELECT outcome FROM cycles WHERE outcome IN ('finding','dead_end','nothing_new',"
                                            "'llm_failed') ORDER BY ts DESC LIMIT ?", (n,))]

    def last_of(self, outcome: str) -> Optional[float]:
        """When a cycle with this outcome last happened."""
        with self._conn() as c:
            r = c.execute("SELECT MAX(ts) FROM cycles WHERE outcome = ?", (outcome,)).fetchone()
        return r[0] if r else None

    def expire(self, now: Optional[float] = None) -> int:
        """Open questions she never got to go dormant once they expire."""
        now = now or time.time()
        with self._lock, self._conn() as c:
            return c.execute("UPDATE goals SET status = ?, touched_at = ? WHERE status = ? AND expires_at IS NOT NULL "
                             "AND expires_at < ?", (DORMANT, now, OPEN, now)).rowcount

    def revive(self, goal_id: str, expires_in_days: Optional[float] = None, now: Optional[float] = None) -> None:
        """Something new bears on a dormant or parked question: it is open again, with fresh tries."""
        now = now or time.time()
        expires = now + expires_in_days * 86400 if expires_in_days else None
        with self._lock, self._conn() as c:
            c.execute("UPDATE goals SET status = ?, attempts = 0, expires_at = ?, touched_at = ? WHERE goal_id = ?",
                      (OPEN, expires, now, goal_id))

    # ---- feed items -----------------------------------------------------------------
    def seen_ids(self, picked_only: bool = False) -> set:
        with self._conn() as c:
            return {r[0] for r in c.execute("SELECT item_id FROM seen_items" + (" WHERE picked = 1" if picked_only else ""))}

    def mark_seen(self, items: List[Dict[str, Any]], now: Optional[float] = None) -> None:
        """Items she glanced at or read; a read one keeps its vector so the same story can rest for a while."""
        now = now or time.time()
        with self._lock, self._conn() as c:
            c.executemany("INSERT OR REPLACE INTO seen_items (item_id, source, title, seen_at, interest, picked, embedding, "
                          "embedder_id) VALUES (?,?,?,?,?,?,?,?)",
                          [(i["item_id"], i["source"], i["title"], now, i.get("interest"), int(i.get("picked", 0)),
                            np.asarray(i["vec"], dtype=np.float32).tobytes() if i.get("vec") is not None else None,
                            self.embedder_id) for i in items])

    def read_since(self, ts: float) -> np.ndarray:
        """Vectors of the items she read (picked) since ts."""
        with self._conn() as c:
            rows = c.execute("SELECT embedding FROM seen_items WHERE picked = 1 AND embedding IS NOT NULL AND seen_at >= ? "
                             "AND COALESCE(embedder_id, '') = ?", (ts, self.embedder_id)).fetchall()
        return np.vstack([np.frombuffer(r[0], dtype=np.float32) for r in rows]) if rows else np.zeros((0, 0), np.float32)

    # ---- cycles (the budget and the rest between explorations) ---------------------------
    def log_cycle(self, outcome: str, goal_id: Optional[str] = None, detail: Any = None,
                  now: Optional[float] = None) -> None:
        with self._lock, self._conn() as c:
            c.execute("INSERT INTO cycles (ts, outcome, goal_id, detail) VALUES (?,?,?,?)",
                      (now or time.time(), outcome, goal_id, json.dumps(detail, default=str) if detail else None))

    def last_cycle(self) -> Optional[Dict[str, Any]]:
        with self._conn() as c:
            r = c.execute("SELECT * FROM cycles ORDER BY ts DESC LIMIT 1").fetchone()
        return dict(r) if r else None

    def cycles_since(self, ts: float) -> int:
        """Cycles that came to something (a finding, a dead end, a thought-over finding). One where no model
        answered used nothing up, so it does not count against her day."""
        with self._conn() as c:
            return c.execute("SELECT COUNT(*) FROM cycles WHERE ts >= ? AND outcome IN "
                             "('finding','known','dead_end','reflected','nothing_to_add')", (ts,)).fetchone()[0]

    def last_cycle_with(self, outcomes, key: str, look: int = 500) -> float:
        """When the newest cycle with one of these outcomes and this key in its detail was logged; 0 if none."""
        with self._conn() as c:
            rows = c.execute(f"SELECT ts, detail FROM cycles WHERE outcome IN ({','.join('?' * len(outcomes))}) "
                             "ORDER BY ts DESC LIMIT ?", (*outcomes, look)).fetchall()
        for r in rows:
            try:
                detail = json.loads(r["detail"]) if r["detail"] else None
            except ValueError:
                continue
            if isinstance(detail, dict) and key in detail:
                return r["ts"]
        return 0.0

    def cycles_after(self, ts: float, outcomes=None) -> List[Dict[str, Any]]:
        """Cycles since ts (only these outcomes, if given), newest first, without their detail."""
        marks = f" AND outcome IN ({','.join('?' * len(outcomes))})" if outcomes else ""
        with self._conn() as c:
            return [dict(r) for r in c.execute(f"SELECT ts, outcome, goal_id FROM cycles WHERE ts >= ?{marks} "
                                               "ORDER BY ts DESC", (ts, *(outcomes or ())))]

    def failures_in_a_row(self) -> int:
        """How many of her latest cycles in a row no model answered."""
        n = 0
        with self._conn() as c:
            for (outcome,) in c.execute("SELECT outcome FROM cycles ORDER BY ts DESC LIMIT 50"):
                if outcome != "llm_failed":
                    break
                n += 1
        return n

    def last_on(self, goal_id: str, outcomes) -> Optional[float]:
        """When a cycle about this question last ended in one of these outcomes."""
        marks = ",".join("?" * len(outcomes))
        with self._conn() as c:
            r = c.execute(f"SELECT MAX(ts) FROM cycles WHERE goal_id = ? AND outcome IN ({marks})",
                          (goal_id, *outcomes)).fetchone()
        return r[0] if r else None

    def last_about(self, outcome: str, key: str, value: str) -> Optional[float]:
        """When a cycle with this outcome last had detail[key] == value."""
        with self._conn() as c:
            r = c.execute("SELECT MAX(ts) FROM cycles WHERE outcome = ? AND json_extract(detail, '$.' || ?) = ?",
                          (outcome, key, value)).fetchone()
        return r[0] if r else None

    def summary(self, limit: int = 3, asked_by: Any = ANYONE) -> Dict[str, List[Dict[str, Any]]]:
        """Open questions and recent findings, without embeddings, for prompts and the cockpit (asked_by=None:
        only hers and Master's, no guest's)."""
        strip = lambda g: {k: v for k, v in g.items() if k != "embedding"}
        # newest first: picked by priority, none of today's findings got in and she talked of 17-19-day-old ones (2026-12-10)
        with self._conn() as c:
            # A parked one found part of it (a helper's answer often does): without it she told Claude her helper
            # had sent nothing back when its finding was in her memory (2026-12-11).
            who, args = ("", ()) if asked_by is ANYONE else (" AND asked_by IS ?", (asked_by,))
            rows = c.execute("SELECT * FROM goals WHERE status IN (?, ?) AND finding IS NOT NULL AND finding != ''"
                             f"{who} ORDER BY touched_at DESC LIMIT ?", (DONE, PARKED, *args, limit)).fetchall()
        recent = [self._row(r) for r in rows]
        return {"open": [strip(g) for g in self.goals((OPEN,), limit=limit, asked_by=asked_by)],
                "recent_findings": [strip(g) for g in recent],
                "waiting": [strip(g) for g in self.goals((WAITING,), limit=limit, asked_by=asked_by)]}

    # ---- tries: the way she tried to find something out, and whether it answered ---------
    def record_try(self, goal_id: str, method: str, arg: str = "", now: Optional[float] = None) -> int:
        with self._lock, self._conn() as c:
            return c.execute("INSERT INTO tries (goal_id, ts, method, arg) VALUES (?,?,?,?)",
                             (goal_id, now or time.time(), method, arg)).lastrowid

    def settle_try(self, try_id: int, answered: bool, note: str = "") -> None:
        with self._lock, self._conn() as c:
            c.execute("UPDATE tries SET answered = ?, note = ? WHERE try_id = ?", (int(answered), note, try_id))

    def settle_pending(self, goal_id: str, method: str, answered: bool, note: str = "") -> None:
        """Settles the newest unsettled try of this way for this question (a helper's answer comes back later)."""
        with self._lock, self._conn() as c:
            c.execute("UPDATE tries SET answered = ?, note = ? WHERE try_id = (SELECT MAX(try_id) FROM tries "
                      "WHERE goal_id = ? AND method = ? AND answered IS NULL)", (int(answered), note, goal_id, method))

    def tries_of(self, goal_id: str) -> List[Dict[str, Any]]:
        with self._conn() as c:
            return [dict(r) for r in c.execute("SELECT * FROM tries WHERE goal_id = ? ORDER BY ts", (goal_id,))]

    def tries_since(self, method: str, ts: float) -> int:
        with self._conn() as c:
            return c.execute("SELECT COUNT(*) FROM tries WHERE method = ? AND ts >= ?", (method, ts)).fetchone()[0]

    def recent_tries(self, method: str, limit: int = 8) -> List[Dict[str, Any]]:
        """Newest tries for a given method, joined with their goal's question and finding."""
        with self._conn() as c:
            rows = c.execute(
                "SELECT t.*, g.question, g.finding FROM tries t LEFT JOIN goals g ON g.goal_id = t.goal_id "
                "WHERE t.method = ? ORDER BY t.ts DESC LIMIT ?", (method, limit)).fetchall()
        return [dict(r) for r in rows]

    def track_record(self) -> Dict[str, Dict[str, int]]:
        """Per way: how many settled tries, and how many of them answered the question."""
        with self._conn() as c:
            return {r[0]: {"tries": r[1], "answered": r[2] or 0} for r in c.execute(
                "SELECT method, COUNT(*), SUM(answered) FROM tries WHERE answered IS NOT NULL GROUP BY method")}

    # ---- her own plan for each aspiration --------------------------------------------------
    def add_plan(self, aspiration: str, knows: str, unknown: str, now: Optional[float] = None) -> int:
        with self._lock, self._conn() as c:
            return c.execute("INSERT INTO plans (aspiration, ts, knows, unknown) VALUES (?,?,?,?)",
                             (aspiration, now or time.time(), knows, unknown)).lastrowid

    def latest_plan(self, aspiration: str) -> Optional[Dict[str, Any]]:
        with self._conn() as c:
            r = c.execute("SELECT * FROM plans WHERE aspiration = ? ORDER BY ts DESC LIMIT 1", (aspiration,)).fetchone()
        return dict(r) if r else None

    def add_move(self, plan_id: int, aspiration: str, kind: str, text: str, why: str, based_on: List[str],
                 status: str, goal_id: Optional[str] = None, now: Optional[float] = None,
                 brief: Optional[Dict[str, Any]] = None) -> int:
        now = now or time.time()
        with self._lock, self._conn() as c:
            return c.execute("INSERT INTO moves (plan_id, aspiration, kind, text, why, based_on, status, goal_id, "
                             "created_at, touched_at, brief) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                             (plan_id, aspiration, kind, text, why, json.dumps(based_on), status, goal_id,
                              now, now, json.dumps(brief) if brief else None)).lastrowid

    @staticmethod
    def _move_row(r: sqlite3.Row) -> Dict[str, Any]:
        d = dict(r)
        d["based_on"] = json.loads(d.get("based_on") or "[]")
        d["brief"] = json.loads(d["brief"]) if d.get("brief") else None
        return d

    def moves(self, aspiration: Optional[str] = None, statuses=None, limit: int = 100) -> List[Dict[str, Any]]:
        sql, args = "SELECT * FROM moves WHERE 1=1", []
        if aspiration is not None:
            sql, args = sql + " AND aspiration = ?", args + [aspiration]
        if statuses:
            sql, args = sql + f" AND status IN ({','.join('?' * len(statuses))})", args + list(statuses)
        with self._conn() as c:
            rows = c.execute(sql + " ORDER BY created_at DESC LIMIT ?", (*args, limit)).fetchall()
        return [self._move_row(r) for r in rows]

    def answer_move(self, move_id: int, decision: str, note: str = "", now: Optional[float] = None) -> Optional[Dict[str, Any]]:
        """Master's answer to a move put to him (accepted or rejected). None when there is no such move waiting."""
        with self._lock, self._conn() as c:
            n = c.execute("UPDATE moves SET status = ?, note = ?, touched_at = ? WHERE move_id = ? AND status = 'for_master'",
                          (decision, note, now or time.time(), move_id)).rowcount
            r = c.execute("SELECT * FROM moves WHERE move_id = ?", (move_id,)).fetchone() if n else None
        return self._move_row(r) if r else None

    def retire_move(self, move_id: int, status: str, note: str, now: Optional[float] = None) -> Optional[Dict[str, Any]]:
        """Retires a for_master move that Aether can handle herself or must not pursue (e.g. status='self_handled'),
        without misattributing it as a rejection by Master."""
        with self._lock, self._conn() as c:
            n = c.execute("UPDATE moves SET status = ?, note = ?, touched_at = ? WHERE move_id = ? AND status = 'for_master'",
                          (status, note, now or time.time(), move_id)).rowcount
            r = c.execute("SELECT * FROM moves WHERE move_id = ?", (move_id,)).fetchone() if n else None
        return self._move_row(r) if r else None

    def mark_raised(self, move_id: int, now: Optional[float] = None) -> None:
        """She brought this move up with Master in conversation."""
        with self._lock, self._conn() as c:
            c.execute("UPDATE moves SET raised_at = ? WHERE move_id = ?", (now or time.time(), move_id))

    def move(self, move_id: int) -> Optional[Dict[str, Any]]:
        with self._conn() as c:
            r = c.execute("SELECT * FROM moves WHERE move_id = ?", (move_id,)).fetchone()
        return self._move_row(r) if r else None

    # ---- hand-offs ------------------------------------------------------------------
    def hand_off(self, goal_id: str, task_id: str, brief: str, now: Optional[float] = None) -> None:
        now = now or time.time()
        with self._lock, self._conn() as c:
            c.execute("UPDATE goals SET status = ?, task_id = ?, task_brief = ?, handed_at = ?, touched_at = ? "
                      "WHERE goal_id = ?", (WAITING, task_id, brief, now, now, goal_id))

    def reopen(self, goal_id: str, now: Optional[float] = None) -> None:
        """A hand-off that came to nothing: the question is hers to look into again."""
        with self._lock, self._conn() as c:
            c.execute("UPDATE goals SET status = ?, task_id = NULL, attempts = attempts + 1, touched_at = ? "
                      "WHERE goal_id = ?", (OPEN, now or time.time(), goal_id))

    def handoffs_since(self, ts: float) -> int:
        with self._conn() as c:
            return c.execute("SELECT COUNT(*) FROM goals WHERE handed_at >= ?", (ts,)).fetchone()[0]

    def asks_of(self, person: str, limit: int = 5) -> List[Dict[str, Any]]:
        """What she handed to her workhorse for this guest, newest first: question, status and what came back."""
        with self._conn() as c:
            rows = c.execute("SELECT question, status, finding, touched_at FROM goals WHERE asked_by = ? "
                             "ORDER BY touched_at DESC LIMIT ?", (person, int(limit))).fetchall()
        return [dict(r) for r in rows]

    def goal_by_task(self, task_id: str) -> Optional[Dict[str, Any]]:
        """Looks up a goal by its workhorse/helper task_id."""
        with self._conn() as c:
            r = c.execute("SELECT * FROM goals WHERE task_id = ? ORDER BY touched_at DESC LIMIT 1",
                          (task_id,)).fetchone()
        return self._row(r) if r else None

    # ---- her own tools: what she built and proposed, and what came of it -----------------
    def add_proposal(self, name: str, need: str, spec: Dict[str, Any], status: str,
                     now: Optional[float] = None) -> int:
        with self._lock, self._conn() as c:
            return c.execute("INSERT INTO proposals (name, need, spec, status, created_at) VALUES (?,?,?,?,?)",
                             (name, need, json.dumps(spec), status, now or time.time())).lastrowid

    def set_proposal(self, proposal_id: int, status: str, issue: Optional[int] = None, note: Optional[str] = None,
                     now: Optional[float] = None) -> None:
        with self._lock, self._conn() as c:
            c.execute("UPDATE proposals SET status = ?, issue = COALESCE(?, issue), note = COALESCE(?, note), "
                      "decided_at = CASE WHEN ? IN ('approved','installed','rejected','retired') THEN ? ELSE decided_at END "
                      "WHERE proposal_id = ?", (status, issue, note, status, now or time.time(), proposal_id))

    def update_proposal_spec(self, proposal_id: int, name: str, spec: Dict[str, Any]) -> None:
        with self._lock, self._conn() as c:
            c.execute("UPDATE proposals SET name = ?, spec = ? WHERE proposal_id = ?",
                      (name, json.dumps(spec), proposal_id))

    def proposals(self, statuses=None, since: float = 0.0) -> List[Dict[str, Any]]:
        marks = f" AND status IN ({','.join('?' * len(statuses))})" if statuses else ""
        with self._conn() as c:
            rows = c.execute(f"SELECT * FROM proposals WHERE created_at >= ?{marks} ORDER BY created_at",
                             (since, *(statuses or ()))).fetchall()
        return [{**dict(r), "spec": json.loads(r["spec"])} for r in rows]

    # ---- sparks Master saved for her, and what she made of each ------------------------------
    # status: unread (no model read it yet), explored (read; her question is on her list), tool_built,
    # for_master (a brief waits on the For you page), nothing_fits (with why)
    def spark_tried(self, item: Dict[str, Any], now: Optional[float] = None) -> int:
        """She sat down to read this spark; returns how many times she has."""
        now = now or time.time()
        with self._lock, self._conn() as c:
            c.execute("INSERT INTO sparks (item_id, title, url, status, created_at, touched_at) VALUES (?,?,?,?,?,?) "
                      "ON CONFLICT(item_id) DO NOTHING", (item["item_id"], item["title"], item.get("url") or "",
                                                         "unread", now, now))
            c.execute("UPDATE sparks SET tries = tries + 1, touched_at = ? WHERE item_id = ?", (now, item["item_id"]))
            return c.execute("SELECT tries FROM sparks WHERE item_id = ?", (item["item_id"],)).fetchone()[0]

    def settle_spark(self, item_id: str, status: str, now: Optional[float] = None, **fields: Any) -> None:
        """What came of a spark: status, and any of becomes, note, read (a list), goal_id, move_id, tool."""
        cols = {k: (json.dumps(v) if k == "read" else v) for k, v in fields.items()
                if k in ("becomes", "note", "read", "goal_id", "move_id", "tool")}
        sets = "".join(f", {k} = ?" for k in cols)
        with self._lock, self._conn() as c:
            c.execute(f"UPDATE sparks SET status = ?, touched_at = ?{sets} WHERE item_id = ?",
                      (status, now or time.time(), *cols.values(), item_id))

    def sparks(self, statuses=None) -> List[Dict[str, Any]]:
        """Each spark she took up, newest first, with her question about it and what she found."""
        marks = f" WHERE s.status IN ({','.join('?' * len(statuses))})" if statuses else ""
        with self._conn() as c:
            rows = c.execute("SELECT s.*, g.question, g.status AS question_status, g.finding FROM sparks s "
                             f"LEFT JOIN goals g ON g.goal_id = s.goal_id{marks} ORDER BY s.created_at DESC",
                             tuple(statuses or ())).fetchall()
        return [{**dict(r), "read": json.loads(r["read"] or "[]")} for r in rows]

    def ideas_for_me(self, limit: int = 8) -> List[Dict[str, Any]]:
        """What her readings said they would add, build, replace or put to use in her, newest first."""
        with self._conn() as c:
            rows = c.execute("SELECT ts, detail FROM cycles WHERE detail LIKE '%\"for_me\"%' ORDER BY ts DESC LIMIT ?",
                             (limit,)).fetchall()
        out = []
        for ts, detail in rows:
            d = json.loads(detail)
            out.append({"ts": ts, "for_me": d.get("for_me", ""), "question": d.get("question", "")})
        return out
