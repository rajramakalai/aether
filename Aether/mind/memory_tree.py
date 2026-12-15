"""
Causal memory tree.

An episode is a tree: a *goal* node with *action* children. Each action records
what was done, the outcome and the lesson drawn from it; failures stay in the
tree as dead ends. A goal node carries the distilled lesson once it resolves.

Every node has an embedding (from one embedder only), an affect charge, and a
mass (omega) that grows with recall and decays with disuse. Recall also pulls the
node's charge toward the current mood (reconsolidation).

Reshaping (design doc 04, the OKF pattern; switch AETHER_CHAINS_MEMORY=0):
- `essence` is the one summary that surfaces. When a node has one, only the essence is embedded.
  A node without one is embedded as before (its text, outcome and lesson are its essence).
- `node_versions` is the version record and changelog: before a node's content first changes, its original is kept
  as version 1, and every change adds a version with what changed, why, by whom and on what evidence. Nothing is
  ever deleted, and the action (`text`) is never changed: reshaping only touches the lesson, the outcome and the essence.
- `node_timeline` is the dated timeline: what happened to the memory (corrections, chains that ended on it).
- `synthetic` marks her own summaries (doc 03): they surface easily but are labelled as her reflections.
- `links` are the summary's sources and related memories.
"""
import json
import math
import os
import sqlite3
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from mind.config import DEFAULT, MemoryConfig

_SCHEMA = """
CREATE TABLE IF NOT EXISTS nodes (
    node_id TEXT PRIMARY KEY,
    parent_id TEXT,
    caused_by TEXT,
    kind TEXT NOT NULL,              -- 'goal' | 'action'
    text TEXT NOT NULL,              -- goal summary, or the action taken
    outcome_status TEXT,             -- SUCCESS | FAILURE | PENDING (actions)
    outcome_text TEXT,
    lesson TEXT,
    embedding BLOB NOT NULL,
    embedder_id TEXT NOT NULL,
    charge TEXT NOT NULL,            -- JSON {channel: signed charge}
    charge_floor TEXT NOT NULL DEFAULT '{}',  -- JSON: the share of charge that never fades
    source_ref TEXT NOT NULL DEFAULT '[]',    -- JSON list of event ids this memory was distilled from
    quotes TEXT NOT NULL DEFAULT '[]',        -- JSON list of verbatim phrases worth keeping exactly
    goal_embedding BLOB,                      -- goals only: vector of the goal text alone, used for deduplication
    mass REAL NOT NULL,
    recall_count INTEGER NOT NULL DEFAULT 0,
    created_at REAL NOT NULL,
    last_recalled_at REAL
);
CREATE INDEX IF NOT EXISTS idx_nodes_parent ON nodes(parent_id);
"""

# Doc 04: added beside the nodes, never replacing anything in them.
_OKF_SCHEMA = """
CREATE TABLE IF NOT EXISTS node_versions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    node_id TEXT NOT NULL,
    version INTEGER NOT NULL,
    at REAL NOT NULL,
    text TEXT,
    outcome_status TEXT,
    outcome_text TEXT,
    lesson TEXT,
    essence TEXT,
    change TEXT NOT NULL,            -- 'original' | 'reshaped' | 'lesson revised' | 'corrected by a finding' | 'restored'
    reason TEXT NOT NULL DEFAULT '',
    by TEXT NOT NULL DEFAULT '',
    evidence TEXT NOT NULL DEFAULT '',
    guilt_felt INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_versions_node ON node_versions(node_id, version);
CREATE TABLE IF NOT EXISTS node_timeline (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    node_id TEXT NOT NULL,
    at REAL NOT NULL,
    kind TEXT NOT NULL,
    text TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_timeline_node ON node_timeline(node_id, at);
"""
_OKF_COLUMNS = (("essence", "TEXT"), ("version", "INTEGER NOT NULL DEFAULT 1"),
                ("synthetic", "INTEGER NOT NULL DEFAULT 0"), ("links", "TEXT NOT NULL DEFAULT '[]'"),
                ("heard_from", "TEXT"))
FINDING_CORRECTION = "(Updated; I used to think:"   # how the explorer marks a lesson a sourced finding contradicted
INDEX_CHECK_EVERY_S = 10.0   # the check for another process's writes scans every row (~70 ms on 13.9k nodes) and a
                             # turn asked 8-21 times (2026-12-10); this process's own writes go into the index at once


def chains_memory_on() -> bool:
    """Docs 03 and 04 together. Off: no versions are written, essences are ignored and recall does not diminish."""
    return os.getenv("AETHER_CHAINS_MEMORY", "1") != "0"


def _embedding_text(kind: str, text: str, outcome_text: str = "", lesson: str = "") -> str:
    parts = [("goal: " if kind == "goal" else "action: ") + text]
    if outcome_text:
        parts.append("outcome: " + outcome_text)
    if lesson:
        parts.append("lesson: " + lesson)
    return ". ".join(parts)


class MemoryTree:
    def __init__(self, db_path: str, embedder, cfg: MemoryConfig = DEFAULT.memory):
        self.db_path = str(db_path)
        self.embedder = embedder
        self.cfg = cfg
        self._lock = threading.RLock()
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        with self._conn() as c:
            c.executescript(_SCHEMA)
            cols = {r["name"] for r in c.execute("PRAGMA table_info(nodes)")}
            if "charge_floor" not in cols:   # databases created before charge deterioration existed
                c.execute("ALTER TABLE nodes ADD COLUMN charge_floor TEXT NOT NULL DEFAULT '{}'")
            if "source_ref" not in cols:
                c.execute("ALTER TABLE nodes ADD COLUMN source_ref TEXT NOT NULL DEFAULT '[]'")
            if "quotes" not in cols:
                c.execute("ALTER TABLE nodes ADD COLUMN quotes TEXT NOT NULL DEFAULT '[]'")
            if "goal_embedding" not in cols:
                c.execute("ALTER TABLE nodes ADD COLUMN goal_embedding BLOB")
            c.executescript(_OKF_SCHEMA)
            for name, decl in _OKF_COLUMNS:           # additive only: the explorer process may add them first
                if name not in cols:
                    try:
                        c.execute(f"ALTER TABLE nodes ADD COLUMN {name} {decl}")
                    except sqlite3.OperationalError as e:
                        if "duplicate column" not in str(e):
                            raise
        self._ids: List[str] = []
        self._mat = np.zeros((0, 0), dtype=np.float32)
        self._gids: List[str] = []
        self._gmat = np.zeros((0, 0), dtype=np.float32)
        self._reload_index()

    # ---- storage -----------------------------------------------------------------
    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        return conn

    def _reload_index(self) -> None:
        """Rebuilds the in-memory matrices (only nodes from the current embedder)."""
        with self._lock:
            with self._conn() as c:
                rows = c.execute(
                    "SELECT node_id, kind, embedding, goal_embedding FROM nodes WHERE embedder_id = ?",
                    (self.embedder.embedder_id,)).fetchall()
            self._ids = [r["node_id"] for r in rows]
            self._mat = (np.vstack([np.frombuffer(r["embedding"], dtype=np.float32) for r in rows])
                         if rows else np.zeros((0, 0), dtype=np.float32))
            goals = [r for r in rows if r["kind"] == "goal"]
            self._gids = [r["node_id"] for r in goals]
            self._gmat = (np.vstack([np.frombuffer(r["goal_embedding"] or r["embedding"], dtype=np.float32) for r in goals])
                          if goals else np.zeros((0, 0), dtype=np.float32))

    @staticmethod
    def _row_to_dict(r: sqlite3.Row) -> Dict[str, Any]:
        d = dict(r)
        d.pop("embedding", None)
        d["charge"] = json.loads(d["charge"])
        d["charge_floor"] = json.loads(d.get("charge_floor") or "{}")
        d["source_ref"] = json.loads(d.get("source_ref") or "[]")
        d["quotes"] = json.loads(d.get("quotes") or "[]")
        d["links"] = json.loads(d.get("links") or "[]")
        if not chains_memory_on():
            d["essence"] = None          # switched off: memories surface as they did before doc 04
        return d

    def _floor_of(self, charge: Dict[str, float]) -> Dict[str, float]:
        f = self.cfg.charge_floor_fraction
        return {k: round(v * f, 4) for k, v in charge.items()}

    def get(self, node_id: str) -> Optional[Dict[str, Any]]:
        with self._conn() as c:
            r = c.execute("SELECT * FROM nodes WHERE node_id = ?", (node_id,)).fetchone()
        return self._row_to_dict(r) if r else None

    def count(self) -> int:
        with self._conn() as c:
            return c.execute("SELECT COUNT(*) FROM nodes").fetchone()[0]

    def episodes(self, limit: int = 200) -> List[Dict[str, Any]]:
        """Her goals (the roots of what she lived through), the most recently recalled or made first."""
        with self._conn() as c:
            rows = c.execute("SELECT * FROM nodes WHERE kind = 'goal' ORDER BY COALESCE(last_recalled_at, created_at) "
                             "DESC LIMIT ?", (limit,)).fetchall()
        return [self._row_to_dict(r) for r in rows]

    def children(self, node_id: str) -> List[Dict[str, Any]]:
        with self._conn() as c:
            rows = c.execute(
                "SELECT * FROM nodes WHERE parent_id = ? ORDER BY created_at", (node_id,)
            ).fetchall()
        return [self._row_to_dict(r) for r in rows]

    def path_to_root(self, node_id: str) -> List[Dict[str, Any]]:
        """Root-first chain ending at node_id (goal -> ... -> node)."""
        chain: List[Dict[str, Any]] = []
        cur = self.get(node_id)
        while cur:
            chain.append(cur)
            cur = self.get(cur["parent_id"]) if cur["parent_id"] else None
        return list(reversed(chain))

    def _insert(self, *, parent_id, caused_by, kind, text, outcome_status, outcome_text, lesson,
                charge: Dict[str, float], mass: float, source_ref: Optional[List[int]] = None,
                quotes: Optional[List[str]] = None, essence: Optional[str] = None, synthetic: bool = False,
                links: Optional[List[str]] = None, at: Optional[float] = None,
                heard_from: Optional[str] = None) -> str:
        node_id = f"{kind[0]}_{uuid.uuid4().hex[:10]}"
        emb = self.embedder.embed([essence or _embedding_text(kind, text, outcome_text or "", lesson or "")])[0]
        with self._lock, self._conn() as c:
            c.execute(
                "INSERT INTO nodes (node_id,parent_id,caused_by,kind,text,outcome_status,outcome_text,lesson,"
                "embedding,embedder_id,charge,charge_floor,mass,created_at,source_ref,quotes,goal_embedding,"
                "essence,synthetic,links,heard_from) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (node_id, parent_id, caused_by, kind, text, outcome_status, outcome_text, lesson,
                 emb.astype(np.float32).tobytes(), self.embedder.embedder_id,
                 json.dumps(charge), json.dumps(self._floor_of(charge)), mass, at or time.time(),
                 json.dumps(source_ref or []), json.dumps(quotes or []),
                 emb.astype(np.float32).tobytes() if kind == "goal" else None,
                 essence, 1 if synthetic else 0, json.dumps(links or []), heard_from),
            )
            self._ids.append(node_id)
            self._mat = emb[None, :].copy() if self._mat.size == 0 else np.vstack([self._mat, emb])
            if kind == "goal":     # at insert time a goal has no lesson yet, so emb is the goal text alone
                self._gids.append(node_id)
                self._gmat = emb[None, :].copy() if self._gmat.size == 0 else np.vstack([self._gmat, emb])
        return node_id

    # ---- writing -----------------------------------------------------------------
    def add_goal(self, summary: str, charge: Optional[Dict[str, float]] = None,
                 mass: float = 1.0, source_ref: Optional[List[int]] = None,
                 quotes: Optional[List[str]] = None, at: Optional[float] = None,
                 heard_from: Optional[str] = None) -> Tuple[str, bool]:
        """
        Returns (node_id, created). A goal nearly identical to an existing one from the
        same audience (`heard_from`) strengthens that node instead of cloning it.
        `at`: when it happened, if not now (a talk distilled late is not remembered as just now).
        """
        charge = charge or {}
        audience = None if (not heard_from or heard_from == "master") else heard_from
        emb = self.embedder.embed([_embedding_text("goal", summary)])[0]
        with self._lock:
            if len(self._gids):
                sims = self._gmat @ emb
                cand = np.flatnonzero(sims >= self.cfg.dedup_cosine)
                if len(cand):
                    order = cand[np.argsort(sims[cand])[::-1]]
                    for idx in order:
                        node = self.get(self._gids[int(idx)])
                        if node and (node.get("heard_from") or None) == audience:
                            self.recall(node["node_id"], current_charge=charge)
                            self.add_provenance(node["node_id"], source_ref, quotes)
                            return node["node_id"], False
        return self._insert(parent_id=None, caused_by=None, kind="goal", text=summary,
                            outcome_status=None, outcome_text=None, lesson=None,
                            charge=charge, mass=mass, source_ref=source_ref, quotes=quotes,
                            at=at, heard_from=audience), True

    def add_provenance(self, node_id: str, source_ref: Optional[List[int]] = None,
                       quotes: Optional[List[str]] = None, max_refs: int = 200, max_quotes: int = 12) -> None:
        """A revisited memory keeps all its sources and quotes (bounded), instead of losing the older ones."""
        if not source_ref and not quotes:
            return
        with self._lock, self._conn() as c:
            r = c.execute("SELECT source_ref, quotes FROM nodes WHERE node_id = ?", (node_id,)).fetchone()
            if not r:
                return
            refs = (json.loads(r["source_ref"]) + [x for x in (source_ref or []) if x not in json.loads(r["source_ref"])])[-max_refs:]
            qs = (json.loads(r["quotes"]) + [q for q in (quotes or []) if q not in json.loads(r["quotes"])])[-max_quotes:]
            c.execute("UPDATE nodes SET source_ref = ?, quotes = ? WHERE node_id = ?",
                      (json.dumps(refs), json.dumps(qs), node_id))

    def add_action(self, goal_id: str, action: str, outcome_status: str, outcome_text: str = "",
                   lesson: str = "", charge: Optional[Dict[str, float]] = None,
                   caused_by: Optional[str] = None, parent_id: Optional[str] = None,
                   source_ref: Optional[List[int]] = None, quotes: Optional[List[str]] = None,
                   at: Optional[float] = None, heard_from: Optional[str] = None) -> str:
        """Records what was done under a goal, with its outcome and lesson."""
        status = outcome_status.upper()
        if status not in ("SUCCESS", "FAILURE", "PENDING"):
            raise ValueError(f"outcome_status must be SUCCESS, FAILURE or PENDING, got {outcome_status}")
        # Failures are weighty: they are the dead ends that prevent repeating a mistake.
        mass = 1.5 if status == "FAILURE" else 1.0
        audience = None if (not heard_from or heard_from == "master") else heard_from
        return self._insert(parent_id=parent_id or goal_id, caused_by=caused_by, kind="action", text=action,
                            outcome_status=status, outcome_text=outcome_text, lesson=lesson,
                            charge=charge or {}, mass=mass, source_ref=source_ref, quotes=quotes,
                            at=at, heard_from=audience)

    def resolve_goal(self, goal_id: str, lesson: str) -> None:
        """Stores the distilled lesson on the goal and re-embeds it to include that lesson.
        Doc 04: a lesson that replaces an earlier one is kept in the version record first (the explorer revises lessons
        here when a sourced finding contradicts them), and a node with an essence stays embedded by its essence."""
        node = self.get(goal_id)
        if not node or node["kind"] != "goal":
            raise KeyError(goal_id)
        if chains_memory_on() and node.get("lesson") and node["lesson"] != lesson:
            # The explorer writes "Contradicts what I learned: ..." as a step just before it revises the lesson for a
            # sourced finding. A lesson revised by thinking it over again is a revision, not a correction.
            kids = self.children(goal_id)
            corrected = (FINDING_CORRECTION in lesson and bool(kids)
                         and (kids[-1].get("outcome_text") or "").startswith("Contradicts what I learned:"))
            self.reshape(goal_id, lesson=lesson, change="corrected by a finding" if corrected else "lesson revised",
                         reason="a sourced finding contradicted the earlier lesson" if corrected
                         else "the lesson was revised", by="explorer" if corrected else "resolve_goal",
                         evidence=lesson if corrected else "")
            return
        essence = node.get("essence") if chains_memory_on() else None
        emb = self.embedder.embed([essence or _embedding_text("goal", node["text"], "", lesson)])[0]
        with self._lock, self._conn() as c:
            c.execute("UPDATE nodes SET lesson = ?, embedding = ? WHERE node_id = ?",
                      (lesson, emb.astype(np.float32).tobytes(), goal_id))
        self._set_vector(goal_id, emb)

    def _set_vector(self, node_id: str, emb: np.ndarray) -> None:
        with self._lock:
            try:
                self._mat[self._ids.index(node_id)] = emb
            except (ValueError, IndexError):
                self._reload_index()      # written by another process since the index was built

    # ---- reshaping (doc 04) --------------------------------------------------------------
    _CONTENT = ("text", "outcome_status", "outcome_text", "lesson", "essence")

    def _keep_original(self, c: sqlite3.Connection, node: Dict[str, Any]) -> None:
        """Before a node's content first changes, its original is kept as version 1."""
        if c.execute("SELECT 1 FROM node_versions WHERE node_id = ? LIMIT 1", (node["node_id"],)).fetchone():
            return
        c.execute("INSERT INTO node_versions (node_id, version, at, text, outcome_status, outcome_text, lesson, "
                  "essence, change, reason, by) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                  (node["node_id"], int(node.get("version") or 1), node["created_at"], node["text"],
                   node.get("outcome_status"), node.get("outcome_text"), node.get("lesson"), node.get("essence"),
                   "original", "as first remembered", "memory"))

    def reshape(self, node_id: str, *, lesson: Optional[str] = None, outcome_text: Optional[str] = None,
                essence: Optional[str] = None, change: str = "reshaped", reason: str = "", by: str = "",
                evidence: str = "") -> int:
        """Adds a version: the lesson, outcome or essence change, the original and every earlier version stay in the
        record, and the action itself (`text`) is never changed. Returns the new version number."""
        with self._lock, self._conn() as c:
            r = c.execute("SELECT * FROM nodes WHERE node_id = ?", (node_id,)).fetchone()
            if not r:
                raise KeyError(node_id)
            node = dict(r)
            self._keep_original(c, node)
            new = {"lesson": node.get("lesson") if lesson is None else lesson,
                   "outcome_text": node.get("outcome_text") if outcome_text is None else outcome_text,
                   "essence": node.get("essence") if essence is None else essence}
            last = c.execute("SELECT MAX(version) FROM node_versions WHERE node_id = ?", (node_id,)).fetchone()[0] or 1
            version = max(int(node.get("version") or 1), int(last)) + 1
            emb = self.embedder.embed([new["essence"] or _embedding_text(node["kind"], node["text"],
                                                                         new["outcome_text"] or "", new["lesson"] or "")])[0]
            now = time.time()
            c.execute("UPDATE nodes SET lesson = ?, outcome_text = ?, essence = ?, version = ?, embedding = ? "
                      "WHERE node_id = ?", (new["lesson"], new["outcome_text"], new["essence"], version,
                                            emb.astype(np.float32).tobytes(), node_id))
            c.execute("INSERT INTO node_versions (node_id, version, at, text, outcome_status, outcome_text, lesson, "
                      "essence, change, reason, by, evidence) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                      (node_id, version, now, node["text"], node.get("outcome_status"), new["outcome_text"],
                       new["lesson"], new["essence"], change, reason, by, evidence))
            c.execute("INSERT INTO node_timeline (node_id, at, kind, text) VALUES (?,?,?,?)",
                      (node_id, now, change, f"Version {version}: {reason or change}" + (f" (by {by})" if by else "")))
        self._set_vector(node_id, emb)
        return version

    def restore(self, node_id: str, version: int, reason: str, by: str) -> int:
        """Undoing a reshape is itself a new version, equal to an earlier one: nothing is erased."""
        with self._conn() as c:
            v = c.execute("SELECT * FROM node_versions WHERE node_id = ? AND version = ?", (node_id, version)).fetchone()
        if not v:
            raise KeyError(f"{node_id} v{version}")
        return self.reshape(node_id, lesson=v["lesson"] or "", outcome_text=v["outcome_text"] or "",
                            essence=v["essence"] or "", change="restored",
                            reason=f"restored to version {version}: {reason}", by=by)

    def versions(self, node_id: str) -> List[Dict[str, Any]]:
        with self._conn() as c:
            return [dict(r) for r in c.execute("SELECT * FROM node_versions WHERE node_id = ? ORDER BY version, id",
                                               (node_id,)).fetchall()]

    def timeline(self, node_id: str) -> List[Dict[str, Any]]:
        with self._conn() as c:
            return [dict(r) for r in c.execute("SELECT * FROM node_timeline WHERE node_id = ? ORDER BY at, id",
                                               (node_id,)).fetchall()]

    def add_timeline(self, node_id: str, kind: str, text: str) -> None:
        with self._lock, self._conn() as c:
            c.execute("INSERT INTO node_timeline (node_id, at, kind, text) VALUES (?,?,?,?)",
                      (node_id, time.time(), kind, text))

    def unfelt_corrections(self, limit: int = 20) -> List[Dict[str, Any]]:
        """Versions where a sourced finding corrected one of her lessons and she has not yet felt it."""
        with self._conn() as c:
            return [dict(r) for r in c.execute(
                "SELECT * FROM node_versions WHERE change = 'corrected by a finding' AND guilt_felt = 0 "
                "ORDER BY at LIMIT ?", (limit,)).fetchall()]

    def mark_felt(self, version_ids: List[int]) -> None:
        if version_ids:
            with self._lock, self._conn() as c:
                c.executemany("UPDATE node_versions SET guilt_felt = 1 WHERE id = ?", [(i,) for i in version_ids])

    def add_summary(self, title: str, essence: str, links: List[str], mass: float,
                    charge: Optional[Dict[str, float]] = None) -> str:
        """One of her own summaries (doc 03): a synthetic goal, embedded by its essence alone, linked to its sources.
        Never merged into a lived memory by similarity."""
        return self._insert(parent_id=None, caused_by=None, kind="goal", text=title, outcome_status=None,
                            outcome_text=None, lesson=None, charge=charge or {}, mass=mass, essence=essence,
                            synthetic=True, links=links)

    def add_task(self, text: str, essence: str, mass: float, *, change: str, reason: str, by: str,
                 evidence: str = "", outcome_text: str = "", charge: Optional[Dict[str, float]] = None) -> str:
        """A task or note of hers (doc 05): a goal embedded by its essence. Its first status is version 1, so the
        status lives in the version record from the start (mind/notes.py reads it from there)."""
        node_id = self._insert(parent_id=None, caused_by=None, kind="goal", text=text, outcome_status=None,
                               outcome_text=outcome_text or None, lesson=None, charge=charge or {}, mass=mass,
                               essence=essence)
        now = time.time()
        with self._lock, self._conn() as c:
            c.execute("INSERT INTO node_versions (node_id, version, at, text, outcome_status, outcome_text, lesson, "
                      "essence, change, reason, by, evidence) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                      (node_id, 1, now, text, None, outcome_text or None, None, essence, change, reason, by, evidence))
            c.execute("INSERT INTO node_timeline (node_id, at, kind, text) VALUES (?,?,?,?)",
                      (node_id, now, change, f"Version 1: {reason or change}" + (f" (by {by})" if by else "")))
        return node_id

    # ---- reading -----------------------------------------------------------------
    def _refresh_if_changed(self) -> None:
        """Another process (the explorer) may have written nodes or lessons; reload the index when the table moved.
        Checked at most every INDEX_CHECK_EVERY_S, so the explorer's newest nodes may wait that long to be recalled."""
        now = time.time()
        if now - getattr(self, "_sig_checked", 0.0) < INDEX_CHECK_EVERY_S:
            return
        self._sig_checked = now
        with self._conn() as c:
            sig = tuple(c.execute("SELECT COUNT(*), COALESCE(MAX(rowid), 0), COUNT(lesson) FROM nodes WHERE embedder_id = ?",
                                  (self.embedder.embedder_id,)).fetchone())
        if sig != getattr(self, "_sig", None):
            self._reload_index()
            self._sig = sig

    def vector(self, node_id: str) -> Optional[np.ndarray]:
        """A node's unit vector from the index, or None if this embedder has not indexed it."""
        self._refresh_if_changed()
        try:
            return self._mat[self._ids.index(node_id)]
        except ValueError:
            return None

    def similarities(self, query_vec: np.ndarray) -> Tuple[List[str], np.ndarray]:
        """Cosine of a unit query vector against every node of this embedder."""
        self._refresh_if_changed()
        with self._lock:
            ids, mat = list(self._ids), self._mat
        if not ids:
            return [], np.zeros(0, dtype=np.float32)
        return ids, mat @ query_vec.astype(np.float32)

    # ---- plasticity ----------------------------------------------------------------
    def recall(self, node_id: str, current_charge: Optional[Dict[str, float]] = None,
               arousal: float = 0.5) -> None:
        """A recall strengthens the node and nudges its charge toward the current mood."""
        with self._lock, self._conn() as c:
            r = c.execute("SELECT mass, charge, recall_count FROM nodes WHERE node_id = ?", (node_id,)).fetchone()
            if not r:
                return
            gain = self.cfg.rumination_eta * (1.0 + arousal)
            if chains_memory_on():     # doc 03: each recall strengthens a memory a little less than the one before
                gain /= 1.0 + self.cfg.recall_diminish * r["recall_count"]
            mass = min(self.cfg.mass_max, r["mass"] + gain)
            charge = json.loads(r["charge"])
            if current_charge is not None:
                for ch in set(charge) | set(current_charge):
                    old = charge.get(ch, 0.0)
                    charge[ch] = round(old + self.cfg.reconsolidation_rate * (current_charge.get(ch, 0.0) - old), 4)
            c.execute("UPDATE nodes SET mass=?, charge=?, charge_floor=?, recall_count=recall_count+1, "
                      "last_recalled_at=? WHERE node_id=?",
                      (mass, json.dumps(charge), json.dumps(self._floor_of(charge)), time.time(), node_id))

    def decay(self, elapsed_hours: float, keep: Optional[set] = None) -> None:
        """
        Unrecalled memories deteriorate, they do not perish.
        - mass relaxes toward a small floor;
        - the remembered emotion fades toward a floor share of itself, slowly, and more slowly
          the heavier the situation (high mass or strong charge).
        `keep`: memories that do not fade at all (doc 05: a task or promise while its note is open).
        """
        cfg = self.cfg
        keep = keep or set()
        with self._lock, self._conn() as c:
            for r in c.execute("SELECT node_id, mass, charge, charge_floor FROM nodes").fetchall():
                if r["node_id"] in keep:
                    continue
                charge, floor = json.loads(r["charge"]), json.loads(r["charge_floor"] or "{}")
                intensity = max([abs(v) for v in charge.values()] or [0.0])
                mass_rate = cfg.mass_decay_per_h / (1.0 + intensity)
                new_mass = cfg.mass_min + (r["mass"] - cfg.mass_min) * math.exp(-mass_rate * elapsed_hours)
                weight = 1.0 + 3.0 * intensity + math.log1p(r["mass"])      # heavier = slower fading
                fade = math.exp(-cfg.charge_decay_per_h / weight * elapsed_hours)
                new_charge = {k: round(floor.get(k, 0.0) + (v - floor.get(k, 0.0)) * fade, 4) for k, v in charge.items()}
                c.execute("UPDATE nodes SET mass = ?, charge = ? WHERE node_id = ?",
                          (max(cfg.mass_min, new_mass), json.dumps(new_charge), r["node_id"]))

    def dead_ends_under(self, goal_id: str) -> List[Dict[str, Any]]:
        return [n for n in self.children(goal_id) if n["outcome_status"] == "FAILURE"]
