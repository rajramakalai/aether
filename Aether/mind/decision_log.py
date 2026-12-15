"""
Every addressing-gate decision, kept so it can be corrected and learned from.

Unlike the 1,000-item thought-trace ring buffer, nothing here is pruned. A row's `label` starts empty; the owner sets it
(speak / observe / note) when the gate got it wrong or right, and scripts/train_addressing_gate.py trains on labelled rows.
Unlabelled rows are never trained on: the gate's own guesses would only teach it its own mistakes.
"""
import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

DB_PATH = Path(__file__).resolve().parent.parent / "data" / "decision_log.db"
VALID_LABELS = ("speak", "observe", "note")


class DecisionLog:
    def __init__(self, path: Path = DB_PATH):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        with self._conn() as c:
            c.execute("""CREATE TABLE IF NOT EXISTS decisions (
                id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL NOT NULL, utterance TEXT NOT NULL,
                agent_text TEXT, secs_since_agent REAL, speaker TEXT, is_owner INTEGER, direct INTEGER,
                action TEXT NOT NULL, confidence REAL, source TEXT, probs TEXT,
                label TEXT, labelled_at REAL)""")

    def _conn(self) -> sqlite3.Connection:
        c = sqlite3.connect(self.path, timeout=10.0)
        c.row_factory = sqlite3.Row
        return c

    def record(self, *, utterance: str, action: str, confidence: float, source: str, probs: Optional[Dict[str, float]],
               agent_text: Optional[str], secs_since_agent: Optional[float], speaker: str, is_owner: bool,
               direct: bool) -> int:
        with self._lock, self._conn() as c:
            cur = c.execute(
                "INSERT INTO decisions (ts, utterance, agent_text, secs_since_agent, speaker, is_owner, direct, action,"
                " confidence, source, probs) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (time.time(), utterance, agent_text, secs_since_agent, speaker, int(is_owner), int(direct), action,
                 confidence, source, json.dumps(probs) if probs else None))
            return int(cur.lastrowid)

    def label(self, decision_id: int, label: str) -> bool:
        if label not in VALID_LABELS:
            raise ValueError(f"label must be one of {VALID_LABELS}")
        with self._lock, self._conn() as c:
            return c.execute("UPDATE decisions SET label=?, labelled_at=? WHERE id=?",
                             (label, time.time(), decision_id)).rowcount == 1

    def recent(self, limit: int = 100, unlabelled_only: bool = False) -> List[Dict[str, Any]]:
        sql = "SELECT * FROM decisions" + (" WHERE label IS NULL" if unlabelled_only else "") + " ORDER BY id DESC LIMIT ?"
        with self._conn() as c:
            return [dict(r) for r in c.execute(sql, (min(max(limit, 1), 1000),))]

    def labelled(self) -> List[Dict[str, Any]]:
        """Rows the owner has labelled, oldest first."""
        with self._conn() as c:
            return [dict(r) for r in c.execute("SELECT * FROM decisions WHERE label IS NOT NULL ORDER BY id")]

    def stats(self) -> Dict[str, Any]:
        with self._conn() as c:
            total = c.execute("SELECT COUNT(*) FROM decisions").fetchone()[0]
            lab = c.execute("SELECT COUNT(*) FROM decisions WHERE label IS NOT NULL").fetchone()[0]
            wrong = c.execute("SELECT COUNT(*) FROM decisions WHERE label IS NOT NULL AND label != lower(action)").fetchone()[0]
        return {"total": total, "labelled": lab, "corrected": wrong}


_log: Optional[DecisionLog] = None


def get_decision_log() -> DecisionLog:
    global _log
    if _log is None:
        _log = DecisionLog()
    return _log
