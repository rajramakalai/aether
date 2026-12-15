"""
Chains of thought that last, end, get summed up and get taken up again (design doc 03), written as memories reshaped
the OKF way (doc 04).

- Every chain is stored in data/chains.db with its full record: each step's thought, her own claim of progress, her
  readiness choice, the overseer's verdict, and how the chain ended. A restart loses nothing, and an unfinished chain
  is carried on after a restart.
- Three endings (plus "done", when she says she has what she can get from it):
    paused       she was still getting somewhere: an open thread she can take up again;
    no_progress  she wasn't getting further: it rests;
    dead_end     she went round in circles: it reopens only with new material.
- A chain that ends writes one summary of the topic: established, tried and failed, still unknown, what's next, plus a
  short essence rewritten from the topic's whole record (every chain on it), not from the last summary. The summary is
  one of her own memories (synthetic, heavier, labelled as hers, linked to its sources). The next chain on the topic
  starts from where it left off. Nothing at all found means no summary, and the skip is logged.
- The overseer's verdicts are kept in the record for the owner but never shown to her (doc 01): the summary is written
  from her own thoughts and claims.

Switch: AETHER_CHAINS_MEMORY=0 (mind.memory_tree.chains_memory_on).
"""
import json
import os
import random
import re
import sqlite3
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

from mind.config import DEFAULT

DB_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "chains.db")

PAUSED, NO_PROGRESS, DEAD_END, DONE = "paused", "no_progress", "dead_end", "done"
# Her readiness choices (doc 03's list): what she does after each step.
READY = ("act", "think_more", "follow_memories", "look_outside", "ask_master")
SUMMARY_TITLE = "My own summary, from thinking over: "

# A chain's topic starts with what kind of thinking it is ("Taking up again: ..."). Topics built from an earlier topic
# or memory stacked these words up ("Taking up again: Something I wrote down (idea to explore): Re-checking: ...")
# until the 120-character cut left nothing but them (seen 2026-12-07). bare_topic() takes them off before a new one is
# put in front; untangle() keeps only the first of them in a memory written before that.
_TOPIC_WORDS = (r"(?:Taking up again|Re-checking|What comes back with|Going back over what I told Master|"
                r"Something I wrote down \([^():\"]{1,15}\)|My own summary, from thinking over|"
                r"An idea I wish to explore further|A question only Master can answer, from my own thinking)\s*:\s*")
_LEADING_WORDS = re.compile(r"^\s*" + _TOPIC_WORDS)
_ANY_WORDS = re.compile(_TOPIC_WORDS)
# Cut off mid-way ("Something I wrote down (idea to expl"): the note kinds are at most 15 characters.
_CUT_WORDS = re.compile(r"Something I wrote down \([^():\"]{0,15}?(?=\s+(?:connects with my memory|It is still open)|\"|$)")


def bare_topic(text: str) -> str:
    """The topic without the words saying what kind of thinking it was."""
    text = text or ""
    while True:
        bare = _LEADING_WORDS.sub("", text, count=1)
        if bare == text:
            return text
        text = bare


def untangle(text: str) -> str:
    """A memory as it should read: its first kind-of-thinking words, with the ones stacked after them taken out."""
    text = text or ""
    head = _LEADING_WORDS.match(text)
    first = head.group(0) if head else ""
    rest = _CUT_WORDS.sub("", _ANY_WORDS.sub("", text[len(first):]))
    return first + re.sub(r"\s{2,}", " ", rest).strip()

_SCHEMA = """
CREATE TABLE IF NOT EXISTS chains (
    chain_id TEXT PRIMARY KEY,
    kind TEXT NOT NULL,              -- finding | retake | wander | recheck
    topic_key TEXT NOT NULL,         -- finding-<goal id> or memory-<node id>: chains on one topic share it
    topic TEXT NOT NULL,
    seed TEXT NOT NULL,              -- JSON: what she was given to think over
    parent_chain_id TEXT,
    started_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    ended_at REAL,
    ending TEXT,                     -- NULL while it runs; paused | no_progress | dead_end | done
    end_reason TEXT,
    steps TEXT NOT NULL DEFAULT '[]',
    summary TEXT,                    -- JSON
    summary_node_id TEXT,
    retakes INTEGER NOT NULL DEFAULT 0,
    asked_goal_id TEXT               -- the explorer goal her NEXT question became: its answer takes the topic up again
);
CREATE INDEX IF NOT EXISTS idx_chains_topic ON chains(topic_key, started_at);
CREATE INDEX IF NOT EXISTS idx_chains_ending ON chains(ending, ended_at);
"""


class ChainStore:
    def __init__(self, db_path: str = DB_PATH):
        self.db_path = str(db_path)
        self._lock = threading.Lock()
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        with self._conn() as c:
            c.executescript(_SCHEMA)

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=10.0)
        conn.row_factory = sqlite3.Row
        return conn

    @staticmethod
    def _row(r: Optional[sqlite3.Row]) -> Optional[Dict[str, Any]]:
        if r is None:
            return None
        d = dict(r)
        d["seed"] = json.loads(d["seed"] or "{}")
        d["steps"] = json.loads(d["steps"] or "[]")
        d["summary"] = json.loads(d["summary"]) if d.get("summary") else None
        return d

    def save(self, rec: Dict[str, Any]) -> None:
        with self._lock, self._conn() as c:
            c.execute(
                "INSERT INTO chains (chain_id, kind, topic_key, topic, seed, parent_chain_id, started_at, updated_at, "
                "ended_at, ending, end_reason, steps, summary, summary_node_id, retakes, asked_goal_id) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT(chain_id) DO UPDATE SET "
                "updated_at=excluded.updated_at, ended_at=excluded.ended_at, ending=excluded.ending, "
                "end_reason=excluded.end_reason, steps=excluded.steps, summary=excluded.summary, "
                "summary_node_id=excluded.summary_node_id, retakes=excluded.retakes, asked_goal_id=excluded.asked_goal_id, "
                "seed=excluded.seed, started_at=excluded.started_at",
                (rec["chain_id"], rec["kind"], rec["topic_key"], rec["topic"], json.dumps(rec.get("seed") or {}, default=str),
                 rec.get("parent_chain_id"), rec["started_at"], time.time(), rec.get("ended_at"), rec.get("ending"),
                 rec.get("end_reason"), json.dumps(rec.get("steps") or [], default=str),
                 json.dumps(rec["summary"], default=str) if rec.get("summary") is not None else None,
                 rec.get("summary_node_id"), int(rec.get("retakes") or 0), rec.get("asked_goal_id")))

    def by_asked(self, goal_id: str) -> Optional[Dict[str, Any]]:
        """The chain whose NEXT question became this explorer goal."""
        with self._conn() as c:
            return self._row(c.execute("SELECT * FROM chains WHERE asked_goal_id = ? ORDER BY started_at DESC LIMIT 1",
                                       (goal_id,)).fetchone())

    def get(self, chain_id: str) -> Optional[Dict[str, Any]]:
        with self._conn() as c:
            return self._row(c.execute("SELECT * FROM chains WHERE chain_id = ?", (chain_id,)).fetchone())

    def unfinished(self) -> List[Dict[str, Any]]:
        with self._conn() as c:
            return [self._row(r) for r in c.execute("SELECT * FROM chains WHERE ending IS NULL ORDER BY updated_at DESC")]

    def on_topic(self, topic_key: str) -> List[Dict[str, Any]]:
        with self._conn() as c:
            return [self._row(r) for r in c.execute("SELECT * FROM chains WHERE topic_key = ? ORDER BY started_at",
                                                    (topic_key,))]

    def has_topic(self, topic_key: str) -> bool:
        with self._conn() as c:
            return c.execute("SELECT 1 FROM chains WHERE topic_key = ? LIMIT 1", (topic_key,)).fetchone() is not None

    def summary_node(self, topic_key: str) -> Optional[str]:
        with self._conn() as c:
            r = c.execute("SELECT summary_node_id FROM chains WHERE topic_key = ? AND summary_node_id IS NOT NULL "
                          "ORDER BY started_at DESC LIMIT 1", (topic_key,)).fetchone()
        return r["summary_node_id"] if r else None

    def open_threads(self, ended_before: float, max_retakes: int) -> List[Dict[str, Any]]:
        """Paused chains (she was still getting somewhere) that are the latest on their topic, oldest pause first."""
        with self._conn() as c:
            rows = c.execute(
                "SELECT * FROM chains c WHERE ending = ? AND ended_at <= ? AND retakes < ? AND started_at = "
                "(SELECT MAX(started_at) FROM chains d WHERE d.topic_key = c.topic_key) ORDER BY ended_at",
                (PAUSED, ended_before, max_retakes)).fetchall()
        return [self._row(r) for r in rows]

    def recent_seed_keys(self, n: int) -> List[str]:
        with self._conn() as c:
            return [r["topic_key"] for r in c.execute("SELECT topic_key FROM chains ORDER BY started_at DESC LIMIT ?", (n,))]

    def last_started(self, kinds: Tuple[str, ...]) -> float:
        with self._conn() as c:
            r = c.execute(f"SELECT MAX(started_at) FROM chains WHERE kind IN ({','.join('?' * len(kinds))})",
                          kinds).fetchone()
        return float(r[0] or 0.0)

    def recent(self, n: int = 20) -> List[Dict[str, Any]]:
        with self._conn() as c:
            return [self._row(r) for r in c.execute("SELECT * FROM chains ORDER BY started_at DESC LIMIT ?", (n,))]


# ---- the summary ----------------------------------------------------------------------------------------------------
_ENDED = {PAUSED: "I stopped while I was still getting somewhere, so I can come back to it",
          NO_PROGRESS: "I stopped because I wasn't getting any further",
          DEAD_END: "I stopped because I was going round in circles",
          DONE: "I stopped because I had what I could get from it for now"}

SUMMARY_SYSTEM = (
    "You are Aether, writing down for yourself where a train of thought got to, so that you can pick it up again later. "
    "Use only your own thoughts below and the earlier record. Add no facts, names or numbers that are not in them. Be "
    "specific: say what was actually established, not that a subject is interesting. Be honest about what failed, what "
    "went in circles and what you only imagined: a connection you made is your own reflection, not a fact."
)

SUMMARY_ASK = """Answer with JSON only:
{"found_anything": true or false (false only if nothing at all came of it, not even a dead end worth remembering),
 "established": ["what this chain actually established, one short sentence each"],
 "tried_and_failed": ["what was tried and didn't work, the dead ends and the shortcomings of this thinking"],
 "still_unknown": ["what is still not known"],
 "next": "the one thing to do next on this topic, or an empty string",
 "essence": "two or three sentences in the first person about the whole topic so far, from the whole record: what I
             know, what failed, what is open. Specific, not general."}"""


def _lines(xs: Any) -> List[str]:
    return [str(x).strip() for x in (xs if isinstance(xs, list) else [xs] if xs else []) if str(x).strip()][:6]


def summary_text(s: Dict[str, Any]) -> str:
    parts = []
    for key, head in (("established", "Established"), ("tried_and_failed", "Tried and failed"),
                      ("still_unknown", "Still unknown")):
        if s.get(key):
            parts.append(f"{head}: " + "; ".join(s[key]))
    if s.get("next"):
        parts.append(f"Next: {s['next']}")
    return ". ".join(p.rstrip(".") for p in parts) + ("." if parts else "")


def summarise(rec: Dict[str, Any], earlier: List[Dict[str, Any]],
              llm_json: Callable[[List[Dict[str, str]]], Optional[Dict[str, Any]]]) -> Dict[str, Any]:
    """The chain's summary, written by her from her own thoughts and claims (never the overseer's verdicts).
    Returns {"status": "written", ...fields} | {"status": "skipped", "why"} | {"status": "failed", "why"}."""
    thoughts = "\n".join(f"{s['step']}. {s['thought']}" + (f"\n   (I felt: {s['claim']})" if s.get("claim") else "")
                         for s in rec["steps"])
    record = "\n".join(f"- {time.strftime('%d %b %H:%M', time.localtime(e['started_at']))}, "
                       f"{_ENDED.get(e.get('ending') or '', 'unfinished')}: {summary_text(e['summary'])}"
                       for e in earlier if (e.get("summary") or {}).get("status") == "written")
    user = (f"Topic: {rec['topic']}\n\n"
            + (f"Earlier record on this topic:\n{record}\n\n" if record else "")
            + f"This time, my thoughts were:\n{thoughts}\n\nHow it ended: {_ENDED.get(rec['ending'], rec['ending'])}"
            + (f" ({rec['end_reason']})" if rec.get("end_reason") else "") + ".\n\n" + SUMMARY_ASK)
    parsed = llm_json([{"role": "system", "content": SUMMARY_SYSTEM}, {"role": "user", "content": user}])
    if not isinstance(parsed, dict):
        return {"status": "failed", "why": "no model wrote the summary"}
    s = {"established": _lines(parsed.get("established")), "tried_and_failed": _lines(parsed.get("tried_and_failed")),
         "still_unknown": _lines(parsed.get("still_unknown")), "next": str(parsed.get("next") or "").strip()[:300],
         "essence": str(parsed.get("essence") or "").strip()[:900]}
    found = parsed.get("found_anything")
    if found is False or not (s["established"] or s["tried_and_failed"] or s["still_unknown"] or s["next"]):
        return {"status": "skipped", "why": "nothing at all was found"}
    if not s["essence"]:
        s["essence"] = summary_text(s)
    return {"status": "written", **s}


def _gateway_json(messages: List[Dict[str, str]]) -> Optional[Dict[str, Any]]:
    from core.omniroute_client import call_llm_gateway_json
    parsed, _ = call_llm_gateway_json(messages, temperature=0.2, max_tokens=DEFAULT.chains.summary_tokens,
                                      timeout=60.0, role="summarizer")
    return parsed


# ---- where her mind wanders -----------------------------------------------------------------------------------------
def wander_seed(tree, exclude: List[str], rng: Optional[random.Random] = None) -> Optional[Dict[str, Any]]:
    """A memory to start from when nothing new came in: any of her lived memories, unrelated ones included, weighted by
    how much it weighs and less the more often it has already come back (so the same few don't win every time).
    Memories that started one of her recent chains, and her own summaries, are left out."""
    rng = rng or random.Random()
    goals = [g for g in tree.episodes(limit=100000)
             if not g.get("synthetic") and f"memory-{g['node_id']}" not in exclude and g.get("text")]
    if not goals:
        return None
    weights = [max(0.05, g["mass"]) / (1.0 + 0.1 * g["recall_count"]) for g in goals]
    return rng.choices(goals, weights=weights, k=1)[0]
