"""
Her inner log: everything her mind actually did, newest first, from what was recorded.

  explore   an explorer cycle: what she weighed (each item's interest and why), what she read or asked, what came of it;
            or a look back over all her memories (what she thought, what she kept and what it rests on)
  thought   one step of thinking over a finding, with what it was given and how it was judged
  recall    a memory that came back on its own (and to what)
  feeling   her named feeling changing
  heard / said   Master's words and her replies
  memory    an episode written into her memory tree

Read only: explorer.db (cycles), thought_traces.db (her thoughts), mind_events.db (what happened in her mind),
mind_tree.db (what she remembers).
"""
import json
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional

THOUGHT_CATEGORY = "RECENT_FINDING"
EVENT_KINDS = {"memory": "recall", "feeling": "feeling", "user_speech": "heard", "user_text": "heard",
               "speech": "said", "percept": "overheard"}


def _rows(db: str, sql: str, args=()) -> List[Dict[str, Any]]:
    if not Path(db).exists():
        return []
    with sqlite3.connect(db) as c:
        c.row_factory = sqlite3.Row
        try:
            return [dict(r) for r in c.execute(sql, args)]
        except sqlite3.OperationalError:
            return []


def _json(s: Optional[str]) -> Any:
    try:
        return json.loads(s) if s else {}
    except ValueError:
        return {}


def _explores(db: str, since: float, limit: int) -> List[Dict[str, Any]]:
    out = []
    for r in _rows(db, "SELECT ts, outcome, goal_id, detail FROM cycles WHERE ts > ? ORDER BY ts DESC LIMIT ?",
                   (since, limit)):
        d = _json(r["detail"]) if r["detail"] else {}
        d = d if isinstance(d, dict) else {"note": d}
        out.append({"ts": r["ts"], "kind": "explore", "outcome": r["outcome"], "goal_id": r["goal_id"],
                    "question": d.get("question", ""), "finding": d.get("finding", ""), "lesson": d.get("lesson", ""),
                    "item": d.get("item", ""), "task": d.get("task", ""), "contradicts": d.get("contradicts", ""),
                    "follow_ups": [f.get("question") for f in d.get("follow_ups") or [] if isinstance(f, dict)],
                    "considered": d.get("considered") or [], "how": d.get("how") or {},
                    "plan": {k: d.get(k) for k in ("aspiration", "knows", "unknown", "moves", "set_aside")}
                            if r["outcome"] == "plan" else {},
                    "woken": [w.get("question") for w in d.get("woken") or [] if isinstance(w, dict)],
                    "review": {k: d.get(k) for k in ("dropped", "merged", "added") if d.get(k)},
                    "looked_back": {k: d.get(k) for k in ("memories_seen", "thinking", "reflections", "questions",
                                                          "set_aside", "prompt")}
                                   if r["outcome"] in ("looked_back", "nothing_kept") else {},
                    "note": d.get("note") or d.get("error") or ""})
    return out


def _thoughts(db: str, since: float, limit: int) -> List[Dict[str, Any]]:
    out = []
    for r in _rows(db, "SELECT trace_id, timestamp, thought, model, latency_ms, chain_id, chain_step, "
                       "chain_total_steps, telemetry_snapshot, llm_call FROM thought_traces "
                       "WHERE category = ? AND timestamp > ? ORDER BY timestamp DESC LIMIT ?",
                   (THOUGHT_CATEGORY, since, limit)):
        t, call = _json(r["telemetry_snapshot"]), _json(r["llm_call"])
        prog = (t.get("state_of_mind_decision") or {}).get("progression") or {}
        out.append({"ts": r["timestamp"], "kind": "thought", "trace_id": r["trace_id"], "chain_id": r["chain_id"],
                    "step": r["chain_step"], "total_steps": r["chain_total_steps"], "thought": r["thought"],
                    "topic": t.get("topic", ""), "aspiration": t.get("aspiration", ""),
                    "judged": prog.get("outcome", ""), "novelty": prog.get("novelty"),
                    "overseer": (t.get("state_of_mind_decision") or {}).get("overseer"),
                    "next_question": t.get("next_question"), "felt": [f.get("name") for f in t.get("felt") or []][:2],
                    "model": r["model"], "latency_ms": r["latency_ms"],
                    "prompt": call.get("user_prompt", ""), "system": call.get("system_instruction", "")})
    return out


def _events(db: str, since: float, limit: int) -> List[Dict[str, Any]]:
    marks = ",".join("?" * len(EVENT_KINDS))
    out = []
    for r in _rows(db, f"SELECT ts, type, origin, text, ref, meta FROM events WHERE type IN ({marks}) AND ts > ? "
                       f"ORDER BY id DESC LIMIT ?", (*EVENT_KINDS, since, limit)):
        meta = _json(r["meta"])
        out.append({"ts": r["ts"], "kind": EVENT_KINDS[r["type"]], "text": r["text"], "ref": r["ref"],
                    "title": meta.get("title", ""), "when": meta.get("when", ""), "origin": r["origin"]})
    return out


def _memories(db: str, since: float, limit: int) -> List[Dict[str, Any]]:
    return [{"ts": r["created_at"], "kind": "memory", "node_id": r["node_id"], "node": r["kind"], "text": r["text"],
             "status": r["outcome_status"] or "", "outcome": r["outcome_text"] or "", "lesson": r["lesson"] or "",
             "parent_id": r["parent_id"]}
            for r in _rows(db, "SELECT node_id, parent_id, kind, text, outcome_status, outcome_text, lesson, created_at "
                               "FROM nodes WHERE created_at > ? ORDER BY created_at DESC LIMIT ?", (since, limit))]


def build(explorer_db: str, traces_db: str, events_db: str, mind_db: str, since: float = 0.0,
          limit: int = 200) -> List[Dict[str, Any]]:
    """Newest first, at most `limit` entries, only those after `since` (epoch seconds)."""
    entries = (_explores(explorer_db, since, limit) + _thoughts(traces_db, since, limit)
               + _events(events_db, since, limit) + _memories(mind_db, since, limit))
    return sorted(entries, key=lambda e: e["ts"] or 0, reverse=True)[:limit]
