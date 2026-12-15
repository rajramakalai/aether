"""
The curiosity tree: how her exploring actually went, built only from what was recorded.

  spark (what set it off: a feed item, Master, her own thinking)
    └─ question ─┬─ follow-up question ...
                 ├─ train of thought (heartbeat chain: steps that deepened, circled or got stuck)
                 └─ outcome (finding / no answer / waiting on a helper)
  plus links from a finding back to an older memory it revised.

Idle trains of thought that were not about one of her questions hang under one "wandering thoughts" root.
Each question carries the ways she tried to answer it (explorer.db `tries`), when she last touched it, and how much
drive its line of thought has left (explorer/drive.py); each outcome carries the feeling her memory of it holds.
Read only: explorer.db (her questions and tries), thought_traces.db (heartbeat chains), mind_tree.db (revised memories).
"""
import json
import sqlite3
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from explorer import drive

WANDERING = "wandering"
STEP_CHARS = 600


def _rows(db: str, sql: str, args=()) -> List[Dict[str, Any]]:
    if not Path(db).exists():
        return []
    with sqlite3.connect(db) as c:
        c.row_factory = sqlite3.Row
        try:
            return [dict(r) for r in c.execute(sql, args)]
        except sqlite3.OperationalError:        # a table not created yet: nothing to show from it
            return []


def _json(s: Optional[str]) -> Dict[str, Any]:
    try:
        return json.loads(s) if s else {}
    except ValueError:
        return {}


def _chains(traces_db: str, limit: int) -> List[Dict[str, Any]]:
    """The latest heartbeat chains, each with its steps and how each step was judged."""
    ids = _rows(traces_db, "SELECT chain_id, MAX(timestamp) AS ts FROM thought_traces WHERE chain_id IS NOT NULL "
                           "AND chain_id != '' GROUP BY chain_id ORDER BY ts DESC LIMIT ?", (limit,))
    chains = []
    for r in ids:
        steps = _rows(traces_db, "SELECT trace_id, timestamp, category, thought, chain_step, dopamine_level, "
                                 "telemetry_snapshot FROM thought_traces WHERE chain_id = ? "
                                 "ORDER BY chain_step, timestamp", (r["chain_id"],))
        topic, goal_id, out = "", "", []
        for s in steps:
            tele = _json(s["telemetry_snapshot"])
            topic = topic or tele.get("topic") or ""
            goal_id = goal_id or tele.get("goal_id") or ""
            prog = (tele.get("state_of_mind_decision") or {}).get("progression") or {}
            out.append({"step": s["chain_step"], "at": s["timestamp"], "thought": (s["thought"] or "")[:STEP_CHARS],
                        "judged": prog.get("outcome") or "", "momentum": s["dopamine_level"]})
        chains.append({"chain_id": r["chain_id"], "theme": steps[0]["category"] if steps else "", "topic": topic,
                       "goal_id": goal_id, "steps": out, "at": steps[0]["timestamp"] if steps else r["ts"],
                       "ended": out[-1]["judged"] if out else ""})
    return chains


def _revisions(mind_db: str, goals: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Findings that overturned an older memory: the same action recorded under the old goal as a contradiction."""
    links = []
    for g in goals:
        if not g.get("memory_node_id"):
            continue
        for a in _rows(mind_db, "SELECT text FROM nodes WHERE parent_id = ? AND kind = 'action'", (g["memory_node_id"],)):
            for old in _rows(mind_db, "SELECT n.parent_id, p.text FROM nodes n JOIN nodes p ON p.node_id = n.parent_id "
                                      "WHERE n.kind = 'action' AND n.text = ? AND n.parent_id != ? "
                                      "AND n.outcome_text LIKE 'Contradicts what I learned%'",
                             (a["text"], g["memory_node_id"])):
                links.append({"from": g["goal_id"], "to": f"memory-{old['parent_id']}", "memory": old["text"],
                              "kind": "revised"})
    return links


def _feelings(mind_db: str, goals: List[Dict[str, Any]]) -> Dict[str, Dict[str, float]]:
    """The emotional charge her memory of each question holds now (it fades and is re-coloured as she recalls it)."""
    ids = [g["memory_node_id"] for g in goals if g.get("memory_node_id")]
    out = {}
    for k in range(0, len(ids), 500):
        chunk = ids[k:k + 500]
        for r in _rows(mind_db, f"SELECT node_id, charge FROM nodes WHERE node_id IN ({','.join('?' * len(chunk))})",
                       chunk):
            charge = {c: round(float(v), 3) for c, v in _json(r["charge"]).items() if isinstance(v, (int, float)) and v}
            if charge:
                out[r["node_id"]] = charge
    return out


def build(explorer_db: str, traces_db: str, mind_db: str, chain_limit: int = 40, cfg=None,
          now: Optional[float] = None) -> Dict[str, Any]:
    from explorer.config import DEFAULT
    goals = _rows(explorer_db, "SELECT goal_id, question, why, status, priority, parent_id, source, created_at, "
                               "touched_at, attempts, finding, lesson, memory_node_id, task_id, task_brief, handed_at, "
                               "known, aspiration "
                               "FROM goals ORDER BY created_at")
    _, drives = drive.drives({g["goal_id"]: g["parent_id"] for g in goals},
                             _rows(explorer_db, "SELECT ts, outcome, goal_id FROM cycles WHERE goal_id IS NOT NULL"),
                             cfg or DEFAULT, now or time.time())
    feelings = _feelings(mind_db, goals)
    by_id = {g["goal_id"]: g for g in goals}
    by_question = {g["question"].strip(): g["goal_id"] for g in goals}
    tries: Dict[str, List[Dict[str, Any]]] = {}
    for t in _rows(explorer_db, "SELECT goal_id, ts, method, arg, answered, note FROM tries ORDER BY ts, try_id"):
        tries.setdefault(t["goal_id"], []).append({"at": t["ts"], "method": t["method"], "arg": (t["arg"] or "")[:STEP_CHARS],
                                                   "answered": t["answered"], "note": (t["note"] or "")[:STEP_CHARS]})
    nodes: List[Dict[str, Any]] = []

    for g in goals:
        parent = g["parent_id"] if g["parent_id"] in by_id else None
        if not parent:                                    # a top-level question hangs under what set it off
            parent = f"spark-{g['goal_id']}"
            nodes.append({"id": parent, "parent": None, "type": "spark", "label": g["why"] or "her own thinking",
                          "detail": g["source"] or "", "at": g["created_at"]})
        nodes.append({"id": g["goal_id"], "parent": parent, "type": "question", "status": g["status"],
                      "label": g["question"], "at": g["created_at"], "touched": g["touched_at"],
                      "priority": g["priority"], "attempts": g["attempts"], "why": g["why"],
                      "aspiration": g.get("aspiration") or "", "drive": drives.get(g["goal_id"]),
                      "tries": tries.get(g["goal_id"], [])})
        feeling = feelings.get(g.get("memory_node_id") or "")
        if g["status"] == "done":
            nodes.append({"id": f"outcome-{g['goal_id']}", "parent": g["goal_id"], "type": "finding",
                          "label": ("already knew this: " if g.get("known") else "") + (g["finding"] or "answered"),
                          "detail": g["lesson"] or "", "at": g["touched_at"], "task_id": g["task_id"],
                          "known": bool(g.get("known")), "feeling": feeling})
        elif g["status"] == "parked":
            nodes.append({"id": f"outcome-{g['goal_id']}", "parent": g["goal_id"], "type": "dead_end",
                          "label": g["finding"] or "found no answer", "detail": g["lesson"] or "",
                          "at": g["touched_at"], "task_id": g["task_id"], "feeling": feeling})
        elif g["status"] == "waiting":
            nodes.append({"id": f"outcome-{g['goal_id']}", "parent": g["goal_id"], "type": "waiting",
                          "label": f"asked a helper to: {g['task_brief'] or ''}", "at": g["handed_at"],
                          "task_id": g["task_id"]})

    wandering = False
    for ch in _chains(traces_db, chain_limit):
        gid = ch["goal_id"].split("-", 1)[1] if ch["goal_id"].startswith(("question-", "finding-")) else ""
        gid = gid if gid in by_id else by_question.get(ch["topic"].strip(), "")
        if not gid:
            wandering = True
        nodes.append({"id": f"chain-{ch['chain_id']}", "parent": gid or WANDERING, "type": "chain",
                      "label": ch["topic"] or ch["theme"], "theme": ch["theme"], "at": ch["at"],
                      "ended": ch["ended"], "steps": ch["steps"]})
    if wandering:
        nodes.append({"id": WANDERING, "parent": None, "type": "spark", "label": "wandering thoughts",
                      "detail": "idle trains of thought about her goals and the feeds, not one of her questions"})
    return {"nodes": nodes, "links": _revisions(mind_db, goals)}
