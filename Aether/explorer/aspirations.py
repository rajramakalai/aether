"""
Aether's aspirations (explorer/config.py) and what she has done under each. An aspiration is never finished and
has no percentage: how one is going is what she found out under it, what she is still asking, what a helper is
looking into for her, and her own latest view of it with the moves she picked (explorer.Explorer.plan).
"""
from typing import Any, Dict, List, Optional

import numpy as np

from explorer.config import DEFAULT, ExplorerConfig, calibrated
from explorer.ledger import DONE, OPEN, PARKED, WAITING, GoalLedger

NONE = ""      # a question that serves none of them: plain curiosity


class Filing:
    """Files questions under the aspiration whose topics they are closest to."""

    def __init__(self, embedder, cfg: ExplorerConfig = DEFAULT):
        self.cfg = calibrated(cfg, embedder)
        topics = [(a["key"], t) for a in self.cfg.aspirations for t in a["topics"]]
        self.keys = [k for k, _ in topics]
        self.vecs = embedder.embed([t for _, t in topics])
        self.embedder = embedder

    def aspiration_of(self, vec: np.ndarray) -> str:
        sims = self.vecs @ np.asarray(vec, dtype=np.float32)
        i = int(np.argmax(sims))
        return self.keys[i] if sims[i] >= self.cfg.connected_low else NONE

    def file_all(self, ledger: GoalLedger) -> int:
        """Files every question not filed yet. A follow-up serves what the question it came from served."""
        unfiled = sorted(ledger.unfiled(), key=lambda g: g["created_at"])
        for g in unfiled:
            parent = ledger.get(g["parent_id"]) if g.get("parent_id") else None
            if parent and parent.get("aspiration") is not None:
                key = parent["aspiration"]
            else:
                vec = g["embedding"] if ledger.comparable(g) else self.embedder.embed([g["question"]])[0]
                key = self.aspiration_of(vec)
            ledger.file_under(g["goal_id"], key)
        return len(unfiled)


ANSWERS = ("accepted", "rejected")
_PUT = {"proposal": "I proposed to Master: ", "missing": "I told Master I lack the ability: "}


def answer_move(ledger: GoalLedger, tree, move_id: int, decision: str, note: str = "",
                cfg: ExplorerConfig = DEFAULT) -> Optional[Dict[str, Any]]:
    """Master answers a proposal or a missing ability she put to him. The answer goes back on the move (her next plan
    for that aspiration sees it) and into her memory, so it comes back when the subject does.
    Returns the move, or None when there is no such move waiting for him."""
    if decision not in ANSWERS:
        raise ValueError(f"decision must be one of {ANSWERS}")
    move = ledger.answer_move(move_id, decision, note.strip())
    if not move:
        return None
    title = next((a["title"] for a in cfg.aspirations if a["key"] == move["aspiration"]), move["aspiration"])
    accepted = decision == "accepted"
    charge = {"pride": 0.3} if accepted else {"friction": 0.2}
    goal, _ = tree.add_goal(_PUT[move["kind"]] + move["text"], charge=charge, mass=1.0)
    tree.add_action(goal, f"Put it to Master, for: {title}", "SUCCESS" if accepted else "FAILURE",
                    ("He accepted it" if accepted else "He turned it down") + (f": {note.strip()}" if note.strip() else ""),
                    note.strip(), charge=charge)
    if note.strip():
        tree.resolve_goal(goal, note.strip())
    return move


def for_master(ledger: GoalLedger, tree, cfg: ExplorerConfig = DEFAULT,
               statuses=("for_master", "accepted", "rejected"), limit: int = 50) -> List[Dict[str, Any]]:
    """What she put to Master, newest first, each with her brief and the findings it rests on (with how she found
    them out, from her memory), for the page where he reads it in full and answers."""
    titles = {a["key"]: a["title"] for a in cfg.aspirations}
    out = []
    for m in ledger.moves(statuses=statuses, limit=limit):
        rests_on = []
        for gid in m["based_on"]:
            g = ledger.get(gid)
            if g:
                node = g.get("memory_node_id")
                rests_on.append({"goal_id": gid, "question": g["question"], "finding": g.get("finding") or "",
                                 "lesson": g.get("lesson") or "", "status": g["status"],
                                 "how": [k["text"] for k in tree.children(node)] if node else []})
        out.append({**m, "aspiration_title": titles.get(m["aspiration"], m["aspiration"]), "rests_on": rests_on})
    return out


def overview(ledger: GoalLedger, cfg: ExplorerConfig = DEFAULT, per: int = 3) -> List[Dict[str, Any]]:
    """Each aspiration with what she found out, is asking and is waiting on under it (newest first), and the
    questions that serve none of them last."""
    goals = sorted(ledger.goals((OPEN, DONE, PARKED, WAITING), limit=1000), key=lambda g: -g["touched_at"])
    strip = lambda g: {k: g.get(k) for k in ("goal_id", "question", "why", "finding", "lesson", "touched_at", "status")}
    groups = [dict(key=a["key"], title=a["title"], why=a["why"], topics=a["topics"]) for a in cfg.aspirations]
    groups.append(dict(key=NONE, title="Plain curiosity", why="Questions that serve none of the above.", topics=[]))
    out = []
    for grp in groups:
        under = [g for g in goals if (g.get("aspiration") or NONE) == grp["key"]]
        by = {s: [g for g in under if g["status"] == s] for s in (DONE, OPEN, PARKED, WAITING)}
        if grp["key"] == NONE and not under:
            continue
        plan = ledger.latest_plan(grp["key"]) if grp["key"] != NONE else None
        out.append({**grp, "found": len(by[DONE]), "asking": len(by[OPEN]), "dead_ends": len(by[PARKED]),
                    "waiting": len(by[WAITING]), "findings": [strip(g) for g in by[DONE][:per]],
                    "questions": [strip(g) for g in by[OPEN][:per]], "waiting_on": [strip(g) for g in by[WAITING][:per]],
                    # her own view of it and the moves she picked; those for Master wait for his answer
                    "plan": {"at": plan["ts"], "knows": plan["knows"], "unknown": plan["unknown"]} if plan else None,
                    "moves": ledger.moves(grp["key"], limit=per * 2) if plan else [],
                    "for_master": ledger.moves(grp["key"], ("for_master",), limit=20) if plan else []})
    return out
