"""
What is interesting: new to Aether, yet connected to what she cares about.

- relatedness: closest interest, open question or memory. Unrelated means noise;
- familiarity: closest memory in her tree. Related but not quite known is the most interesting (an information
  gap); very close means she already knows it;
- an item that sits near a memory with a lesson may confirm or contradict it, which is the most
  interesting thing of all, so it gets a boost and the lesson travels with it to the investigation;
- release notes and tools come before news and videos (new features first), fresher before older;
- a story she read in the last few days (or a question she explored) rests.
"""
import time
from typing import Any, Dict, List, Optional

import numpy as np

from explorer.config import DEFAULT, ExplorerConfig
from explorer.ledger import DONE, OPEN, PARKED, GoalLedger


def _ramp(x: float, lo: float, hi: float) -> float:
    return float(np.clip((x - lo) / (hi - lo), 0.0, 1.0)) if hi > lo else float(x >= hi)


def _recency(published_at: Optional[float], now: float) -> float:
    if published_at is None:
        return 0.85
    days = (now - published_at) / 86400
    return 1.0 if days <= 7 else 0.85 if days <= 30 else 0.7


def item_text(item: Dict[str, Any]) -> str:
    return f"{item['title']}. {item['body'][:400]}"


def score_items(items: List[Dict[str, Any]], vecs: np.ndarray, tree, ledger: GoalLedger, anchor_vecs: np.ndarray,
                cfg: ExplorerConfig = DEFAULT, now: Optional[float] = None) -> List[Dict[str, Any]]:
    """Adds interest (0..~1.7) and the reasons for it to each item; returns them most interesting first."""
    now = now or time.time()
    recent_since = now - cfg.cooldown_days * 86400
    read_lately = ledger.read_since(recent_since)
    scored = []
    for item, v in zip(items, vecs):
        out = dict(item)
        node_ids, sims = tree.similarities(v)
        fam = float(sims.max()) if len(sims) else 0.0
        conn = float((anchor_vecs @ v).max()) if len(anchor_vecs) else 0.0
        related = max(conn, fam)          # related to what she cares about, or to something she lived through
        out.update(familiarity=round(fam, 3), connection=round(conn, 3), touches_lesson=None, interest=0.0)
        same_story = float((read_lately @ v).max()) if len(read_lately) else 0.0
        recent = ledger.nearest(v, statuses=(OPEN, DONE, PARKED), since=recent_since)
        if fam >= cfg.known_cosine:
            out["why"] = "already known"
        elif same_story >= cfg.cooldown_cosine:
            out["why"] = "the same story as one read lately"
        elif recent and recent[1] >= cfg.cooldown_cosine:
            out["why"] = f"explored recently: {recent[0]['question']}"
        else:
            # Curiosity peaks for what is related yet not quite known (an information gap).
            interest = (_ramp(related, cfg.connected_low, cfg.connected_high)
                        * (1.0 - _ramp(fam, cfg.familiar_from, cfg.known_cosine)))
            interest *= cfg.kind_weight.get(item["kind"], 1.0) * _recency(item.get("published_at"), now)
            # the memory nearest to the item, if it carries a lesson, is what this item may confirm or overturn
            lesson_node = None
            if len(sims) and fam >= cfg.lesson_touch_cosine:
                for j in np.argsort(-sims)[:3]:
                    n = tree.get(node_ids[int(j)])
                    if sims[int(j)] >= cfg.lesson_touch_cosine and n and n.get("lesson"):
                        lesson_node = n
                        break
            if lesson_node:
                interest *= cfg.lesson_touch_boost
                out["touches_lesson"] = {"node_id": lesson_node["node_id"], "text": lesson_node["text"],
                                         "lesson": lesson_node["lesson"], "created_at": lesson_node["created_at"]}
            out["interest"] = round(interest, 3)
            out["why"] = ("new and connected" if interest >= cfg.min_interest else "not connected enough") + \
                         (", touches a lesson" if lesson_node else "")
        scored.append(out)
    return sorted(scored, key=lambda i: i["interest"], reverse=True)
