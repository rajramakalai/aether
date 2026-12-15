"""
Guilt and reshaping memory (design doc 04).

When she finds she was wrong, even after an honest mistake, she feels guilt and the memory is reshaped: the lesson is
stored beside the action, the memory gets a new version, and every earlier version stays in its record
(mind/memory_tree.py: reshape, versions, timeline). The action itself and her exact words are never changed.

Guilt needs evidence. One passing thought is not enough, because she could damage a correct memory. Accepted evidence:
- "master": Master corrected her (his words are the evidence);
- "owner_rule": one of the owner's standing rules, such as "she never lies" (the rule is the evidence);
- "finding": a sourced finding contradicted what she had learned (the explorer marks these; see feel_corrections);
- "overseer": the overseer judged that her thoughts contradict one of her memories, and when she went back over them
  she said herself that she was wrong (both are recorded as the evidence). Assumed enough to correct her own summaries
  only: a lived memory is never reshaped on this alone.

Guilt must end. OWN_ERROR turns part of any anger into contrition, the guilt adds contrition, and once the memory is
corrected the REPAIRED cue turns part of it into pride and equanimity. The rest fades on its own. The lesson stays.

Switch: AETHER_CHAINS_MEMORY=0 turns this off with the rest of docs 03 and 04.
"""
import json
import os
import time
from typing import Any, Dict, List, Optional

from mind.config import DEFAULT
from mind.memory_tree import chains_memory_on

EVIDENCE = ("master", "owner_rule", "finding", "overseer")


def _log(mind, name: str, reason: str, outcome: str = "", **detail: Any) -> None:
    try:
        mind.feelings.log.add("signal", name, reason, outcome, detail)
    except Exception as e:
        print(f"[reshaping] could not log {name}: {e}", flush=True)


def _feel(mind, why: str, refs: List[str]) -> Dict[str, Any]:
    """The guilt itself: OWN_ERROR, then contrition. Returns what moved."""
    basin = mind.basin
    moved: Dict[str, Any] = {}
    with mind._lock:
        if hasattr(basin, "apply_cue"):
            moved["own_error"] = basin.apply_cue("OWN_ERROR")
        before = {k: round(v, 4) for k, v in basin.chemicals.items()}
        if hasattr(basin, "add_charge"):
            basin.add_charge(dict(DEFAULT.chains.guilt), 1.0)
        else:
            basin.inject_impulse(dict(DEFAULT.chains.guilt), weight=1.0)
        moved["guilt"] = {k: round(basin.chemicals[k] - before[k], 4) for k in basin.chemicals
                          if abs(basin.chemicals[k] - before[k]) >= 1e-4}
    _log(mind, "guilt", why, "", moved=moved, refs=refs)
    return moved


def _settle(mind, why: str, refs: List[str]) -> Dict[str, Any]:
    basin = mind.basin
    with mind._lock:
        moved = basin.apply_cue("REPAIRED") if hasattr(basin, "apply_cue") else {}
    _log(mind, "guilt settles", f"corrected, so the guilt eases and the lesson stays: {why}", "", moved=moved, refs=refs)
    return moved


def feel_guilt_and_reshape(mind, changes: List[Dict[str, Any]], *, by: str, evidence: str, why: str,
                           lived: bool = True) -> Dict[str, Any]:
    """She was wrong. `changes` is a list of {"node_id", "lesson"?, "essence"?, "outcome_text"?}: what each memory
    should now say. `by` is the kind of evidence (EVIDENCE) and `evidence` the evidence itself, both kept in each new
    version. `lived=False` limits the change to her own summaries. Returns what was done, or why nothing was."""
    if not chains_memory_on():
        return {"done": False, "why": "switched off (AETHER_CHAINS_MEMORY=0)"}
    if by not in EVIDENCE or not (evidence or "").strip():
        _log(mind, "guilt refused", f"no evidence: by={by!r}; {why}", "nothing reshaped")
        return {"done": False, "why": "guilt needs evidence (Master, an owner rule, a sourced finding or the overseer)"}
    tree = mind.tree
    nodes = []
    for ch in changes:
        node = tree.get(ch["node_id"])
        if node is None:
            return {"done": False, "why": f"no memory {ch['node_id']}"}
        if not lived and not node.get("synthetic"):
            return {"done": False, "why": f"{ch['node_id']} is a lived memory; this evidence may only correct her own "
                                          f"summaries"}
        nodes.append(node)
    refs = [n["node_id"] for n in nodes]
    felt = _feel(mind, why, refs)
    done = []
    for ch in changes:
        v = tree.reshape(ch["node_id"], lesson=ch.get("lesson"), essence=ch.get("essence"),
                         outcome_text=ch.get("outcome_text"), change="reshaped",
                         reason=f"I was wrong: {why}", by=by, evidence=evidence)
        tree.add_timeline(ch["node_id"], "guilt", f"I felt guilty and corrected it: {why}")
        done.append({"node_id": ch["node_id"], "version": v})
    settled = _settle(mind, why, refs)
    return {"done": True, "reshaped": done, "felt": felt, "settled": settled, "at": time.time()}


QUEUE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "pending_guilt.json")


def apply_queued(mind, path: str = QUEUE) -> List[Dict[str, Any]]:
    """Corrections from outside her (Master, or the owner's rules applied by whoever maintains her) wait in a JSON
    list at data/pending_guilt.json: [{"changes": [...], "by": "...", "evidence": "...", "why": "..."}]. Her own
    process applies them through feel_guilt_and_reshape, so the guilt is felt in her live feelings, and moves each
    one with its result to pending_guilt.done.json. Evidence rules are the same as everywhere else."""
    if not chains_memory_on() or not os.path.exists(path):
        return []
    try:
        with open(path, encoding="utf-8") as f:
            items = json.load(f)
    except Exception as e:
        print(f"[reshaping] could not read {path}: {e}", flush=True)
        return []
    done_path = path.replace(".json", ".done.json")
    try:
        with open(done_path, encoding="utf-8") as f:
            done = json.load(f)
    except Exception:
        done = []
    results = []
    for item in items if isinstance(items, list) else []:
        try:
            res = feel_guilt_and_reshape(mind, item.get("changes") or [], by=item.get("by", ""),
                                         evidence=item.get("evidence", ""), why=item.get("why", ""),
                                         lived=item.get("lived", True))
        except Exception as e:
            res = {"done": False, "why": f"{type(e).__name__}: {e}"}
        results.append(res)
        done.append({**item, "result": res, "applied_at": time.time()})
    tmp = done_path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(done, f, indent=1, default=str)
    os.replace(tmp, done_path)
    os.remove(path)
    return results


def feel_corrections(mind, limit: int = 20) -> Optional[Dict[str, Any]]:
    """Lessons a sourced finding corrected (the explorer revised them; the version record already holds the old and
    new lesson) bring guilt once. Several at once are felt as one. Returns what was felt, or None."""
    if not chains_memory_on():
        return None
    rows = mind.tree.unfelt_corrections(limit)
    if not rows:
        return None
    refs = sorted({r["node_id"] for r in rows})
    first = rows[0]
    why = (f"a finding showed {'a lesson' if len(rows) == 1 else f'{len(rows)} lessons'} of mine was wrong, e.g. "
           f"{(first.get('lesson') or '')[:200]}")
    felt = _feel(mind, why, refs)
    for nid in refs:
        mind.tree.add_timeline(nid, "guilt", "I felt guilty: a finding showed this lesson was wrong. It is corrected.")
    mind.tree.mark_felt([r["id"] for r in rows])
    settled = _settle(mind, why, refs)
    return {"refs": refs, "felt": felt, "settled": settled}
