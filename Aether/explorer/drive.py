"""
How much drive each of her lines of thought has left: the explorer follows priority x drive, and the curiosity tree
shows it. One place, so both always agree.

A line is a question and the questions it grew from. Every dead end in a row since the line's last finding (a finding
she already knew counts as none) leaves drive_kept_per_dead_end of its drive; they wear off one at a time, one every
recover_h_per_dead_end hours, so a line that failed twice comes back within hours and one that failed twenty times
rests for days. A finding restores it.
"""
import math
from typing import Any, Dict, Iterable, List, Optional, Tuple

SETTLED = ("finding", "known", "dead_end")


def lines(parent: Dict[str, Optional[str]]) -> Dict[str, List[str]]:
    """Each question's line of thought: it and the questions it grew from, nearest first."""
    out = {}
    for gid in parent:
        line, seen = [gid], {gid}
        while parent.get(line[-1]) in parent and parent[line[-1]] not in seen:
            line.append(parent[line[-1]])
            seen.add(line[-1])
        out[gid] = line
    return out


def drives(parent: Dict[str, Optional[str]], cycles: Iterable[Dict[str, Any]], cfg,
           now: float) -> Tuple[Dict[str, str], Dict[str, Dict[str, Any]]]:
    """(the tree each question is in, the drive of each question's line). `cycles` are her settled cycles
    (ts, outcome, goal_id); a question with none on its line is not listed (full drive)."""
    chains, settled = lines(parent), {}
    for c in cycles:
        if c["outcome"] in SETTLED:
            settled.setdefault(c["goal_id"], []).append(c)
    keep, every = cfg.drive_kept_per_dead_end, cfg.recover_h_per_dead_end * 3600
    to_rest = math.log(cfg.drained_below) / math.log(keep)               # dead ends that drain a line
    drive = {}
    for gid, line in chains.items():
        events = sorted((c for g in line for c in settled.get(g, ())), key=lambda c: -c["ts"])
        if not events:
            continue
        dead_ends = next((k for k, c in enumerate(events) if c["outcome"] == "finding"), len(events))
        worn = max(0.0, dead_ends - (now - events[0]["ts"]) / every)
        drive[gid] = {"dead_ends": dead_ends, "drive": round(keep ** worn, 3),
                      "back_in_h": round(max(0.0, worn - to_rest) * every / 3600, 1)}
    return {g: line[-1] for g, line in chains.items()}, drive
