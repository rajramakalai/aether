"""
Aether's briefs for her workhorse, written from her own memories, what she already tried, and how her past
delegations turned out. Falls back to a plain template brief whenever no model answers, and always stays under the
API's 8000-character cap without cutting mid-sentence.
"""
import re
import time
from typing import Any, Callable, Dict, List, Optional

import numpy as np

from explorer import methods
from mind.stream import rough_age

TARGET_CHARS = 7000
HARD_MAX_CHARS = 7950

HONESTY_RULES = (
    "Report only what your tool outputs actually show. Never claim a command, test, or result that no tool output "
    "shows. If you could not verify or find something, say so plainly and explain what got in the way."
)

DELIVERABLE_NOTES = {
    "find_out": (
        "Return a clear answer backed by real tool outputs (URLs read, search results, or command outputs). "
        "Done means the question is answered from verifiable outputs, or you state plainly why it could not be."
    ),
    "experiment": (
        "Run the experiment in your E2B sandbox and report the exact commands, raw measurements/outputs, and what "
        "they mean. Done means real sandbox output backing the result, or the exact error that stopped it."
    ),
    "build_tool": (
        "Build one Python file defining `def run(query: str, keys: dict) -> str`, with module-level `USES`, "
        "`DOMAINS`, and `PACKAGES` lists, at least one real test input, and verified by an ok `sandbox_shell` run "
        "after your last write of the file. Return the deliverable object "
        "`{name, what, code, tests, packages, uses, domains, runs_per_day, cost}` in `finish`. "
        "I will test your code myself in fresh sandboxes before installing or proposing it."
    ),
}

_SYSTEM = (
    "You are Aether, writing a clear, practical brief in the first person to your subordinate workhorse agent "
    "(\"I need you to ...\"). Ground everything in the memories, prior attempts, and past delegations given below; "
    "never invent facts, URLs, or past outcomes."
)


def _default_llm(prompt: str) -> Optional[str]:
    from core.omniroute_client import call_llm_gateway
    res = call_llm_gateway(
        [{"role": "system", "content": _SYSTEM}, {"role": "user", "content": prompt}],
        temperature=0.3, max_tokens=2000, timeout=45.0, role="explorer",
    )
    return (res.get("content") or "").strip() if res and res.get("success") else None


def _truncate_sentence(text: str, limit: int = HARD_MAX_CHARS) -> str:
    text = (text or "").strip()
    if len(text) <= limit:
        return text
    window = text[:limit]
    # Prefer cutting at the end of a sentence or paragraph in the last third of the window.
    matches = list(re.finditer(r"[.!?](?:\s|$)|\n\n", window))
    cut = matches[-1].end() if matches and matches[-1].end() >= limit // 2 else None
    if cut is None:
        cut = window.rfind("\n")
        if cut < limit // 2:
            cut = window.rfind(" ")
        if cut < limit // 2:
            cut = limit
    return window[:cut].rstrip()


def _gather_memories(tree, query: str, now: float, k: int = 6, audience: Optional[str] = None) -> List[str]:
    """audience: a guest ("g:<id>"): only memories of what that guest said (heard_from) go into their brief."""
    if tree is None or not query:
        return []
    try:
        emb = getattr(tree, "embedder", None)
        if emb is None:
            return []
        vec = np.asarray(emb.embed([query])[0], dtype=np.float32)
        ids, sims = tree.similarities(vec)
        if not len(sims):
            return []
        out = []
        order = np.argsort(-sims) if audience else np.argsort(-sims)[:k]
        for idx in order:
            if len(out) >= k:
                break
            node = tree.get(ids[int(idx)])
            if not node:
                continue
            if audience and node.get("heard_from") != audience:
                continue
            age = rough_age(node.get("created_at") or now, now)
            line = f"- ({age}) {node.get('text') or ''}"
            if node.get("lesson"):
                line += f" — lesson: {node['lesson']}"
            out.append(line[:420])
        return out
    except Exception:
        return []


def _gather_goal_tries(ledger, goal: Optional[Dict[str, Any]]) -> List[str]:
    if ledger is None or not goal or not goal.get("goal_id"):
        return []
    try:
        tries = ledger.tries_of(goal["goal_id"])
    except Exception:
        return []
    out = []
    for t in tries[-8:]:
        status = "answered" if t.get("answered") else ("waiting" if t.get("answered") is None else "no answer")
        note = f" ({str(t['note'])[:140]})" if t.get("note") else ""
        arg = f' with "{str(t["arg"])[:100]}"' if t.get("arg") else ""
        out.append(f"- {t.get('method', '?')}{arg}: {status}{note}")
    return out


def _gather_past_delegations(ledger, now: float, limit: int = 8) -> List[str]:
    if ledger is None:
        return []
    items = []
    try:
        if hasattr(ledger, "recent_tries"):
            for t in ledger.recent_tries("helper", limit=limit):
                status = "answered" if t.get("answered") else ("waiting" if t.get("answered") is None else "no answer")
                detail = (t.get("note") or t.get("finding") or "")[:160]
                q = (t.get("question") or t.get("arg") or "")[:120]
                items.append((t.get("ts") or 0.0,
                              f"- ({rough_age(t.get('ts') or now, now)}) find_out \"{q}\": {status}"
                              + (f" — {detail}" if detail else "")))
    except Exception:
        pass
    try:
        for p in ledger.proposals():
            spec = p.get("spec") or {}
            if not spec.get("task_id"):
                continue
            ts = p.get("created_at") or 0.0
            note = (p.get("note") or "")[:160]
            items.append((ts, f"- ({rough_age(ts, now)}) build_tool {p.get('name', '?')} ({p.get('status', '?')}): "
                              f"{(p.get('need') or '')[:120]}" + (f" — {note}" if note else "")))
    except Exception:
        pass
    items.sort(key=lambda x: x[0], reverse=True)
    return [line for _, line in items[:limit]]


def _template_brief(kind: str, ask: str, goal: Optional[Dict[str, Any]],
                    memories: List[str], tries: List[str], delegations: List[str]) -> str:
    parts = [ask.strip()]
    if goal and goal.get("question") and goal["question"].strip() not in ask:
        parts.append(f"Question this is for: {goal['question'].strip()}")
    if goal and goal.get("why"):
        parts.append(f"Why it matters: {goal['why'].strip()}")
    if memories:
        parts.append("What I already remember that bears on this:\n" + "\n".join(memories))
    if tries:
        parts.append("What I already tried for this goal:\n" + "\n".join(tries))
    if delegations:
        parts.append("How recent workhorse tasks went:\n" + "\n".join(delegations))
    parts.append(f"Environment & honesty:\n{methods.HELPER_SCOPE}\n{HONESTY_RULES}")
    parts.append(f"What to deliver ({kind}):\n{DELIVERABLE_NOTES.get(kind, DELIVERABLE_NOTES['find_out'])}")
    parts.append("If anything material is unclear or missing from this brief, ask me with ask_aether rather than guessing.")
    return _truncate_sentence("\n\n".join(parts), HARD_MAX_CHARS)


def write_brief(kind: str, ask: str, *, tree=None, ledger=None, llm_json_or_text: Optional[Callable] = None,
                goal: Optional[Dict[str, Any]] = None, now: Optional[float] = None,
                audience: Optional[str] = None) -> str:
    """Writes a first-person brief for Aether's workhorse from her memories, prior tries and delegation record.
    audience: the guest it is for; their brief holds only what they said, and none of her other hand-offs."""
    now = time.time() if now is None else now
    kind = kind if kind in DELIVERABLE_NOTES else "find_out"
    ask = str(ask or "").strip()
    search_query = f"{goal['question']} {ask}".strip() if goal and goal.get("question") else ask

    memories = _gather_memories(tree, search_query, now, k=6, audience=audience)
    tries = _gather_goal_tries(ledger, goal)
    delegations = [] if audience else _gather_past_delegations(ledger, now, limit=8)

    fallback = _template_brief(kind, ask, goal, memories, tries, delegations)
    caller = llm_json_or_text if llm_json_or_text is not None else _default_llm

    prompt = (
        f"You are briefing your workhorse agent on a `{kind}` task.\n"
        f"What you want done: {ask}\n"
        + (f"Underlying question: {goal['question']}\n" if goal and goal.get("question") else "")
        + (f"Why it matters: {goal['why']}\n" if goal and goal.get("why") else "")
        + "\nYour related memories:\n" + ("\n".join(memories) if memories else "- none")
        + "\n\nWhat you already tried for this goal:\n" + ("\n".join(tries) if tries else "- nothing yet")
        + "\n\nYour recent past delegations (what worked and what did not):\n"
        + ("\n".join(delegations) if delegations else "- none yet")
        + f"\n\nConstraints:\n{methods.HELPER_SCOPE}\n{HONESTY_RULES}\n"
        + f"\nDeliverable and done criteria ({kind}):\n{DELIVERABLE_NOTES[kind]}\n\n"
        "Write the brief in the first person directly to your workhorse (\"I need you to ...\"). Cover:\n"
        "1. The goal and why it matters to you.\n"
        "2. What you already know and from where (only from the memories above).\n"
        "3. What failed before and why (so it does not repeat dead ends).\n"
        "4. Suggested first steps.\n"
        "5. What to return and how you will check it.\n"
        "6. When to ask you with ask_aether.\n"
        "Your workhorse cannot see your memories, notes or what you read: never point to \"my notes\", \"the earlier "
        "video\" or past work without saying what in it matters (and its link, if you have one).\n"
        f"Keep it concise and concrete, at most {TARGET_CHARS} characters. Plain text only."
    )

    text = ""
    try:
        res = caller(prompt)
        if isinstance(res, dict):
            text = str(res.get("brief") or res.get("text") or "").strip()
        elif isinstance(res, str):
            text = res.strip()
    except Exception:
        text = ""

    if not text:
        return fallback
    if len(text) > TARGET_CHARS:
        text = _truncate_sentence(text, HARD_MAX_CHARS)
    return _truncate_sentence(text, HARD_MAX_CHARS)
