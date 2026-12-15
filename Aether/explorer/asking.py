"""
Putting things to Master in conversation. What she wants to put to him (proposals and missing abilities from her
plans, explorer.Explorer.plan) is given to her while they talk; she may bring one up when the talk allows and marks
it in her reply. His next reply is read for an answer, and a real answer is recorded like one given in the cockpit
(explorer.aspirations.answer_move): on the move and in her memory.
"""
import re
import time
from html import escape
from typing import Any, Callable, Dict, List, Optional, Tuple

from explorer.config import DEFAULT, ExplorerConfig
from explorer.ledger import GoalLedger

RAISE_AGAIN_H = 24.0      # a move she brought up and he did not answer can come up again after this
ANSWER_WITHIN_S = 1800    # his reply counts as an answer only this soon after she asked
MARK = re.compile(r"\s*\[\[ask:(\d+)\]\]\s*")

HOW_TO_ASK = ("These came out of your own plans and wait for Master's answer. When the talk allows (he is not "
              "busy and did not ask about something else), you may bring up one of them, in your own words and "
              "briefly; never more than one at a time. Explain it plainly, as your write-up does, so he need not look "
              "anything up, say what you would do, and tell him it is written up in full on his For you page. When "
              "you do, end your reply with [[ask:ID]] using its id.")


STALE_MOVE_DAYS = 21.0    # older moves (e.g. suspended projects) sort behind fresher moves when conversing
_TOPIC_STOP = {"the", "and", "for", "with", "that", "this", "what", "about", "have", "you", "your", "are",
               "from", "can", "could", "would", "should", "how", "why", "master", "aether", "just", "some", "check", "support", "please", "want", "need", "know", "tell"}



# ---- Independence gate (owner directive 2026-12-11: be as independent as possible without depending on Master) -----
_OWN_CODE_RE = re.compile(
    r"(?:\bmind/[a-z0-9_]+\.py\b|\bexplorer/[a-z0-9_]+\.py\b|\bcore/[a-z0-9_]+\.py\b"
    r"|\b_substep\b|\bstep_time\b|\b_with_closest_match\b|\bdopamine_start\b"
    r"|\bfatigue\s+decay\b|\bmy own code\b|\bmy code readings\b|\bmy code interpretations\b)",
    re.I,
)
_MASTER_ONLY_RE = re.compile(
    r"\b(?:broker|money|budget|billing|paid|subscription|cost\s+cap|purchase|credit\s+card"
    r"|api\s+key|token|password|credential|private\s+account|sign\s+up|hardware|disk\s+for\s+a\s+windows"
    r"|offline\s+fallback|macos|personal|family\s+preference)\b",
    re.I,
)
_SANDBOX_ABILITY_RE = re.compile(
    r"(?:\bsandbox(?:ing)?\b|\bisolated\s+code[- ]execution\b|\bcontainerized\s+subprocess\b"
    r"|\bexecute\s+(?:untrusted\s+)?(?:python|typescript|node|code)\b"
    r"|\brun\s+(?:the\s+)?\w+\s+binary\b)",
    re.I,
)
_WORKSHOP_SELF_RE = re.compile(
    r"(?:\bi will build a\b.{0,50}\btool\b|\bidentifying my own capability gaps\b)",
    re.I,
)
_PUBLIC_FETCH_RE = re.compile(
    r"(?:\bnautilustrader\b|\bspan\s+(?:parameter\s+file\s+)?specification\s+pdf|\bnse\s+(?:clearing\s+)?span\b"
    r"|\brust\s+trait\s+definitions\b|\bsearch\s+the\s+relevant\s+repository|\bgithub\s+repo)",
    re.I,
)


def check_independence(
    move: Dict[str, Any],
    *,
    has_workhorse: bool = True,
    own_code_off: bool = True,
) -> Optional[Tuple[str, str]]:
    """Checks whether Aether should NOT burden Master with this for_master move.
    Returns (disposition, reason) where disposition is 'self_retired' | 'handled_self' | 'hand_to_workhorse',
    or None when it genuinely belongs to Master (his money, accounts/keys, hardware, life, or policy)."""
    text = f"{move.get('text') or ''} {move.get('why') or ''}".strip()
    kind = str(move.get("kind") or "")
    asp = str(move.get("aspiration") or "")

    # 1. Never study or propose edits to her own code (Master's 2026-11-23 standing order).
    if own_code_off and _OWN_CODE_RE.search(text):
        return ("self_retired", "about her own code, which Master asked her not to study or edit")
    if own_code_off and asp == "self" and re.search(r"\b(?:constant|shared configuration|exponential decay|resonance)\b", text, re.I):
        return ("self_retired", "about her own internal code, which she must not study or edit")

    # Safeguard: never auto-retire genuine Master-only asks (money, broker, credentials, hardware, personal life).
    if _MASTER_ONLY_RE.search(text):
        return None

    # 2. Capabilities she already has via E2B workhorse sandbox or her autonomous tool workshop.
    if has_workhorse and _SANDBOX_ABILITY_RE.search(text):
        return ("handled_self", "already covered by her workhorse E2B cloud sandbox (Python, Node, shell, timeouts)")
    if _WORKSHOP_SELF_RE.search(text):
        return ("handled_self", "already covered by her autonomous tool workshop (build_tool / workshop)")

    # 3. Public repos, docs, or PDF specs her workhorse can fetch/clone without Master.
    if has_workhorse and kind in ("missing", "proposal") and _PUBLIC_FETCH_RE.search(text):
        return ("hand_to_workhorse", "public repo or spec documents can be fetched/cloned directly by her workhorse")

    return None


def triage_for_master(
    ledger: GoalLedger,
    *,
    has_workhorse: bool = True,
    own_code_off: bool = True,
    now: Optional[float] = None,
) -> List[Dict[str, Any]]:
    """Evaluates waiting for_master moves against Aether's real abilities and retires any she does not need Master for."""
    now = now or time.time()
    retired = []
    for m in ledger.moves(statuses=("for_master",), limit=200):
        verdict = check_independence(m, has_workhorse=has_workhorse, own_code_off=own_code_off)
        if not verdict:
            continue
        disp, reason = verdict
        updated = ledger.retire_move(m["move_id"], "self_handled", f"{disp}: {reason}", now=now)
        if updated:
            retired.append({"move_id": m["move_id"], "disposition": disp, "reason": reason, "text": m["text"]})
    return retired


def to_raise(
    ledger: GoalLedger,
    now: Optional[float] = None,
    limit: int = 2,
    topic_text: str = "",
    skip_ids: Optional[set] = None,
) -> List[Dict[str, Any]]:
    """Moves waiting for Master that she has not brought up in the last day.
    Without topic_text/skip_ids, returns oldest first (backward compatible).
    During live conversation (topic_text or skip_ids given), skips recently passed-over moves,
    prioritizes moves relevant to the current talk, and prefers fresh (<21d) moves over stale ones."""
    now = now or time.time()
    waiting = ledger.moves(statuses=("for_master",), limit=100)
    fresh = [m for m in waiting if not m.get("raised_at") or now - m["raised_at"] >= RAISE_AGAIN_H * 3600]
    if not fresh:
        return []
    if not topic_text and not skip_ids:
        return sorted(fresh, key=lambda m: m["created_at"])[:limit]

    # Never raise own-code or already-solvable workhorse moves to Master during live talk (owner directive 2026-12-11).
    eligible = [m for m in fresh if check_independence(m) is None]
    if not eligible:
        return []
    pool = [m for m in eligible if not skip_ids or m["move_id"] not in skip_ids]
    if not pool:
        pool = eligible   # every eligible move is on pass-over cooldown: rotate cleanly rather than starving

    words = {w for w in re.findall(r"[a-z0-9][a-z0-9_\-]{2,}", (topic_text or "").lower()) if w not in _TOPIC_STOP}
    stale_cutoff = now - STALE_MOVE_DAYS * 86400.0

    def _key(m: Dict[str, Any]):
        brief = m.get("brief") or {}
        hay = " ".join([
            str(m.get("text") or ""),
            str(m.get("why") or ""),
            str(brief.get("headline") or ""),
            str(brief.get("recommendation") or ""),
        ]).lower()
        hits = sum(1 for w in words if w in hay) if words else 0
        is_stale = 1 if (m.get("created_at") or 0.0) < stale_cutoff else 0
        # Relevant first, then fresh (<21d) ahead of stale, then newest fresh first so recent plans surface.
        return (-hits, is_stale, -(m.get("created_at") or 0.0))

    return sorted(pool, key=_key)[:limit]


def waiting_xml(moves: List[Dict[str, Any]], cfg: ExplorerConfig = DEFAULT) -> str:
    if not moves:
        return ""
    titles = {a["key"]: a["title"] for a in cfg.aspirations}
    lines = [f'  <to_put_to_master id="{m["move_id"]}" kind="{m["kind"]}" for="{escape(titles.get(m["aspiration"], m["aspiration"]))}">'
             + (_brief_text(m["brief"]) if m.get("brief") else
                f'{escape(m["text"])}' + (f' (why: {escape(m["why"])})' if m.get("why") else "")) + "</to_put_to_master>"
             for m in moves]
    return f"<waiting_for_master note='{HOW_TO_ASK}'>\n" + "\n".join(lines) + "\n</waiting_for_master>"


def _brief_text(b: Dict[str, Any]) -> str:
    terms = "; ".join(f"{t['term']}: {t['means']}" for t in b.get("terms") or [])
    return escape(f"{b['headline']} Background: {b['background']}" + (f" Terms: {terms}." if terms else "")
                  + f" You would: {b['recommendation']}")


def take_mark(reply: str, offered: List[Dict[str, Any]]) -> Tuple[str, Optional[int]]:
    """Her reply without the mark, and the move she brought up (only one she was offered counts)."""
    m = MARK.search(reply or "")
    clean = MARK.sub(" ", reply or "").strip()
    if not m or int(m.group(1)) not in {o["move_id"] for o in offered}:
        return clean, None
    return clean, int(m.group(1))


def read_answer(llm_json: Callable[[str], Optional[Dict[str, Any]]], move: Dict[str, Any], asked: str,
                reply: str) -> Optional[Dict[str, str]]:
    """{"decision": accepted|rejected, "note"} when Master's reply answers what she put to him; None otherwise."""
    what = "a proposal" if move["kind"] == "proposal" else "an ability she lacks"
    prompt = (f"Aether put {what} to Master: \"{move['text']}\"\nShe said: \"{asked}\"\nMaster replied: \"{reply}\"\n\n"
              "Did Master answer it? Accepting means he agrees or will do it; rejecting means he declines or says no. "
              "If he talked about something else, asked a question back, or said he would think about it, he did not "
              "answer.\nAnswer with JSON only:\n"
              '{"answered": true or false, "decision": "accepted" or "rejected", "note": "what he said about it, in a '
              'few words, or empty"}')
    res = llm_json(prompt)
    if not res or not res.get("answered") or res.get("decision") not in ("accepted", "rejected"):
        return None
    return {"decision": res["decision"], "note": str(res.get("note") or "").strip()}
