"""
Memory writer: turns a finished episode of events into distilled memory nodes.

What is stored is the *processed* form (goal, what was done, outcome, lesson), because that is what
resonance should match and what the forebrain should be reminded of. The raw events stay in the
EventLog and every node records the ids it came from (`source_ref`). Exact phrases that matter (names,
numbers, decisions) are kept verbatim as `quotes`, but only if they really occur in the source text:
the distiller may not invent a "verbatim" quote.

If no model can distil the episode, nothing is written (the events stay pending and are retried).
"""
import json
import re
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

from pydantic import BaseModel, Field, ValidationError

from mind.events import Event, EventLog, EventType
from mind.memory_tree import MemoryTree

LLM = Callable[[str], str]
# Events worth distilling. Surfaced memories and feelings are the mind's own recall, not new experience.
EPISODE_TYPES = {EventType.USER_SPEECH, EventType.USER_TEXT, EventType.USER_ACTION, EventType.PERCEPT,
                 EventType.SPEECH, EventType.THOUGHT, EventType.TOOL_CALL, EventType.TOOL_RESULT}
MAX_TEXT = 600


class ActionNote(BaseModel):
    action: str
    status: str = "PENDING"
    outcome: str = ""
    lesson: str = ""


class DistilledEpisode(BaseModel):
    worth_keeping: bool = False
    goal: str = ""
    actions: List[ActionNote] = Field(default_factory=list)
    lesson: str = ""
    quotes: List[str] = Field(default_factory=list)


@dataclass
class WriteResult:
    status: str                       # written | skipped | failed
    goal_id: Optional[str] = None
    node_ids: List[str] = field(default_factory=list)
    quotes: List[str] = field(default_factory=list)
    reason: str = ""


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def _json_object(text: str) -> Optional[dict]:
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        return None


def render_for_distiller(events: List[Event]) -> str:
    from core.omniroute_client import looks_like_reasoning
    who = {EventType.USER_SPEECH: "Master said", EventType.USER_TEXT: "Master typed", EventType.USER_ACTION: "Master did",
           EventType.PERCEPT: "Observed", EventType.SPEECH: "I said", EventType.THOUGHT: "I thought",
           EventType.TOOL_CALL: "I ran", EventType.TOOL_RESULT: "Result"}
    # A model's reasoning stored as her words is never distilled (events 7172 and 7177, 2026-12-10).
    return "\n".join(f"- {_speaker(e, who)}: {_norm(e.text)[:MAX_TEXT]}" for e in events
                     if e.type in who and not looks_like_reasoning(e.text))


TEST_AGENT_MARKS = (("(Claude)", "Claude"), ("(Antigravity", "Antigravity"))
CLAUDE_MARK = "(Claude)"


def _speaker(e: Event, who: dict) -> str:
    """Distinguish recognized guests/unknown voices and testing agents from Master."""
    if e.type in (EventType.USER_SPEECH, EventType.USER_TEXT, EventType.PERCEPT):
        spk = e.meta.get("speaker") if isinstance(e.meta, dict) else None
        if spk and str(spk).strip().lower() not in ("master", "master (owner)"):
            return f"{str(spk).strip()} (not Master) said"
    if e.type in (EventType.USER_SPEECH, EventType.USER_TEXT):
        norm = _norm(e.text)
        for mark, agent in TEST_AGENT_MARKS:
            if norm.startswith(mark):
                return f"{agent} (an AI testing me, not Master) typed"
    return who[e.type]


class MemoryWriter:
    def __init__(self, tree: MemoryTree, llm: Optional[LLM]):
        self.tree, self.llm = tree, llm
        self.llm_calls = 0
        self.last_failure = ""

    # ---- distillation ----------------------------------------------------------------
    def distill(self, events: List[Event], hint: str = "") -> Optional[DistilledEpisode]:
        """Returns the distilled episode, or None when the model failed (distinct from 'not worth keeping')."""
        if self.llm is None:
            self.last_failure = "no model configured"
            return None
        prompt = (
            "You are the memory consolidation of a mind. Below is an episode that just ended. Decide whether it is "
            "worth remembering and, if so, distil it. Do not invent anything that is not in the episode. "
            "Greetings and pleasantries on their own are not worth keeping, but anything Master says about himself, "
            "his work, his plans, his family or the people he mentions, what he likes or dislikes, and anything he "
            "decided, corrected or answered IS worth keeping. If someone says they are not Master, write what they "
            "said under their name, not as Master's words. "
            "Every attempt that did not work MUST be listed as a FAILURE action with why it failed: "
            "dead ends are the most valuable thing to remember, because they stop the same mistake being repeated.\n\n"
            f"Episode:\n{render_for_distiller(events)}\n\n"
            + (f"Known outcome: {hint}\n\n" if hint else "")
            + 'Answer with JSON only:\n'
            '{"worth_keeping": true|false,\n'
            ' "goal": "what was being worked on or discussed, one short sentence",\n'
            ' "actions": [{"action": "what was tried or done", "status": "SUCCESS|FAILURE|PENDING", '
            '"outcome": "what happened", "lesson": "what to remember from it"}],\n'
            ' "lesson": "the one thing to remember about the whole goal",\n'
            ' "quotes": ["exact words from Master worth keeping verbatim: names, numbers, decisions, commitments, '
            'corrections, answers to my questions, and what he says about himself or people he knows"]}'
        )
        try:
            self.llm_calls += 1
            raw = self.llm(prompt)
            obj = _json_object(raw)
            if obj is None:
                self.last_failure = f"reply was not JSON: {raw[:120]!r}"
                return None
            return DistilledEpisode(**obj)
        except Exception as exc:
            self.last_failure = f"{type(exc).__name__}: {str(exc)[:160]}"
            return None

    @staticmethod
    def _verified_quotes(quotes: List[str], events: List[Event]) -> List[str]:
        """Keep only quotes that occur verbatim (whitespace-insensitive) in the source events."""
        haystack = [_norm(e.text) for e in events]
        out = []
        for q in quotes:
            nq = _norm(q)
            if 3 <= len(nq) <= 200 and any(nq in h for h in haystack) and nq not in out:
                out.append(nq)
        return out[:6]

    # ---- writing -----------------------------------------------------------------------
    def write(self, events: List[Event], charge: Dict[str, float], hint: str = "") -> WriteResult:
        ep = self.distill(events, hint)
        if ep is None:
            return WriteResult("failed", reason="no model could distil the episode")
        goal = _norm(ep.goal)[:200]
        if not ep.worth_keeping or not goal:
            return WriteResult("skipped", reason="not worth keeping")
        ids = [e.id for e in events if e.id is not None]
        quotes = self._verified_quotes(ep.quotes, events)
        at = events[0].ts           # when it happened: a backlog distilled days later is not "just now"
        heard_from = None
        for ev in events:
            p = ev.meta.get("person")
            if p and p != "master":
                heard_from = p
                break
        goal_id, _ = self.tree.add_goal(goal, charge=charge, source_ref=ids, quotes=quotes, at=at,
                                        heard_from=heard_from)
        node_ids = []
        for a in ep.actions[:6]:
            status = a.status.upper() if a.status.upper() in ("SUCCESS", "FAILURE", "PENDING") else "PENDING"
            if not _norm(a.action):
                continue
            node_ids.append(self.tree.add_action(goal_id, _norm(a.action)[:200], status, _norm(a.outcome)[:300],
                                                 _norm(a.lesson)[:300], charge=charge, source_ref=ids, at=at,
                                                 heard_from=heard_from))
        if _norm(ep.lesson):
            self.tree.resolve_goal(goal_id, _norm(ep.lesson)[:300])
        return WriteResult("written", goal_id, node_ids, quotes)
