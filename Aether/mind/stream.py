"""
Thought stream: the forebrain loop driven by the hindbrain.

Each step: the previous thought (or an outside percept) resonates with memory;
survivors of the validator and the felt state are handed to the thinker as ambient
context; the new thought is embedded and fed back in as the next percept.
Progress is read from embedding geometry, not from an extra model call:
a thought that nearly repeats a recent one is circular, otherwise it is deepening.
"""
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

import numpy as np

from core.state_of_mind import StateOfMindEngine
from mind.readout import read_state
from mind.resonance import Intrusion, Resonance
from mind.validator import MemoryValidator

Thinker = Callable[[str], str]

DOPAMINE_START = 0.94
DOPAMINE_DEEPENING = -0.04
DOPAMINE_CIRCULAR = -0.25
SETTLE_BELOW = 0.26
CIRCULAR_COSINE = 0.90
RECENT_WINDOW = 5


@dataclass
class Step:
    percept: str
    thought: str
    progress: str                      # DEEPENING | CIRCULAR
    novelty: float
    dopamine: float
    surfaced: List[str] = field(default_factory=list)
    felt: List[str] = field(default_factory=list)


def rough_age(ts: Optional[float], now: Optional[float] = None) -> str:
    """How long ago, the way a person remembers it: exact for recent things, vaguer the older they are.
    Within the year the month is named too ("about 4 months ago, around June"), so seasons and deadlines can be placed.
    """
    if not ts:
        return ""
    now = now or time.time()
    days = (now - ts) / 86400
    if days < 0.75:
        return "earlier today"
    if days < 1.75:
        return "yesterday"
    if days < 6:
        return "a few days ago"
    if days < 13:
        return "last week"
    if days < 25:
        return f"about {round(days / 7)} weeks ago"
    if days < 330:
        months = max(1, round(days / 30.4))
        ago = "about a month ago" if months == 1 else f"about {months} months ago"
        return f"{ago}, around {time.strftime('%B', time.localtime(ts))}"
    if days < 540:
        return "about a year ago"
    return f"about {round(days / 365)} years ago"


def as_sentences(parts: List[str]) -> str:
    """Joins pieces of a memory as plain sentences, so it reads as remembered, not as a record."""
    parts = [p.strip() for p in parts if p and p.strip()]
    return " ".join(p if p[-1] in '.?!"\')' else p + "." for p in parts)


def comes_back(when: str, still_in_mind: bool = False) -> str:
    """How a memory starts in her prompt: 'Something comes back to you from a few days ago: '."""
    if still_in_mind:
        return f"Still on your mind, from {when}: " if when else "Still on your mind: "
    return f"Something comes back to you from {when}: " if when else "Something comes back to you: "


OWN_SUMMARY = "This is your own summary from thinking it over, not a fact: "


def _render_node(n: Dict, tree) -> str:
    if n.get("essence"):           # doc 04: a reshaped memory surfaces as its rewritten summary
        bits = [n["essence"]]
        if n["kind"] != "goal" and n.get("lesson"):
            bits.append(f'What you took from it: {n["lesson"]}')
    else:
        bits = [n["text"]]
        if n.get("outcome_text"):
            bits.append(f'It turned out: {n["outcome_text"]}')
        if n.get("lesson"):
            bits.append(f'What you took from it: {n["lesson"]}')
    when = rough_age(n.get("created_at"))
    own = n.get("synthetic") and n.get("essence")      # doc 03: her own summaries are labelled as her reflections
    out = ((f'<surfaced_memory when="{when}"' if when else "<surfaced_memory") + (' own_summary="true">' if own else ">")
           + comes_back(when) + (OWN_SUMMARY if own else "") + as_sentences(bits))
    if n["kind"] == "goal":
        # A goal brings its story with it: dead ends first, so they are not repeated.
        kids = sorted(tree.children(n["node_id"]), key=lambda k: k["outcome_status"] != "FAILURE")
        for k in kids:
            tag = "dead_end" if k["outcome_status"] == "FAILURE" else "worked" if k["outcome_status"] == "SUCCESS" else "tried"
            detail = as_sentences([k["text"], k.get("outcome_text"),
                                   f'What you took from it: {k["lesson"]}' if k.get("lesson") else ""])
            out += f"\n  <{tag}>{detail}</{tag}>"
    return out + "</surfaced_memory>"


def _render_context(intrusions: List[Intrusion], felt: List[Dict], tree) -> str:
    lines = ["<felt_state>" + ", ".join(f'{s["name"]} {s["percentage"]}%' for s in felt) + "</felt_state>"]
    lines += [_render_node(i.node, tree) for i in intrusions]
    return "\n".join(lines)


class ThoughtStream:
    def __init__(self, resonance: Resonance, thinker: Thinker, validator: Optional[MemoryValidator] = None):
        self.resonance = resonance
        self.thinker = thinker
        self.validator = validator or MemoryValidator(None)
        self.states = StateOfMindEngine()
        self.dopamine = DOPAMINE_START
        self._recent: List[np.ndarray] = []

    def felt_state(self, top_k: int = 3) -> List[Dict]:
        return read_state(self.resonance.basin.chemicals, top_k=top_k)

    def step(self, percept: str) -> Step:
        perception = self.resonance.perceive(percept)
        kept = self.validator.filter(percept, perception.intrusions)
        felt = self.felt_state()
        thought = self.thinker(f"{_render_context(kept, felt, self.resonance.tree)}\n<percept>{percept}</percept>")

        vec = self.resonance.tree.embedder.embed([thought])[0]
        nearest = max((float(vec @ r) for r in self._recent), default=0.0)
        circular = nearest >= CIRCULAR_COSINE
        self.dopamine = max(0.15, self.dopamine + (DOPAMINE_CIRCULAR if circular else DOPAMINE_DEEPENING))
        self._recent = (self._recent + [vec])[-RECENT_WINDOW:]
        return Step(percept, thought, "CIRCULAR" if circular else "DEEPENING", round(1.0 - nearest, 3),
                    round(self.dopamine, 3), [i.node["text"] for i in kept], [s["name"] for s in felt])

    def run(self, seed: str, max_steps: int = 5) -> List[Step]:
        """Follows the chain until dopamine settles, a thought goes circular, or max_steps."""
        steps: List[Step] = []
        percept = seed
        for _ in range(max_steps):
            s = self.step(percept)
            steps.append(s)
            if s.progress == "CIRCULAR" or self.dopamine < SETTLE_BELOW:
                break
            percept = s.thought
        return steps
