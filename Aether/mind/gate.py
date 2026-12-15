"""
Addressing gate: should Aether speak, stay silent, wait for more, ask, or quietly keep a note? No language model.

Every owner utterance first passes through the social mind (mind/social.py): an answer to Aether's open question, or a
request to talk less or more, is read from example situations (no phrase list) and changes Aether's restraint and
feelings. Then (the first rule that applies wins):
  1. an answer to Aether's question                  -> yes: speak, no: observe (the answer labels the decision log)
  2. push-to-talk / typed input                      -> speak (a memo cue still means note)
  3. a request to talk less                          -> observe, even with Aether's name in it
  4. a complaint about silence / invitation to talk  -> speak
  5. a memo cue ("take a note", "remember to")       -> note
  6. Aether's name used as a vocative ("Aether, ...") -> speak
  7. a voice that is not the owner's                 -> observe (guests need the name or push-to-talk)
  8. a small trained classifier over the utterance's EmbeddingGemma vector plus whether Aether spoke a few seconds
     ago. Restraint raises its speak threshold. Between "sure it is not for me" and that threshold the gate is unsure:
     the first time it waits and listens (the utterance is held open); if the next utterance still leaves it unsure,
     it asks about the closest memory, but only when one is close, restraint is low and the hourly budget allows.

The classifier is a multinomial logistic regression (weights in mind/gate_model.npz, trained by
scripts/train_addressing_gate.py from mind/gate_data.py), so inference is one matrix product on top of the embedding.
"""
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Optional, Tuple

import numpy as np

LABELS = ["speak", "observe", "note"]
MODEL_PATH = Path(__file__).resolve().parent / "gate_model.npz"
RECENT_WINDOW_S = 10.0
QUESTION_REPLY_WINDOW_S = 180.0   # she asked Master something: what he says next, this soon, is his answer
SPEAK_THRESHOLD = 0.60
NOTE_THRESHOLD = 0.60

_VOCATIVE = re.compile(r"^\s*(?:(?:hey|hi|ok|okay|yo)[ ,]+)?(aether|atlas|computer)\b\s*[,!:?.]|\b(aether|atlas)\s*[,!?]\s*$", re.I)
_NAME = re.compile(r"\b(aether|atlas)\b", re.I)


@dataclass
class GateDecision:
    action: str                       # speak | observe | note | wait | ask
    confidence: float
    source: str                       # which rule or the classifier decided
    probs: Optional[Dict[str, float]] = None
    question: Optional[str] = None    # what to ask, when action == "ask"
    settles: Optional[Dict[int, str]] = None    # decision-log id -> label, from an answer to Aether's question
    social: Optional[Dict[str, object]] = None  # restraint and feelings at the time of the decision


FEATURE_VERSION = 2


def relevance(emb: np.ndarray, agent_emb: Optional[np.ndarray]) -> float:
    """Cosine between the utterance and what Aether last said: is this a reply to it, or talk about something else?"""
    if agent_emb is None:
        return 0.0
    d = float(np.linalg.norm(emb) * np.linalg.norm(agent_emb))
    return float(emb @ agent_emb) / d if d else 0.0


def features(emb: np.ndarray, recent: float, text: str, rel: float = 0.0) -> np.ndarray:
    """[embedding, recent * embedding, recent, question mark, Aether's name, log length, recent * relevance to what
    Aether last said]. emb is 1-D."""
    q = 1.0 if text.strip().endswith("?") else 0.0
    name = 1.0 if _NAME.search(text) else 0.0
    ln = float(np.log1p(len(text.split()))) / 3.0
    return np.concatenate([emb, recent * emb, [recent, q, name, ln, recent * rel]]).astype(np.float32)


class AddressingGate:
    def __init__(self, embedder=None, model_path: Path = MODEL_PATH, social=None,
                 memory_hint: Optional[Callable[[np.ndarray], Optional[Tuple[float, str]]]] = None):
        """`memory_hint(vec)` returns (cosine, gist) of the memory closest to an utterance, or None; without it the gate
        never asks."""
        self._embedder = embedder
        self._social = social
        self.memory_hint = memory_hint
        self._path = Path(model_path)
        self._W: Optional[np.ndarray] = None
        self._b: Optional[np.ndarray] = None
        self.meta: Dict[str, str] = {}
        self._load()

    def _load(self) -> None:
        if not self._path.exists():
            return
        z = np.load(self._path, allow_pickle=False)
        self.meta = {k: str(z[k]) for k in z.files if k not in ("W", "b")}
        if int(self.meta.get("feature_version", 1)) != FEATURE_VERSION:
            return                      # trained on other features: stay untrained until scripts/train_addressing_gate.py is rerun
        self._W, self._b = z["W"], z["b"]

    @property
    def trained(self) -> bool:
        return self._W is not None

    @property
    def embedder(self):
        if self._embedder is None:
            from mind.embedder import get_embedder
            self._embedder = get_embedder()
        return self._embedder

    @property
    def social(self):
        if self._social is None:
            from mind.social import SocialMind
            self._social = SocialMind(self.embedder)
        return self._social

    @social.setter
    def social(self, value) -> None:
        self._social = value

    def classify(self, text: str, recent: bool, agent_text: Optional[str] = None,
                 vec: Optional[np.ndarray] = None) -> Dict[str, float]:
        if not self.trained:
            raise RuntimeError("addressing gate has no trained model: run scripts/train_addressing_gate.py")
        use_agent = bool(recent and agent_text and agent_text.strip())
        if vec is None:
            vec = self.embedder.embed([text])[0]
        agent_vec = self.embedder.embed([agent_text])[0] if use_agent else None
        x = features(vec, 1.0 if recent else 0.0, text, relevance(vec, agent_vec))
        z = self._W @ x + self._b
        e = np.exp(z - z.max())
        return dict(zip(LABELS, (e / e.sum()).tolist()))

    def decide(self, text: str, *, is_owner: bool = True, direct: bool = False,
               secs_since_agent_spoke: Optional[float] = None, agent_text: Optional[str] = None) -> GateDecision:
        from core.turn_arbiter import note_cues
        clean = text.strip()
        low = clean.lower()
        is_note = any(re.search(p, low) for p in note_cues())
        vec = self.embedder.embed([clean])[0]
        social = self.social
        heard = social.hear(clean, vec, is_owner)

        def out(action, conf, source, probs=None, **kw) -> GateDecision:
            return GateDecision(action, conf, source, probs, social={**social.snapshot(), "reaction": heard.reaction,
                                                                      "duration": heard.duration}, **kw)

        if heard.answer:
            label = "speak" if heard.answer == "yes" else "observe"
            return out(label, 0.9, f"answer:{heard.answer}", settles={i: label for i in heard.settles})
        if direct:
            return out("note" if is_note else "speak", 0.98, "push_to_talk")
        if heard.directive == "less":
            return out("observe", 0.95, "directive:less")
        if heard.directive == "more":
            return out("speak", 0.9, "directive:more")
        if is_note:
            return out("note", 0.95, "rule:memo_cue")
        if _VOCATIVE.search(clean):
            return out("speak", 0.96, "rule:vocative")
        if not is_owner:
            return out("observe", 0.90, "rule:not_owner")
        asked_him = (agent_text or "").rstrip().endswith("?")
        if asked_him and secs_since_agent_spoke is not None and secs_since_agent_spoke <= QUESTION_REPLY_WINDOW_S:
            return out("speak", 0.85, "rule:answers_her_question")
        recent = secs_since_agent_spoke is not None and secs_since_agent_spoke <= RECENT_WINDOW_S
        threshold = social.speak_threshold(SPEAK_THRESHOLD)
        probs = self.classify(clean, recent, agent_text, vec=vec)
        doubt = social.take_doubt() if probs["speak"] < threshold else None
        source = "classifier"
        if doubt:                         # listened a little longer: judge what was said together
            probs = self.classify(f"{doubt.text} {clean}", recent, agent_text)
            source = "classifier:after_waiting"
        if probs["speak"] >= threshold:
            return out("speak", probs["speak"], source, probs)
        if probs["note"] >= NOTE_THRESHOLD:
            return out("note", probs["note"], source, probs)
        if probs["speak"] >= social.cfg.unsure_low:
            if not doubt:
                social.hold_doubt(clean)
                return out("wait", probs["speak"], "doubt:listening", probs)
            hint = self.memory_hint(vec) if self.memory_hint and social.may_ask() else None
            if hint and hint[0] >= social.cfg.ask_min_resonance:
                question = f"Are you talking about {hint[1]}?"
                social.ask(question, doubt.log_ids, [doubt.text, clean])
                return out("ask", probs["speak"], "doubt:asking", probs, question=question)
        return out("observe", max(probs["observe"], 1.0 - probs["speak"]), source, probs)


_gate: Optional[AddressingGate] = None


def warm_gate(gate: AddressingGate) -> None:
    """Embeds the example phrases now, so Master's first spoken turn does not wait for it."""
    gate.social.reader._prepare()


def get_gate() -> AddressingGate:
    global _gate
    if _gate is None:
        _gate = AddressingGate()
    return _gate
