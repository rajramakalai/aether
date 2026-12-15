from contextlib import nullcontext
"""
Social restraint, doubt and asking: the part of the addressing gate that behaves like a person in the room.

  - Restraint: when the owner asks Aether to talk less ("don't pester me today"), restraint rises and fades back on its
    own; how fast depends on how long the owner meant it (a moment, today, until told). Restraint raises the gate's
    speak threshold and stops clarifying questions. No phrase list: a SocialReader compares the utterance with example
    situations (mind/social_data.py) through the embedder.
  - Feelings: being told to hold back hurts a little. A later complaint about the silence ("why didn't you say
    anything?") eases restraint, and Aether feels irritated if it was only doing what it was asked (the earlier quote is
    put into the experience stream so the forebrain can justify itself), or contrite if it was not.
    The embedder barely tells "you kept quiet" from "he kept quiet", so while Aether is holding back, a line that only
    leans toward a complaint is put to the LLM as one yes/no question; missing a complaint then would leave the owner
    angry and unanswered.
  - Doubt: an utterance the gate is unsure about is held open for the next one (wait and listen). If it is still unsure
    and what was said is close to a memory, Aether may ask about that memory, within a small hourly budget.
  - The answer to a question labels the decisions it settles (mind/decision_log.py), so asking teaches the gate.

  - Speaking up (design doc 06): before she interrupts Master unprompted, restraint must be low, her hourly budget
    unspent, and her learned tendency for a similar moment must allow it. After an interruption that seemed unwelcome
    the tendency for that kind of moment rises; it fades over days, and a welcome interruption in a similar moment
    eases it. Narrow and revisable: it is about a kind of moment (what he was on), never "don't interrupt".

Times are wall-clock (injectable `clock`), not mind tempo: restraint is a promise about the owner's day. State
survives restarts in data/social_state.json; the doubt and the open question do not.
"""
import json
import math
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np

from mind import social_data
from mind.config import DEFAULT, SocialConfig

STATE_PATH = Path(__file__).resolve().parent.parent / "data" / "social_state.json"


class SocialReader:
    """Reads an utterance's social meaning from its closest example situations. One matrix product per question."""

    def __init__(self, embedder, cfg: SocialConfig = DEFAULT.social):
        self.embedder, self.cfg = embedder, cfg
        self._cache: Dict[bool, Dict[str, np.ndarray]] = {}

    def _prepare(self) -> Dict[str, np.ndarray]:
        from core.language_mode import is_tanglish
        ta = is_tanglish()
        if ta not in self._cache:
            groups = {"less": social_data.LESS + (social_data.LESS_TA if ta else []),
                      "more": social_data.MORE + (social_data.MORE_TA if ta else []),
                      "neutral": social_data.NEUTRAL + (social_data.NEUTRAL_TA if ta else []),
                      "unspecified": social_data.DURATION_BASES,
                      "yes": social_data.ANSWER["yes"], "no": social_data.ANSWER["no"],
                      "answer_neutral": social_data.ANSWER_NEUTRAL}
            for name, phrases in social_data.DURATION.items():
                groups[name] = [f"{b} {p}" for b in social_data.DURATION_BASES for p in phrases]
            names, texts = [], []
            for name, phrases in groups.items():
                names += [name] * len(phrases)
                texts += phrases
            vecs = self.embedder.embed(texts)
            self._cache[ta] = {n: vecs[[i for i, m in enumerate(names) if m == n]] for n in groups}
        return self._cache[ta]

    def _score(self, vec: np.ndarray, name: str) -> float:
        sims = np.sort(self._prepare()[name] @ vec)[::-1]
        return float(sims[: self.cfg.top_k].mean())

    def _best(self, vec: np.ndarray, classes: List[str], neutral: Optional[str], margin: float) -> Optional[str]:
        scores = {c: self._score(vec, c) for c in classes}
        best = max(scores, key=scores.get)
        if neutral is not None and scores[best] < self._score(vec, neutral) + margin:
            return None
        return best

    def directive(self, vec: np.ndarray) -> Optional[str]:
        """'less' (talk less), 'more' (talk more / why were you silent) or None."""
        return self._best(vec, ["less", "more"], "neutral", self.cfg.directive_margin)

    def duration(self, vec: np.ndarray) -> str:
        """How long a 'less' request is meant: moment, today, until_told or unspecified."""
        return self._best(vec, ["moment", "today", "until_told", "unspecified"], None, 0.0) or "unspecified"

    def leans_more(self, vec: np.ndarray) -> bool:
        """Closer to a complaint about silence than to anything else, even if not by the margin."""
        more = self._score(vec, "more")
        return more > self._score(vec, "neutral") and more > self._score(vec, "less")

    def answer(self, vec: np.ndarray) -> Optional[str]:
        """'yes' / 'no' to a clarifying question, or None if the utterance is not an answer."""
        return self._best(vec, ["yes", "no"], "answer_neutral", self.cfg.answer_margin)


@dataclass
class Heard:
    directive: Optional[str] = None      # less | more
    duration: Optional[str] = None
    reaction: Optional[str] = None       # hurt | irritated | contrite
    answer: Optional[str] = None         # yes | no, only when a question was open
    settles: List[int] = field(default_factory=list)   # decision-log ids the answer labels
    question: Optional[str] = None       # the question that was answered


@dataclass
class _Pending:
    text: str
    ts: float
    log_ids: List[int] = field(default_factory=list)


class SocialMind:
    def __init__(self, embedder=None, cfg: SocialConfig = DEFAULT.social, path: Optional[Path] = STATE_PATH,
                 clock: Callable[[], float] = time.time,
                 basin: Optional[Callable[[], object]] = None,
                 note: Optional[Callable[[str, str], None]] = None,
                 llm: Optional[Callable[[str], str]] = None):
        """`basin` returns the live Chemistry (or None); `note(kind, text)` writes to the experience stream, with kind
        'feeling', 'heard' (the owner's words) or 'speech' (Aether's); `llm(prompt) -> text` confirms complaints the
        reader is unsure of. All are optional so the gate works without the mind loaded."""
        self.cfg, self.path, self.clock = cfg, (Path(path) if path else None), clock
        self._embedder = embedder
        self._reader: Optional[SocialReader] = None
        self.basin, self.note, self.llm = basin, note, llm
        self._lock = threading.RLock()
        self._r0, self._t0, self._tau = 0.0, clock(), cfg.restraint_tau_s["unspecified"]
        self.directive_quote: Optional[str] = None
        self.directive_ts: Optional[float] = None
        self.ask_times: List[float] = []
        self.interrupt_times: List[float] = []
        self.interrupt_records: List[Dict[str, object]] = []    # doc 06: {context, vec, r0, t0, node_id, unwelcome, welcome}
        self._doubt: Optional[_Pending] = None
        self._question: Optional[_Pending] = None
        self._load()

    # ---- persistence ---------------------------------------------------------------
    def _load(self) -> None:
        if not self.path or not self.path.exists():
            return
        try:
            s = json.loads(self.path.read_text(encoding="utf-8"))
            self._r0, self._t0, self._tau = float(s["r0"]), float(s["t0"]), float(s["tau"])
            self.directive_quote, self.directive_ts = s.get("quote"), s.get("quote_ts")
            self.ask_times = [float(t) for t in s.get("ask_times", [])]
            self.interrupt_times = [float(t) for t in s.get("interrupt_times", [])]
            self.interrupt_records = list(s.get("interrupt_records", []))
        except (OSError, ValueError, KeyError):
            pass                         # a damaged file means a fresh, unrestrained mind

    def _save(self) -> None:
        if not self.path:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps({"r0": self._r0, "t0": self._t0, "tau": self._tau,
                                         "quote": self.directive_quote, "quote_ts": self.directive_ts,
                                         "ask_times": self.ask_times[-20:],
                                         "interrupt_times": self.interrupt_times[-20:],
                                         "interrupt_records": self.interrupt_records[-50:]}), encoding="utf-8")

    def reset(self) -> None:
        with self._lock:
            self._r0, self._t0 = 0.0, self.clock()
            self.directive_quote = self.directive_ts = None
            self.ask_times, self._doubt, self._question = [], None, None
            self._save()

    # ---- reading -------------------------------------------------------------------
    @property
    def reader(self) -> SocialReader:
        if self._reader is None:
            if self._embedder is None:
                from mind.embedder import get_embedder
                self._embedder = get_embedder()
            self._reader = SocialReader(self._embedder, self.cfg)
        return self._reader

    def restraint(self, now: Optional[float] = None) -> float:
        now = self.clock() if now is None else now
        return self._r0 * math.exp(-max(0.0, now - self._t0) / self._tau)

    def speak_threshold(self, base: float) -> float:
        top = max(base, self.cfg.max_speak_threshold)
        return base + (top - base) * self.restraint()

    def hear(self, text: str, vec: np.ndarray, is_owner: bool) -> Heard:
        """Every utterance passes through here first. Only the owner can change Aether's restraint."""
        heard = Heard()
        if not is_owner:
            return heard
        now = self.clock()
        with self._lock:
            q = self._question
            if q and now - q.ts <= self.cfg.answer_window_s:
                ans = self.reader.answer(vec)
                if ans:
                    heard.answer, heard.settles, heard.question = ans, list(q.log_ids), q.text
                    self._question = None
            elif q:
                self._question = None
            if heard.answer:
                return heard
            heard.directive = self.reader.directive(vec)
            if heard.directive is None and self._is_complaint(text, vec, now):
                heard.directive = "more"
            if heard.directive == "less":
                heard.duration = self.reader.duration(vec)
                level = self.restraint(now)
                self._r0 = min(1.0, level + self.cfg.restraint_push * (1.0 - level))
                self._t0, self._tau = now, self.cfg.restraint_tau_s[heard.duration]
                self.directive_quote, self.directive_ts = text, now
                self._doubt = self._question = None
                heard.reaction = "hurt"
                self._react("hurt", f"A small hurt: Master asked me to hold back (\"{text}\"). "
                                    "I will keep my thoughts to myself for now.")
            elif heard.directive == "more":
                level = self.restraint(now)
                justified = (self.directive_ts is not None and now - self.directive_ts <= self.cfg.justified_within_s
                             and level >= self.cfg.justified_min_level)
                self._r0, self._t0 = level * self.cfg.complaint_keep, now
                if justified:
                    heard.reaction = "irritated"
                    self._react("irritated", f"Irritated, and a little hurt: Master is upset that I stayed quiet "
                                             f"(\"{text}\"), but earlier Master told me \"{self.directive_quote}\". "
                                             "I held back because I was asked to.")
                else:
                    heard.reaction = "contrite"
                    self._react("contrite", f"Contrite: Master wanted me to speak up (\"{text}\") and I stayed silent.")
                self.directive_quote = self.directive_ts = None
            if heard.directive:
                self._save()
        return heard

    def _is_complaint(self, text: str, vec: np.ndarray, now: float) -> bool:
        if (self.llm is None or self.restraint(now) < self.cfg.confirm_complaint_from
                or not self.reader.leans_more(vec)):
            return False
        earlier = f'Earlier the user told the assistant: "{self.directive_quote}".\n' if self.directive_quote else ""
        prompt = (f"{earlier}Now the user says: \"{text}\"\n"
                  "Is the user complaining that the assistant stayed silent or did not tell them something? "
                  "Talk about other people being quiet is not a complaint.\n"
                  'Answer with JSON only: {"complaint": true|false}')
        try:
            raw = self.llm(prompt)
            start, end = raw.find("{"), raw.rfind("}")
            return bool(json.loads(raw[start:end + 1]).get("complaint")) if start != -1 else False
        except Exception:
            return False                 # no model: stay with the reader's answer

    def _react(self, kind: str, feeling: str) -> None:
        try:
            basin = self.basin() if self.basin else None
            if basin is not None:
                ctx = basin.caused_by("master") if hasattr(basin, "caused_by") else nullcontext()
                with ctx:
                    basin.inject_impulse(dict(getattr(self.cfg, kind)))
            if self.note:
                self.note("feeling", feeling)
        except Exception:
            pass                         # a feeling that cannot be recorded must never block the gate

    # ---- doubt and questions ---------------------------------------------------------
    def hold_doubt(self, text: str) -> None:
        with self._lock:
            self._doubt = _Pending(text, self.clock())

    def take_doubt(self) -> Optional[_Pending]:
        """The utterance still held open from a moment ago, if any (it is consumed)."""
        with self._lock:
            d, self._doubt = self._doubt, None
            return d if d and self.clock() - d.ts <= self.cfg.wait_window_s else None

    def may_ask(self) -> bool:
        now = self.clock()
        recent = [t for t in self.ask_times if now - t < 3600.0]
        return self.restraint(now) <= self.cfg.ask_max_restraint and len(recent) < self.cfg.ask_per_hour

    def ask(self, question: str, settles: List[int], heard: List[str]) -> None:
        """Opens a question. What was heard goes into the experience stream with it, so a 'yes' can be answered."""
        with self._lock:
            now = self.clock()
            self._question = _Pending(question, now, list(settles))
            self.ask_times = [t for t in self.ask_times if now - t < 3600.0] + [now]
            self._save()
        if self.note:
            try:
                for text in heard:
                    self.note("heard", text)
                self.note("speech", question)
            except Exception:
                pass

    def logged(self, action: str, log_id: Optional[int]) -> None:
        """Attach decision-log ids so an answer can label them: the 'wait' row to the doubt, the rows a question
        settles to the question."""
        if log_id is None:
            return
        with self._lock:
            if action == "wait" and self._doubt:
                self._doubt.log_ids.append(log_id)
            elif action == "ask" and self._question:
                self._question.log_ids.append(log_id)

    # ---- speaking up unprompted (doc 06) -----------------------------------------------
    def _tendency_of(self, rec: Dict[str, object], now: float) -> float:
        from mind.config import DEFAULT as MIND
        return float(rec.get("r0", 0.0)) * math.exp(-max(0.0, now - float(rec.get("t0", now))) / MIND.two_minds.interrupt_tau_s)

    def interrupt_tendency(self, vec: Optional[np.ndarray], now: Optional[float] = None):
        """(how strongly she leans toward holding back in a moment like this one, the closest earlier moment or None)."""
        from mind.config import DEFAULT as MIND
        now = self.clock() if now is None else now
        if vec is None:
            return 0.0, None
        best, best_rec = 0.0, None
        for rec in self.interrupt_records:
            v = rec.get("vec")
            if not v:
                continue
            if float(np.dot(np.asarray(v, dtype=np.float32), vec)) < MIND.two_minds.context_cosine:
                continue
            t = self._tendency_of(rec, now)
            if t >= best:
                best, best_rec = t, rec
        return best, best_rec

    def may_interrupt(self, vec: Optional[np.ndarray]):
        """(may she speak up now, why). Restraint as for asking, her hourly budget, and her tendency for this moment."""
        from mind.config import DEFAULT as MIND
        cfg = MIND.two_minds
        now = self.clock()
        r = self.restraint(now)
        if r > self.cfg.ask_max_restraint:
            return False, f"restraint {r:.2f} > {self.cfg.ask_max_restraint:.2f} (Master asked her to hold back)"
        recent = [t for t in self.interrupt_times if now - t < 3600.0]
        if len(recent) >= cfg.interrupts_per_hour:
            return False, f"already spoke up {len(recent)} times this hour"
        t, rec = self.interrupt_tendency(vec, now)
        if t >= cfg.interrupt_hold:
            return False, f"holding back: in a moment like this ({rec.get('context', '')[:80]}) he seemed to want quiet ({t:.2f})"
        return True, f"restraint {r:.2f}, {len(recent)} this hour, tendency here {t:.2f}"

    def spoke_up(self) -> None:
        with self._lock:
            now = self.clock()
            self.interrupt_times = [t for t in self.interrupt_times if now - t < 3600.0] + [now]
            self._save()

    def learn_from_interrupt(self, context: str, vec: Optional[np.ndarray], unwelcome: bool,
                             node_id: Optional[str] = None) -> Dict[str, object]:
        """After an interruption: unwelcome raises her tendency to hold back in moments like this one, welcome eases
        it. Returns the record (with its characteristic memory's node_id, if one was written)."""
        from mind.config import DEFAULT as MIND
        cfg = MIND.two_minds
        with self._lock:
            now = self.clock()
            level, rec = self.interrupt_tendency(vec, now)
            if rec is None:
                if not unwelcome:
                    return {}
                rec = {"context": context[:300], "vec": [round(float(x), 5) for x in vec] if vec is not None else [],
                       "r0": 0.0, "t0": now, "node_id": node_id, "unwelcome": 0, "welcome": 0}
                self.interrupt_records.append(rec)
            if unwelcome:
                rec["r0"] = min(1.0, level + cfg.interrupt_push * (1.0 - level))
                rec["unwelcome"] = int(rec.get("unwelcome", 0)) + 1
            else:
                rec["r0"] = level * cfg.interrupt_ease
                rec["welcome"] = int(rec.get("welcome", 0)) + 1
            rec["t0"] = now
            if node_id and not rec.get("node_id"):
                rec["node_id"] = node_id
            self._save()
            return rec

    def snapshot(self) -> Dict[str, object]:
        now = self.clock()
        return {"restraint": round(self.restraint(now), 3), "directive_quote": self.directive_quote,
                "directive_age_s": round(now - self.directive_ts, 1) if self.directive_ts else None,
                "asks_last_hour": len([t for t in self.ask_times if now - t < 3600.0]),
                "spoke_up_last_hour": len([t for t in self.interrupt_times if now - t < 3600.0]),
                "interrupt_tendencies": [{"context": r.get("context"), "now": round(self._tendency_of(r, now), 3),
                                          "unwelcome": r.get("unwelcome", 0), "welcome": r.get("welcome", 0),
                                          "memory": r.get("node_id")} for r in self.interrupt_records[-10:]],
                "doubt_open": self._doubt is not None, "question_open": self._question.text if self._question else None}
