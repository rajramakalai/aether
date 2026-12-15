"""
Process-wide entry point to the v2 hindbrain, used by the server, S2 and the heartbeat.

On by default; set AETHER_MIND_V2=0 to fall back to the old path (kept until the v2 design is settled).
Everything heavy (embedding model, tree) loads lazily on first use.
"""
import math
import os
import queue
from xml.sax.saxutils import escape
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from core.endocrine_basin import EndocrineBasin
from mind.appraiser import AppraisalLoop, FastAppraiser, build_window
from mind.chains import untangle
from contextlib import nullcontext
from mind.chemistry import Chemistry
from mind.composure import Composure
from mind.iris import Iris, LoopGuard
from mind.tempo import get_tempo
from core.state_of_mind import get_state_of_mind_engine
from mind.embedder import get_embedder
from mind.events import EventLog, EventStream, EventType, Origin, bears_on_the_talk, stream_window
from mind.feelings import FeelingLog, Feelings
from mind.memory_tree import MemoryTree
from mind.readout import read_state
from mind.resonance import Resonance
from mind.stream import (CIRCULAR_COSINE, DOPAMINE_CIRCULAR, DOPAMINE_DEEPENING, OWN_SUMMARY, RECENT_WINDOW,
                         _render_node, as_sentences, comes_back, rough_age)
from mind.affect import BASELINE, charge_from
from mind.config import DEFAULT
from mind.validator import MemoryValidator
from mind.topics import TopicLog, TopicTracker, Verdict
from mind.writer import EPISODE_TYPES, MemoryWriter

# What she recalled in conversation stays in mind while the talk is on it.
ON_THE_TALK_COSINE = 0.78    # her own memory or thought this close to her last reply plus his line goes in her reply prompt
                             # (EmbeddingGemma 2, 2026-12-07: her looping topic scored 0.64-0.73 against unrelated lines and
                             # 0.80-0.88 against "what are you talking about" right after she had raised it)
HELD_ON_TOPIC_COSINE = 0.72   # her last reply plus this line this close to the memory: still on it (EmbeddingGemma 2;
                              # measured on the memory benchmark: keeps 64% of on-topic turns, 29% of off-topic ones,
                              # so it is two misses in a row that let it fade)
HELD_OFF_TOPIC_TURNS = 2      # this many turns off topic and it fades
HELD_MAX_TURNS = 8            # at most this long after it last came back on its own
HELD_MAX_MEMORIES = 3
STORY_CHARS = 900

DB_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "mind_tree.db")


def enabled() -> bool:
    return os.getenv("AETHER_MIND_V2", "1") != "0"


def _gateway_llm(prompt: str) -> str:
    """The validator's LLM: whichever model on the "validator" route answers first."""
    from core.omniroute_client import call_llm_gateway
    res = call_llm_gateway([{"role": "user", "content": prompt}], temperature=0.0, max_tokens=200, timeout=8.0,
                           role="validator")
    if not res.get("success"):
        raise RuntimeError("no model answered")
    return res.get("content", "")


def _tracker_llm(prompt: str) -> str:
    """Follows the thread of the conversation after each reply: a quick structured judgement, off the reply path."""
    from core.omniroute_client import call_llm_gateway
    res = call_llm_gateway([{"role": "user", "content": prompt}], temperature=0.0, max_tokens=300, timeout=8.0,
                           role="tracker")
    if not res.get("success"):
        raise RuntimeError("no model answered")
    return res.get("content", "")


def _distill_llm(prompt: str) -> str:
    """Distillation needs a longer structured reply and more patience than the validator's quick yes/no."""
    from core.omniroute_client import call_llm_gateway
    res = call_llm_gateway([{"role": "user", "content": prompt}], temperature=0.1, max_tokens=1000, timeout=40.0,
                           role="summarizer")
    if not res.get("success"):
        raise RuntimeError("no model answered")
    return res.get("content", "")



# A clear feeling not read as clear for this long has gone; when it comes back, what was in her mind then is its cause.
# Her feelings fade in 45 s to 15 min (mind/config.py tau_s), and her idle thinking reads them often.
CAUSE_GAP_S = 15 * 60
_DEFAULT_PERSON = object()


def _gist(text: str, limit: int = 160) -> str:
    """The first words of a thought or memory, cut at a word, for saying what a feeling was about."""
    text = " ".join(str(text or "").split())
    return text if len(text) <= limit else text[:limit].rsplit(" ", 1)[0] + " ..."

class MindService:
    def __init__(self, db_path: str = DB_PATH, llm=_gateway_llm, basin: Optional[EndocrineBasin] = None):
        self.embedder = get_embedder()
        self.tree = MemoryTree(db_path, self.embedder)
        self.tempo = get_tempo()
        self.stage = "idle"             # what the mind is doing right now, for the cockpit
        self._stage_at = 0.0
        self.basin = basin or Composure(clock=self.tempo.now)
        self.resonance = Resonance(self.tree, self.basin, iris=Iris(clock=self.tempo.now),
                                   guard=LoopGuard(clock=self.tempo.now))
        self.validator = MemoryValidator(llm)
        self.states = get_state_of_mind_engine()
        self._chains: Dict[str, Dict[str, Any]] = {}
        self._last_maintenance = time.time()
        self._lock = threading.RLock()
        self.events = EventStream(120, log=EventLog(os.path.join(os.path.dirname(os.path.abspath(db_path)), "mind_events.db")))
        self._last_feeling: Optional[str] = None
        self._last_feelings: Dict[Optional[str], Optional[str]] = {}
        # What was in her mind when her latest clear feeling came on, per person (None = shared/thinking).
        self._feeling_causes: Dict[Optional[str], Dict[str, Any]] = {}
        self._cause_seen_map: Dict[Optional[str], float] = {}
        self._last_cause_person: Optional[str] = None
        self._names: Dict[str, str] = {"master": "Master"}
        self.appraiser = FastAppraiser(self.embedder)
        self.loop = AppraisalLoop(self.appraiser, self.basin, clock=self.tempo.now, lock=self._lock,
                                  tempo=self.tempo)
        self.writer = MemoryWriter(self.tree, _distill_llm if llm is _gateway_llm else llm)
        self._peaks: Dict[str, Dict[str, float]] = {"master": {}}
        self._peak: Dict[str, float] = self._peaks["master"]  # master peak (back-compat alias)
        self._next_consolidation_try = 0.0
        self._consolidating = False
        self._chain_jobs: "queue.Queue" = queue.Queue()
        self._chain_worker: Optional[threading.Thread] = None
        self._turn = 0                              # conversation turns heard (percepts with a source)
        self._held: Dict[str, Dict[str, float]] = {}  # master held goals (back-compat alias)
        self._held_by_person: Dict[str, Dict[str, Dict[str, float]]] = {"master": self._held}
        self.topics = TopicLog(self.events.log.db_path)
        self.tracker = TopicTracker(self.topics, _tracker_llm if llm is _gateway_llm else llm) if llm else None
        self._verdict: Optional[Tuple[int, Verdict]] = None   # the tracker's judgement of a turn's exchange
        self._tracking: Optional[threading.Thread] = None
        self._user_event_id: Optional[int] = None
        # Feelings and behaviours (doc 02): cheap signals move her feelings; a separate list turns feelings into behaviours.
        self.feelings = Feelings(lambda: self.basin,
                                 FeelingLog(os.path.join(os.path.dirname(os.path.abspath(db_path)), "feelings_log.db")),
                                 cfg=DEFAULT.feelings, clock=self.tempo.now, lock=self._lock)
        self._feelings_thread: Optional[threading.Thread] = None
        # Tasks and notes (doc 05): written notes whose status lives in their memories. Switch: AETHER_TASKS_NOTES=0.
        self.notes = None
        try:
            from mind.notes import NoteBook
            self.notes = NoteBook(self.tree)
        except Exception as exc:
            print(f"[mind] notes unavailable: {exc}", flush=True)
        # Two minds (doc 06): what the conversation hands her inner mind, and when she speaks up. AETHER_TWO_MINDS=0.
        self.two_minds = None
        try:
            from mind.two_minds import TwoMinds
            self.two_minds = TwoMinds(self)
        except Exception as exc:
            print(f"[mind] two minds unavailable: {exc}", flush=True)

    def attach_basin(self, basin: EndocrineBasin) -> None:
        """Lets the heartbeat share its endocrine basin so both see the same mood."""
        self.basin = basin
        self.resonance.basin = basin
        self.loop.chem = basin

    def start_background(self) -> None:
        """Runs the appraisal loop at config.appraiser.hz (sustained feeling between percepts), and the feelings tick
        (lingering uncertainty and the behaviour list, doc 02)."""
        self.loop.start()
        threading.Thread(target=self._warm_up, name="aether-warmup", daemon=True).start()
        if self._feelings_thread is None or not self._feelings_thread.is_alive():
            def run():
                stop = threading.Event()
                while not stop.wait(self.tempo.wall_interval(DEFAULT.feelings.tick_s)):
                    if self.tempo.paused:
                        continue             # a paused mind does not feel its way forward
                    self.feelings.tick()     # never raises
            self._feelings_thread = threading.Thread(target=run, name="aether-feelings", daemon=True)
            self._feelings_thread.start()

    def _warm_up(self) -> None:
        """At startup, not on Master's first question: the appraiser's state vectors (~17 s on this VM) and the
        memory index (~6 s) are built once and kept."""
        t = time.perf_counter()
        try:
            self.appraiser._prototypes()
            self.tree.similarities(self.embedder.embed(["warm up"])[0])
            if self.notes is not None:
                try:
                    tidied = self.notes.retire_stale_notes()
                    if tidied.get("closed_corrections") or tidied.get("dropped_stuck_ideas"):
                        print(f"[mind] retired stale notes: {tidied}", flush=True)
                except Exception as ne:
                    print(f"[mind] note hygiene skipped: {ne}", flush=True)
            print(f"[mind] warmed up for the first turn in {time.perf_counter() - t:.1f}s", flush=True)
        except Exception as exc:
            print(f"[mind] warm-up failed (the first turn will be slower): {exc}", flush=True)

    def _maintain(self, decay: bool = True) -> None:
        """Hourly: unrecalled memories deteriorate (mass and remembered emotion, never to zero). `decay` False leaves
        the fade for a later call; it is by elapsed hours, so the total fade is the same."""
        now = time.time()
        hours = (now - self._last_maintenance) / 3600.0
        if decay and hours >= 1.0:
            self._last_maintenance = now
            keep = set()
            if self.notes is not None:
                try:
                    keep = self.notes.open_node_ids()      # doc 05: no fading while a note is open
                except Exception as exc:
                    print(f"[mind] could not read open notes: {exc}", flush=True)
            self.tree.decay(hours, keep=keep)
        self._consolidate_in_background()

    @property
    def last_feeling_cause(self) -> Optional[Dict[str, Any]]:
        return self._feeling_causes.get(self._last_cause_person)

    @last_feeling_cause.setter
    def last_feeling_cause(self, value: Optional[Dict[str, Any]]) -> None:
        if value is None:
            self._feeling_causes.pop(self._last_cause_person, None)
        else:
            self._feeling_causes[self._last_cause_person] = value

    @property
    def _cause_seen(self) -> float:
        return self._cause_seen_map.get(self._last_cause_person, 0.0)

    @_cause_seen.setter
    def _cause_seen(self, value: float) -> None:
        self._cause_seen_map[self._last_cause_person] = float(value)

    # ---- composure views, causes & shared effort ---------------------------------------
    def _caused(self, person: Optional[str]):
        return self.basin.caused_by(person) if hasattr(self.basin, "caused_by") else nullcontext()

    def chemicals(self, person: Optional[str] = "master") -> Dict[str, float]:
        """What `person` meets. `None` returns inner; `""` returns common (anonymous)."""
        if hasattr(self.basin, "chemicals_for"):
            return self.basin.chemicals_for(person)
        return dict(self.basin.chemicals)

    chemicals_for = chemicals

    def feeling_cause_for(self, person: Optional[str] = "master") -> Optional[Dict[str, Any]]:
        """Cause of the clear feeling shown to `person`, falling back to shared cause when it matches."""
        felt = read_state(self.chemicals(person), top_k=1)
        shown_key = felt[0]["key"] if (felt and felt[0].get("dominant")) else None
        p_cause = self._feeling_causes.get(person)
        s_cause = self._feeling_causes.get(None)
        if shown_key:
            if p_cause and p_cause.get("key") == shown_key:
                return dict(p_cause)
            if s_cause and s_cause.get("key") == shown_key:
                return dict(s_cause)
        if p_cause:
            return dict(p_cause)
        if s_cause:
            return dict(s_cause)
        return None

    def held_elsewhere(self, person: str = "master") -> bool:
        """True when inner carries a dominant non-calm feeling held from someone other than `person`."""
        if not hasattr(self.basin, "held_from"):
            return False
        held = self.basin.held_from(person)
        if not held:
            return False
        inner_felt = read_state(self.basin.chemicals, top_k=1)
        view_felt = read_state(self.chemicals(person), top_k=1)
        inner_top = inner_felt[0] if inner_felt else None
        view_top = view_felt[0] if view_felt else None
        if not inner_top or not inner_top.get("dominant") or inner_top["key"] == "equanimous_groundedness":
            return False
        if view_top and view_top.get("dominant") and view_top["key"] == inner_top["key"]:
            return False
        return True

    def kept_line(self, listener: str = "master", name: str = "Master") -> str:
        """Truthful kept-to-yourself guidance when holding another person's feeling (never quotes words)."""
        if not self.held_elsewhere(listener):
            return ""
        inner_top = read_state(self.basin.chemicals, top_k=1)[0]
        try:
            from core.state_of_mind import felt_phrase
            phrase = felt_phrase(inner_top["key"], inner_top["percentage"] / 100.0, inner_top.get("name", ""))
        except Exception:
            phrase = str(inner_top.get("name", "unsettled")).lower()
        held = self.basin.held_from(listener)
        who_id = held[0][0] if held else None
        if listener == "master":
            who_name = "someone"
            if who_id == "master":
                who_name = "Master"
            elif who_id:
                who_name = self._names.get(who_id, "")
                if not who_name:
                    try:
                        from core.access import name_of
                        who_name = name_of(who_id)
                    except Exception:
                        who_name = "a guest"
            cause = self._feeling_causes.get(who_id) if who_id else None
            when = rough_age(cause.get("ts")) if (cause and cause.get("ts")) else "earlier"
            return (f"Inside you are {phrase}, from your talk with {who_name} {when}. "
                    f"It is not about Master, so it stays out of how you talk with him. "
                    f"If he asks how you are, say it plainly; what {who_name} said stays with {who_name}.")
        safe_phrase = phrase.replace("towards Master", "towards someone").replace("Master", "someone")
        return (f"Inside you are {safe_phrase}, from an earlier conversation with someone else. "
                f"It is not about {name}, so it stays out of how you talk with them. "
                f"If they ask how you are, say so plainly without naming who or what.")

    def feel_effort(self, kind: str, for_whom: str = "master", outcome: str = "done",
                    seconds: float = 0.0, label: str = "") -> Dict[str, float]:
        """Task effort (build / handoff / lookup) moves her shared body so everyone feels it, never a held shadow."""
        k = (kind or "lookup").strip().lower()
        out_s = (outcome or "done").strip().lower()
        secs = max(0.0, float(seconds or 0.0))
        base_fat = {"build": 0.08, "handoff": 0.06, "lookup": 0.03}.get(k, 0.04)
        dur_cap = {"build": 0.12, "handoff": 0.08, "lookup": 0.06}.get(k, 0.08)
        dur_rate = {"build": 0.04, "handoff": 0.025, "lookup": 0.02}.get(k, 0.025)
        dur_fat = min(dur_cap, dur_rate * math.log1p(secs / 60.0))
        imp: Dict[str, float] = {"fatigue": round(min(0.22, base_fat + dur_fat), 4)}
        if out_s == "done":
            imp["pride"] = {"build": 0.18, "handoff": 0.14, "lookup": 0.08}.get(k, 0.12)
        elif out_s == "failed":
            imp["friction"] = {"build": 0.16, "handoff": 0.14, "lookup": 0.10}.get(k, 0.12)
        with self._lock, self._caused(None):
            before = dict(self.basin.chemicals)
            if hasattr(self.basin, "add_charge"):
                self.basin.add_charge(imp, 1.0)
            else:
                from mind.affect import apply_charge
                apply_charge(self.basin, imp, 1.0)
            moved = {ch: round(self.basin.chemicals[ch] - before[ch], 4)
                     for ch in self.basin.chemicals if abs(self.basin.chemicals[ch] - before[ch]) >= 1e-4}
            felt = read_state(self.chemicals(""), top_k=1)
        short_label = _gist(label, 120) if label else ""
        about = f"working on a {k}" + (f": {short_label}" if short_label else "")
        now = time.time()
        top = felt[0] if felt else None
        if top and top.get("dominant"):
            shared_cause = {"key": top["key"], "about": about, "memories": [], "ts": now,
                            "in_talk": False, "who": None, "effort_kind": k, "outcome": out_s}
            self._last_cause_person = None
            self._feeling_causes[None] = shared_cause
            self._cause_seen_map[None] = now
        ev_text = (f"{top['name']} ({top['percentage']}%)" if top else f"Effort ({k}, {out_s})")
        self.events.add(EventType.FEELING, Origin.HINDBRAIN, ev_text,
                        top["key"] if top else k,
                        in_talk=False, person=None, effort_kind=k, outcome=out_s,
                        seconds=round(secs, 1), about=about, label=short_label)
        try:
            self.feelings.log.add("signal", f"effort:{k}", f"{k} {out_s} ({secs:.0f}s)", "",
                                  {"asked": imp, "moved": moved, "outcome": out_s, "label": short_label})
        except Exception:
            pass
        return moved

    # ---- episodes -> distilled memories ------------------------------------------------
    def _note_peak(self, person: Optional[str] = "master") -> None:
        key = person or "master"
        bucket = self._peaks.setdefault(key, {})
        for ch, v in charge_from(self.chemicals(key)).items():
            if abs(v) > abs(bucket.get(ch, 0.0)):
                bucket[ch] = v
        if key == "master":
            self._peak = bucket

    def _take_peak(self, person: Optional[str] = "master") -> Dict[str, float]:
        key = person or "master"
        peak = dict(self._peaks.get(key, {}))
        self._peaks[key] = {}
        if key == "master":
            self._peak = self._peaks["master"]
        return peak

    def consolidate_pending(self, force: bool = False) -> str:
        """
        Distils the finished conversation episode (if any) into the memory tree.
        Returns nothing | waiting | written | skipped | failed.
        Thoughts are excluded: heartbeat chains are consolidated by `consolidate_chain`.
        """
        cfg, log = DEFAULT.writer, self.events.log
        mark = log.get_mark("consolidated_through", 0)
        batch = log.after(mark)
        pending = [e for e in batch if e.type in EPISODE_TYPES and e.type != EventType.THOUGHT]
        if not pending:
            if batch:       # 500 thoughts, memories and feelings in a row held the mark at 2269 from 2026-12-07
                log.set_mark("consolidated_through", batch[-1].id)
                return "skipped"
            return "nothing"
        now = time.time()

        def _ep_person(ev) -> Optional[str]:
            p = ev.meta.get("person")
            return None if (not p or p == "master") else p

        # An episode is a run of events for one audience with no quiet gap longer than idle_s between them.
        ep_who = _ep_person(pending[0])
        episode = [pending[0]]
        # It also ends where the conversation moved to a new topic, so one memory is about one thing.
        new_topics = self.topics.boundaries_after(pending[0].id or 0)
        for e in pending[1:]:
            if (e.ts - episode[-1].ts > cfg.idle_s or len(episode) >= cfg.max_events
                    or e.id in new_topics or _ep_person(e) != ep_who):
                break
            episode.append(e)
        ended = len(episode) < len(pending) or len(episode) >= cfg.max_events or now - episode[-1].ts >= cfg.idle_s
        if ended and len(episode) < cfg.min_events and not force:
            log.set_mark("consolidated_through", episode[-1].id)       # too short to be an episode
            return "skipped"
        if not (force or (ended and len(episode) >= cfg.min_events)):
            return "waiting"
        if now < self._next_consolidation_try and not force:
            return "waiting"
        peak_key = ep_who or "master"
        peak = self._peaks.get(peak_key) or charge_from(self.chemicals(peak_key))
        res = self.writer.write(episode, peak)
        if res.status == "failed":
            self._next_consolidation_try = now + cfg.retry_s
            return "failed"                              # the events stay pending and are retried
        log.set_mark("consolidated_through", episode[-1].id)
        self._take_peak(peak_key)
        return res.status

    def _consolidate_in_background(self) -> None:
        if self._consolidating:
            return
        self._consolidating = True

        def run():
            try:
                for _ in range(30):     # drain a backlog (the stuck mark held back 90 lines of talk, 2026-12-10)
                    if self.consolidate_pending() not in ("written", "skipped"):
                        break
            except Exception as exc:
                print(f"[mind] consolidation failed: {exc}", flush=True)
            finally:
                self._consolidating = False

        threading.Thread(target=run, name="aether-consolidate", daemon=True).start()

    def consolidate_chain_async(self, chain_id: str, status: str, goal: str, action: str, outcome: str = "",
                                lesson: str = "") -> None:
        """Queues a finished chain for distillation on a worker thread, so the heartbeat never waits for the model."""
        with self._lock:
            if self._chain_worker is None or not self._chain_worker.is_alive():
                def work():
                    while True:
                        args = self._chain_jobs.get()
                        try:
                            self.consolidate_chain(*args)
                        except Exception as exc:
                            print(f"[mind] chain consolidation failed: {exc}", flush=True)
                        finally:
                            self._chain_jobs.task_done()

                self._chain_worker = threading.Thread(target=work, name="aether-chain-writer", daemon=True)
                self._chain_worker.start()
        self._chain_jobs.put((chain_id, status, goal, action, outcome, lesson))

    def wait_idle(self, timeout: float = 120.0) -> bool:
        """Blocks until queued chain consolidations are done (used by tests and shutdown). True if idle."""
        end = time.time() + timeout
        while self._chain_jobs.unfinished_tasks and time.time() < end:
            time.sleep(0.05)
        return not self._chain_jobs.unfinished_tasks

    def consolidate_chain(self, chain_id: str, status: str, goal: str, action: str, outcome: str = "",
                          lesson: str = "") -> str:
        """
        Distils a finished thought chain. If no model can, the fields the heartbeat already produced
        are stored instead, with the same provenance, so nothing is lost.
        """
        events = self.events.log.by_ref(chain_id)
        res = None
        if events:
            res = self.writer.write(events, self._peak or charge_from(self.basin.chemicals),
                                    hint=f"This chain of thought ended as {status}: {outcome or lesson}")
        if res is not None and res.status in ("written", "skipped"):
            self._take_peak()
            return res.status
        self.record_episode(goal, action, status, outcome, lesson, source_ref=[e.id for e in events if e.id is not None])
        return "fallback"

    # ---- surfacing -----------------------------------------------------------------
    def felt(self, top_k: int = 3) -> List[Dict[str, Any]]:
        return read_state(self.basin.chemicals, top_k=top_k)

    def _set_stage(self, stage: str) -> None:
        self.stage, self._stage_at = stage, time.time()

    def snapshot(self, person: Optional[str] = None) -> Dict[str, Any]:
        """Live state for the cockpit or a listener: None = inner (today's exact numbers),
        'master' = owner view, 'g:<id>' = that guest's view (shared + own shadow), '' = common basin."""
        with self._lock:
            self.basin.step_time()
            raw = self.basin.chemicals if person is None else self.chemicals(person)
            chem = {k: round(v, 4) for k, v in raw.items()}
            buf = self.resonance._buffer
            if person is None or person == "master":
                iris = self.resonance.iris.update(self.basin.chemicals, [v["activation"] for v in buf.values()])
                self.resonance.last_iris = iris
            else:
                iris = self.resonance.last_iris or self.resonance.iris.update(
                    raw, [v["activation"] for v in buf.values()]
                )
            return {
                "ts": time.time(),
                "chemicals": chem,
                "baseline": dict(BASELINE),
                "felt": read_state(raw, top_k=3),
                "iris": {"overload": iris.overload, "aperture": round(iris.gain_scale, 4), "locked": iris.locked,
                         "top_k": iris.top_k},
                "in_mind": len(buf),
                "tempo": self.tempo.state().model_dump(),
                "stage": self.stage if time.time() - self._stage_at < 20 else "idle",
            }

    def note(self, type: EventType, origin: Origin, text: str, ref: Optional[str] = None, **meta: Any) -> None:
        """Records something that happened (a thought, something said, a user action) in the typed stream."""
        if type in (EventType.SPEECH, EventType.THOUGHT):
            from core.omniroute_client import looks_like_reasoning
            if looks_like_reasoning(text):      # events 7172 and 7177 (2026-12-10) were stored as i_said
                print("[mind] not remembered: a model's reasoning, not her words", flush=True)
                return
        self.events.add(type, origin, text, ref, **meta)

    def _closeness(self, exchange_vec: Callable[[], np.ndarray]) -> Callable[[Any], Optional[float]]:
        """How close a memory or thought in the stream is to the talk, from vectors her memory already holds (a thought
        by the memory its chain is about: chain_<ms>_<node>). None when there is no such vector."""
        def close(e: Any) -> Optional[float]:
            node = e.ref if e.type == EventType.MEMORY else (e.ref or "").split("_", 2)[-1]
            vec = self.tree.vector(node) if node else None
            return float(vec @ exchange_vec()) if vec is not None else None
        return close

    def _root(self, node: Dict[str, Any]) -> Dict[str, Any]:
        return self.tree.path_to_root(node["node_id"])[0]

    def _story(self, goal: Dict[str, Any]) -> str:
        """The whole episode as it comes back: each step with how it went, the lesson, and words said at the time."""
        steps = [untangle(k["text"]) + (f" ({k['outcome_text']})" if k.get("outcome_text") else "")
                 for k in self.tree.children(goal["node_id"])]
        if goal.get("essence"):      # doc 04: a reshaped memory comes back as its rewritten summary
            head = (OWN_SUMMARY if goal.get("synthetic") else "") + goal["essence"]
            parts = [head] + (["How it went: " + "; ".join(steps)] if steps else [])
        else:
            parts = [untangle(goal["text"])] + (["How it went: " + "; ".join(steps)] if steps else [])
        if goal.get("lesson") and not goal.get("essence"):
            parts.append("What you took from it: " + goal["lesson"])
        if goal.get("quotes"):
            parts.append("Words from then: " + "; ".join(f'"{q}"' for q in goal["quotes"][-3:]))
        story = as_sentences(parts)
        return story if len(story) <= STORY_CHARS else story[:STORY_CHARS].rsplit(" ", 1)[0] + " ..."

    def surface(self, text: str, source: Optional[EventType] = None, origin: Origin = Origin.SENSOR,
                speaker: Optional[str] = None, person: Any = _DEFAULT_PERSON) -> Dict[str, Any]:
        """
        Involuntary recall for one percept. Returns memories in the shape S2 already
        consumes, plus the felt-state XML and per-node story XML for the heartbeat.
        `source` records the percept itself in the event stream (e.g. USER_SPEECH from Master).
        `person`: `"master"`, `"g:<id>"`, `"unknown"`, or `None` (shared thought / ambient).
        """
        if person is _DEFAULT_PERSON:
            eff_person: Optional[str] = "master" if source in (EventType.USER_SPEECH, EventType.USER_TEXT) else None
        else:
            eff_person = person or None
        is_guest = bool(eff_person and eff_person.startswith("g:"))
        if eff_person and speaker:
            self._names[eff_person] = speaker

        _r0 = time.perf_counter()
        self._maintain(decay=source is None)     # Master's turn never waits on the hourly fade (2.3 s on 2026-12-10)
        _r1 = time.perf_counter()
        if source is not None:
            if self._tracking is not None and not is_guest:
                # The last exchange's thread judgement, if nearly done. A late judgement is skipped; the cosine
                # fallback below covers it.
                self._tracking.join(timeout=0.3)
            meta: Dict[str, Any] = {}
            if speaker:
                meta["speaker"] = speaker
            if eff_person is not None:
                meta["person"] = eff_person
            self._user_event_id = self.events.add(source, origin, text, **meta).id
        self._set_stage("hearing")
        self.tempo.dwell()                  # slow motion: let the percept register before anything stirs
        self._set_stage("remembering")
        _r2 = time.perf_counter()
        allow = (lambda n: n.get("heard_from") == eff_person) if is_guest else None
        with self._lock, self._caused(eff_person):
            _r3 = time.perf_counter()
            # The validator runs inside perceive, before any emotion is injected or recall happens.
            perception = self.resonance.perceive(text, accept=lambda ints: self.validator.filter(text, ints),
                                                 allow=allow, person=eff_person)
            kept = perception.intrusions
        returned: Dict[str, float] = {}
        if source is not None and eff_person and hasattr(self.basin, "on_return"):
            returned = self.basin.on_return(eff_person)
        if source is not None:
            print(f"[recall timing] maintain={_r1 - _r0:.1f}s before_lock={_r2 - _r1:.1f}s "
                  f"lock_wait={_r3 - _r2:.1f}s perceive+validator={time.perf_counter() - _r3:.1f}s", flush=True)
        # A goal brings its own story (dead ends, what worked), so an action that surfaced together with its
        # goal is not shown a second time.
        kept_ids = {i.node["node_id"] for i in kept}
        shown = [i for i in kept if not (i.node["kind"] == "action" and i.node["parent_id"] in kept_ids)]
        memories = []
        for i in shown:
            n = i.node
            gist = n.get("essence") or n.get("lesson") or n.get("outcome_text") or ""
            if n.get("synthetic") and n.get("essence"):
                gist = OWN_SUMMARY + gist
            if n["kind"] == "goal":
                ends = [k["text"] for k in self.tree.dead_ends_under(n["node_id"])]
                if ends:
                    gist = (gist + " Dead ends: " + "; ".join(ends)).strip()
            memories.append({
                "memory_id": n["node_id"], "title": n["text"], "content": n["text"],
                "causal_lessons": gist, "affective_mass": n["mass"],
                "affective_vector": n["charge"], "activation": round(i.activation, 3),
                "when": rough_age(n.get("created_at")),
                "story": self._story(self._root(n)),
            })
        # Like a person, she keeps what she just recalled in mind while the talk stays on it: a follow-up
        # ("when was that?", "what did she say?") rarely matches the memory on its own.
        _r5 = time.perf_counter()
        exchange = []                       # her last reply to this person plus this line, embedded once when needed

        def _last_speech_text() -> str:
            for ev in reversed(self.events.recent(12, types=[EventType.SPEECH])):
                ep = ev.meta.get("person")
                if is_guest:
                    if ep == eff_person:
                        return ev.text
                elif ep is None or ep == eff_person:
                    return ev.text
            return ""

        def exchange_vec():
            if not exchange:
                exchange.append(self.embedder.embed([f"{_last_speech_text()} {text}".strip()])[0])
            return exchange[0]

        held = []
        if source is not None:
            self._turn += 1
            held_key = eff_person or "master"
            held_map = self._held_by_person.setdefault(held_key, {})
            now_roots = {self._root(i.node)["node_id"] for i in shown}
            for r in now_roots:
                held_map[r] = {"recalled": self._turn, "on_topic": self._turn, "cosine": 1.0}
            others = [r for r in held_map if r not in now_roots]
            verdict = (self._verdict[1] if (not is_guest and self._verdict and self._verdict[0] == self._turn - 1)
                       else None)
            if verdict is not None:
                # The tracker read the last exchange (her reply included): trust it over word overlap.
                for r in others:
                    if r in verdict.still_about:
                        held_map[r]["on_topic"] = self._turn - 1
            elif others:
                for r in others:
                    vec = self.tree.vector(r)
                    cos = float(vec @ exchange_vec()) if vec is not None else 0.0
                    held_map[r]["cosine"] = round(cos, 3)
                    if cos >= HELD_ON_TOPIC_COSINE:
                        held_map[r]["on_topic"] = self._turn
            for r in [r for r, h in held_map.items() if self._turn - h["on_topic"] >= HELD_OFF_TOPIC_TURNS
                      or self._turn - h["recalled"] > HELD_MAX_TURNS]:
                del held_map[r]
            ranked = sorted(held_map, key=lambda r: (-held_map[r]["on_topic"], -held_map[r]["cosine"]))
            for r in ranked[HELD_MAX_MEMORIES:]:
                del held_map[r]                   # like a person, only a few things at once
            for r in (r for r in ranked[:HELD_MAX_MEMORIES] if r not in now_roots):
                g = self.tree.get(r)
                if g and (not is_guest or g.get("heard_from") == eff_person):
                    held.append({"memory_id": r, "title": g["text"], "content": g["text"],
                                 "causal_lessons": g.get("lesson") or "", "affective_mass": g["mass"],
                                 "affective_vector": g["charge"], "activation": 0.0,
                                 "when": rough_age(g.get("created_at")), "story": self._story(g),
                                 "still_in_mind": True, "on_topic": held_map[r]["cosine"]})
        _r6 = time.perf_counter()
        self.tempo.dwell()                  # slow motion: the memories are up and the emotion they carried is felt
        self._set_stage("appraising")
        # Appraise the whole situation (percept plus the memories that surfaced) and let the
        # judged state of mind move the chemistry; then read the felt state back off the hormones.
        iris = self.resonance.last_iris
        win_text = build_window(text, [m["causal_lessons"] or m["title"] for m in memories],
                                [], iris.window_scale if iris else 1.0)
        self.loop.set_window(win_text, again_is_new=source is not None, person=eff_person)
        # Pre-batch the appraisal window and exchange vector in one embedder call on a talk turn
        # (saves a full second CPU forward pass when bears_on_the_talk needs exchange_vec below).
        if source is not None and not exchange:
            ex_txt = f"{_last_speech_text()} {text}".strip()
            if ex_txt == win_text:
                exchange.append(self.embedder.embed([win_text])[0])
            else:
                vecs = self.embedder.embed([win_text, ex_txt])
                exchange.append(vecs[1])
        _r7 = time.perf_counter()
        tick = self.loop.tick()
        _r8 = time.perf_counter()
        felt = read_state(self.chemicals(eff_person), top_k=3) if source is not None else self.felt()
        self.tempo.dwell()                  # slow motion: the judged state of mind settles
        self._set_stage("thinking")
        self._note_peak(eff_person or "master")
        self.feelings.on_surfaced(sum(1 for i in shown if i.new))   # surfacing costs a little effort, no reward
        for m in memories:
            m_meta: Dict[str, Any] = {"title": m["title"], "activation": m["activation"], "when": m["when"]}
            if eff_person is not None:
                m_meta["person"] = eff_person
            self.events.add(EventType.MEMORY, Origin.HINDBRAIN, m["causal_lessons"] or m["title"], m["memory_id"],
                            **m_meta)
        about, recalled = _gist(text), [_gist(m["title"], 100) for m in memories[:2]]
        if felt and felt[0]["dominant"]:
            now = time.time()
            who_label = (speaker or (self._names.get(eff_person) if eff_person else None)
                         or ("Master" if eff_person == "master" else None))
            prev_cause = self._feeling_causes.get(eff_person)
            prev_seen = self._cause_seen_map.get(eff_person, 0.0)
            if returned and prev_cause is not None:
                # Residue returned: keep the original quote and timestamp, mark returned=True.
                updated = dict(prev_cause)
                updated["key"] = felt[0]["key"]
                updated["returned"] = True
                if who_label and not updated.get("who"):
                    updated["who"] = who_label
                self._feeling_causes[eff_person] = updated
            elif prev_cause is None or prev_cause["key"] != felt[0]["key"] or now - prev_seen > CAUSE_GAP_S:
                # a new onset: a different feeling, or the same one back after it was gone a while
                self._feeling_causes[eff_person] = {
                    "key": felt[0]["key"], "about": about, "memories": recalled,
                    "ts": now, "in_talk": source is not None, "who": who_label,
                }
            self._last_cause_person = eff_person
            self._cause_seen_map[eff_person] = now
        if felt and felt[0]["dominant"] and felt[0]["key"] != self._last_feelings.get(eff_person):
            self._last_feelings[eff_person] = felt[0]["key"]
            self._last_feeling = felt[0]["key"]
            f_meta: Dict[str, Any] = {
                "appraised": max(tick.distribution, key=tick.distribution.get),
                "in_talk": source is not None,
                "about": about,
                "memories": recalled,
            }
            if eff_person is not None:
                f_meta["person"] = eff_person
            self.events.add(EventType.FEELING, Origin.HINDBRAIN, f"{felt[0]['name']} ({felt[0]['percentage']}%)",
                            felt[0]["key"], **f_meta)
        _r9 = time.perf_counter()
        _today = [] if is_guest else self.today()
        _r10 = time.perf_counter()
        # Each memory once in the stream, and not the ones this turn recalled: what_comes_to_mind holds them in full.
        # In a talk turn, drop other people's events and keep memories/thoughts only when they bear on the talk.
        keep = (bears_on_the_talk(self._closeness(exchange_vec), ON_THE_TALK_COSINE, listener=eff_person)
                if source is not None else None)
        _exp = self.events.render(stream_window(self.events.recent(36), {m["memory_id"] for m in memories}, 12, keep))
        _r11 = time.perf_counter()
        _out = {
            "appraisal": {"distribution": tick.distribution, "neutral": tick.neutral, "cues": tick.cues},
            "memories": memories,
            "held": held,
            "today": _today,
            "felt": felt,
            "felt_xml": self.states.format_forebrain_prompt_xml(felt, memory_resonance_origin=memories[0]["title"] if memories else None),
            "experience_xml": _exp,
            # Memories already in mind from the previous moments are only a one-line reminder, not retold in full.
            "story_xml": "\n".join(
                _render_node(i.node, self.tree) if i.new
                else f'<surfaced_memory still_in_mind="true">{comes_back("", True)}{escape(i.node["text"])}</surfaced_memory>'
                for i in shown),
            "decision_call": {
                "engine": "Hindbrain Resonance (EmbeddingGemma 2)", "status": "COMPLETED",
                "model": self.embedder.embedder_id, "latency_ms": 0,
                "inputs": {"surfaced": [m["title"] for m in memories], "candidates": len(perception.intrusions)},
                "decision": {"selected_state": felt[0]["key"] if felt else None},
            },
        }
        if source is not None:
            print(f"[recall timing 2] memories={_r5 - _r3:.1f}s held={_r6 - _r5:.1f}s window={_r7 - _r6:.1f}s "
                  f"tick={_r8 - _r7:.1f}s felt+events={_r9 - _r8:.1f}s today={_r10 - _r9:.1f}s "
                  f"recent={_r11 - _r10:.1f}s stories={time.perf_counter() - _r11:.1f}s", flush=True)
        return _out

    # ---- the thread of the conversation ----------------------------------------------
    def after_reply(self, user_text: str, reply: str, speaker: Optional[str] = None,
                    person: str = "master") -> None:
        """After she answers: judge the exchange (topic, held memories, today's summary) in the background.
        Remote guests skip topic tracking so their turns never close Master's topic or halve fatigue."""
        if reply.strip():
            self.feelings.on_reply_turn()
        if person and person != "master":
            return
        if self.tracker is None or not reply.strip():
            return
        turn, user_event = self._turn, self._user_event_id
        said = self.events.recent(1, types=[EventType.SPEECH])
        reply_event = said[-1].id if said else None
        held = []
        for r in self._held:
            g = self.tree.get(r)
            if g:
                held.append({"memory_id": r, "title": g["text"]})

        prev = self._tracking

        def run():
            if prev is not None:
                prev.join()             # in order: each reads the topic the last one wrote (review R20)
            try:
                self._verdict = (turn, self.tracker.update(user_text, reply, held, user_event, reply_event, speaker=speaker))
                v = self._verdict[1]
                if v is not None and not v.same_topic and v.closed:
                    self.feelings.on_topic_change(v.closed.get("label") or "", v.topic)   # a new topic halves fatigue
            except Exception as exc:              # a failed judgement only means the fallback checks are used
                print(f"[mind] topic tracking failed: {exc}", flush=True)

        self._tracking = threading.Thread(target=run, name="aether-topic", daemon=True)
        self._tracking.start()

    def today(self, limit: int = 60) -> List[Dict[str, Any]]:
        """What was talked about today, one line per topic, oldest first."""
        return self.topics.today(limit=limit)

    # ---- thought progress ------------------------------------------------------------
    def progress(self, chain_id: str, thought: str) -> Dict[str, Any]:
        """
        Embedding-based replacement for the per-thought progression decision call.
        Circular = nearly repeats a recent thought of the same chain; two in a row = impasse.
        """
        self.feelings.on_thought_step(chain_id)     # every step of thought costs a little effort (doc 02)
        vec = self.embedder.embed([thought])[0]
        with self._lock:
            st = self._chains.setdefault(chain_id, {"vecs": [], "streak": 0})
            nearest = max((float(vec @ r) for r in st["vecs"]), default=0.0)
            circular = nearest >= CIRCULAR_COSINE
            st["streak"] = st["streak"] + 1 if circular else 0
            st["vecs"] = (st["vecs"] + [vec])[-RECENT_WINDOW:]
            impasse = st["streak"] >= 2
        return {
            "outcome": "ROADBLOCK_IMPASSE" if impasse else "CIRCULAR_REPETITION" if circular else "DEEPENING_INSIGHT",
            "dopamine_delta": DOPAMINE_CIRCULAR if circular else DOPAMINE_DEEPENING,
            "is_impasse": impasse, "is_completed": impasse, "novelty": round(1.0 - nearest, 3),
        }

    def forget_chain(self, chain_id: str) -> None:
        self._chains.pop(chain_id, None)

    # ---- writing ----------------------------------------------------------------------
    def record_episode(self, goal: str, action: str, status: str, outcome: str = "", lesson: str = "",
                       source_ref: Optional[List[int]] = None, heard_from: Optional[str] = None) -> str:
        """Stores one goal/action/outcome step as given (no distillation); the emotional peak is its charge."""
        audience = None if (not heard_from or heard_from == "master") else heard_from
        peak_key = audience or "master"
        charge = self._peaks.get(peak_key) or charge_from(self.chemicals(peak_key))
        goal_id, _ = self.tree.add_goal(goal, charge=charge, source_ref=source_ref, heard_from=audience)
        node_id = self.tree.add_action(goal_id, action, status, outcome, lesson, charge=charge,
                                       source_ref=source_ref, heard_from=audience)
        if status.upper() == "SUCCESS" and lesson:
            self.tree.resolve_goal(goal_id, lesson)
        return node_id


_service: Optional[MindService] = None
_service_lock = threading.Lock()


def get_mind() -> MindService:
    global _service
    with _service_lock:
        if _service is None:
            _service = MindService()
            try:
                from core import overseer
                overseer.listen(_service.feelings.on_verdict)   # doc 02: verdicts move her feelings
            except Exception as exc:
                print(f"[mind] could not listen to the overseer: {exc}", flush=True)
            if os.getenv("AETHER_APPRAISER_HZ", "1") != "0":
                _service.start_background()
        return _service
