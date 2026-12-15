"""
Background lookup manager & contextual think-aloud tag lines for Aether.

When a slow tool runs during a conversation turn (such as one of Aether's own
sandbox tools `my_tool:*` or a live web search):
1. While Master stays quiet, she speaks short, natural think-aloud lines as it
   works instead of leaving dead air or repeating a robotic canned line.
2. If Master speaks back before the lookup finishes, Master is always first
   priority: the running lookup is immediately detached into the background
   worker pool (it keeps running — never discarded), the turn lock is released
   in milliseconds, and Master's new message is answered right away.
3. When a backgrounded lookup finishes, its real result is either:
   - woven naturally into Aether's next reply (via <background_lookups>), or
   - delivered proactively over SSE (`BACKGROUND_RESULT`) as soon as Master
     pauses, claimed atomically by the client so it is never spoken twice.
"""
from __future__ import annotations

import json
import re
import threading
import time
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple
from xml.sax.saxutils import escape

# Timing defaults (overridable in unit tests)
PROGRESS_THRESHOLDS_S: Tuple[float, ...] = (5.5, 11.5)
POLL_SLICE_S: float = 0.06
KEEP_FINISHED_S: float = 1800.0
MAX_KEPT: int = 8

_STOPWORDS = {"check", "find", "search", "look", "lookup", "get", "me", "for", "the", "some", "best", "deals", "offers"}
# Lead-in guard (2026-12-11, traces 1796971224148-8419 & 1796971255391-9902): a think-aloud line before a
# lookup may only say what she is about to check — never state a premature finding/non-finding or stutter.
_PREMATURE_CLAIM = re.compile(
    r"\b(?:can['’]t see|cannot see|don['’]t see|do not see|don['’]t have|do not have|couldn['’]t find"
    r"|could not find|no completed|no verified|unanswered|not available|can['’]t give|cannot give"
    r"|that leaves|i['’]ve (?:already )?(?:checked|found|handed|sent|built|installed)"
    r"|i (?:already )?(?:checked|found|handed|sent|built|installed))\b", re.I)
_LOOKING_AHEAD = re.compile(
    r"\b(?:let me|i['’]ll|i will|going to|checking|looking|pulling up|seeing if|see if|hang on|one sec"
    r"|give me a (?:sec|second|moment)|bear with me)\b", re.I)
_CTRL_LEAK = re.compile(r"(?:/final_response|<\|[^|]+\|>)", re.I)


def _human_tool_label(tool_name: str, tool_what: str = "") -> str:
    """Short spoken label for a tool, suitable for natural think-aloud lines."""
    raw = (tool_name or "").replace("my_tool:", "").strip()
    low = f"{raw} {tool_what}".lower()
    if "swiggy" in low:
        return "the Swiggy deal app"
    if raw == "web_search":
        return "the web"
    if raw == "ytdigest_search":
        return "YTDigest"
    if raw == "toolscout_search":
        return "ToolScout"
    if raw == "news_briefing":
        return "the news brief"
    if raw == "agenttrader_portfolio":
        return "the AgentTrader desk"
    if raw == "free_compute":
        return "the compute vault"
    if raw == "recent_findings":
        return "my recent findings"
    if raw == "build_tool":
        return "my tool workshop"
    pretty = raw.replace("_", " ").strip()
    return f"my {pretty} tool" if pretty else "my tool"


def _short_topic(query: str, max_words: int = 7) -> str:
    clean = " ".join(str(query or "").replace(",", " and ").split()).strip(" ?!.;:")
    clean = re.sub(r"^(?:please\s+)?(?:look\s+up|find|check|get|search\s+for|fetch)\s+", "", clean, flags=re.I)
    if not clean:
        return ""
    words = clean.split()
    if len(words) > max_words:
        words = words[:max_words]
        while len(words) > 2 and words[-1].lower().strip(",.;:") in ("and", "or", "for", "the", "to", "of", "in", "with", "a"):
            words.pop()
        return " ".join(words).rstrip(" ,.;:-") + "..."
    return clean


def _sanitize_lead_in(lead_in: str) -> str:
    """Keeps at most one clean, forward-looking think-aloud sentence; drops premature answers/non-findings,
    control token leaks, and model-stuttered duplicate sentences so the fallback opening line is used instead."""
    text = " ".join(str(lead_in or "").split()).strip()
    text = _CTRL_LEAK.sub(" ", text)
    text = re.sub(r"\*[^*]{1,40}\*", " ", text)
    text = " ".join(re.sub(r"\[\[.*?\]\]", " ", text, flags=re.S).split()).strip()
    if not text:
        return ""
    raw_sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
    # Deduplicate stuttered repeats (e.g. gpt-6-luna repeating its own lead-in sentence twice).
    sents: List[str] = []
    seen_norm = set()
    for s in raw_sents:
        norm = re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()
        if not norm or norm in seen_norm:
            continue
        if any(norm.startswith(prev) or prev.startswith(norm) for prev in seen_norm if len(prev) >= 20 and len(norm) >= 20):
            continue
        seen_norm.add(norm)
        sents.append(s)
    # Reject multi-sentence answers or any sentence that states a result/lack of result before the tool runs.
    if len(sents) != 1:
        return ""
    one = sents[0]
    if _PREMATURE_CLAIM.search(one) or not _LOOKING_AHEAD.search(one):
        return ""
    if len(one) > 140:
        return ""
    return one


def think_aloud_lines(
    tool_name: str,
    query: str = "",
    tool_what: str = "",
    lead_in: str = "",
) -> List[str]:
    """
    Returns [opening_line, progress_line_1, progress_line_2] for a slow lookup.
    If the model itself wrote a natural spoken lead-in before [[look: ...]],
    that exact phrasing is used as the opening line (cleaned of tags/cues).
    """
    label = _human_tool_label(tool_name, tool_what)
    topic = _short_topic(query)
    is_swiggy = "swiggy" in f"{tool_name} {tool_what}".lower()

    opening = _sanitize_lead_in(lead_in)

    if not opening:
        clean_topic = topic.rstrip(".") if topic else ""
        if is_swiggy and clean_topic:
            opening = f"Hmm, let me see if {label} has {clean_topic} around here."
        elif is_swiggy:
            opening = f"Hmm, let me check {label} and see what offers are live."
        elif tool_name == "web_search" and clean_topic:
            opening = f"Hmm, let me check online for {clean_topic}."
        elif clean_topic:
            opening = f"Hmm, let me check {label} for {clean_topic}."
        else:
            opening = f"Hmm, let me check {label} real quick."

    if is_swiggy:
        # Said on a timer, so they claim nothing about how far it got (review 2026-12-10).
        progress_1 = "Still waiting on the app for the live prices..."
        progress_2 = "Still waiting on it, this one's taking a while."
    elif tool_name == "web_search":
        progress_1 = "Still waiting on the search..."
        progress_2 = "Still waiting on it, this one's taking a while."
    else:
        progress_1 = f"Still waiting on {label} to finish pulling that..."
        progress_2 = "Still waiting on it, this one's taking a while."

    return [opening, progress_1, progress_2]


@dataclass
class LookupJob:
    lookup_id: str
    tool_name: str
    tool_label: str
    query: str
    transcript: str
    started_at: float
    future: Future
    preempt_event: threading.Event = field(default_factory=threading.Event)
    backgrounded: bool = False
    finished_at: Optional[float] = None
    result: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    delivered: bool = False
    proactive_sent: bool = False
    proactive_payload: Optional[Dict[str, Any]] = None
    for_whom: str = "master"           # the person it was looked up for: only they hear it or claim it

    def to_dict(self, now: Optional[float] = None) -> Dict[str, Any]:
        now = time.time() if now is None else now
        status = "done" if self.finished_at is not None else "running"
        if self.error:
            status = "error"
        return {
            "lookup_id": self.lookup_id,
            "for_whom": self.for_whom,
            "tool": self.tool_name,
            "label": self.tool_label,
            "query": self.query,
            "transcript": self.transcript,
            "status": status,
            "backgrounded": self.backgrounded,
            "delivered": self.delivered,
            "proactive_sent": self.proactive_sent,
            "age_s": round(max(0.0, now - self.started_at), 1),
            "duration_s": round(max(0.0, (self.finished_at or now) - self.started_at), 1),
            "error": self.error,
        }


class BackgroundLookupManager:
    """
    Coordinates slow tool calls so Master never waits if he speaks back:
    - Holds at most one active foreground wait (`_active_wait`) that can be
      preempted in <100 ms when Master sends a new utterance.
    - Keeps preempted lookups running in `_executor`, collects their real
      results into `_ready`, and invokes an optional completion callback.
    """

    def __init__(
        self,
        max_workers: int = 4,
        progress_thresholds: Tuple[float, ...] = PROGRESS_THRESHOLDS_S,
        poll_slice_s: float = POLL_SLICE_S,
        clock: Callable[[], float] = time.time,
        on_background_complete: Optional[Callable[[LookupJob], None]] = None,
    ):
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="bg-lookup")
        # Builds take minutes; on their own pool a lookup Master is waiting on never queues behind them (R6).
        self._bg_executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="bg-build")
        self._preempt_pending = False
        self._lock = threading.RLock()
        self._active_wait: Optional[LookupJob] = None
        self._running: Dict[str, LookupJob] = {}
        self._ready: List[LookupJob] = []
        self._delivered: List[LookupJob] = []
        self._turn_active = 0
        self._turn_person = "master"
        self.progress_thresholds = progress_thresholds
        self.poll_slice_s = poll_slice_s
        self.clock = clock
        self.on_background_complete = on_background_complete

    # ---- Turn activity tracking (used to avoid firing proactive SSE mid-turn) ----
    def enter_turn(self, person: str = "master") -> None:
        with self._lock:
            self._turn_active += 1
            self._turn_person = person or "master"

    def exit_turn(self) -> None:
        with self._lock:
            self._turn_active = max(0, self._turn_active - 1)
            if self._turn_active == 0:
                self._preempt_pending = False           # never carried into the next turn

    @property
    def is_turn_active(self) -> bool:
        with self._lock:
            return self._turn_active > 0

    # ---- Preemption when Master speaks back ----
    def preempt_active(self, person: str = "master") -> Optional[str]:
        """If a turn is currently waiting on a slow tool, detach it to the background right now. The owner may detach
        anyone's wait (it carries on for them); a guest only their own."""
        person = person or "master"
        with self._lock:
            job = self._active_wait
            if job is not None and person != "master" and job.for_whom != person:
                return None
            if job is None:
                if self._turn_active > 0 and (person == "master" or person == self._turn_person):
                    # He spoke while the turn was still thinking: its lookup, when it starts, goes to the background
                    # at once instead of holding his new turn behind it (review R0).
                    self._preempt_pending = True
                return None
            job.preempt_event.set()
            return job.lookup_id

    def has_active_wait(self) -> bool:
        with self._lock:
            return self._active_wait is not None

    def start_background(
        self,
        tool_name: str,
        query: str,
        fn: Callable[[], Dict[str, Any]],
        *,
        transcript: str = "",
        tool_what: str = "",
        for_whom: str = "master",
    ) -> LookupJob:
        """Starts a longer job directly in the background worker without holding the foreground turn."""
        label = _human_tool_label(tool_name, tool_what)
        started = self.clock()
        future = self._bg_executor.submit(fn)
        job = LookupJob(
            lookup_id=f"lk-{uuid.uuid4().hex[:10]}",
            tool_name=tool_name,
            tool_label=label,
            query=query,
            transcript=transcript,
            started_at=started,
            future=future,
            backgrounded=True,
            for_whom=for_whom or "master",
        )
        with self._lock:
            self._running[job.lookup_id] = job
        future.add_done_callback(lambda _f, j=job: self._on_bg_done(j))
        return job

    # ---- Run a slow tool with think-aloud updates and instant preemption ----
    def run_interruptible(
        self,
        tool_name: str,
        query: str,
        fn: Callable[[], Dict[str, Any]],
        *,
        transcript: str = "",
        tool_what: str = "",
        lead_in: str = "",
        on_event: Optional[Callable[[Dict[str, Any]], None]] = None,
        allow_preempt: bool = True,
        for_whom: str = "master",
    ) -> Tuple[str, Any]:
        """
        Runs `fn()` on the background executor while:
        - Streaming natural think-aloud tag lines to `on_event` if Master stays quiet.
        - Watching `preempt_event` so if Master speaks back, we return ("backgrounded", job)
          immediately while `fn()` finishes cleanly in the background.
        Returns:
          ("done", result_dict)         if it finished while Master waited
          ("backgrounded", LookupJob)   if Master spoke back and preempted the wait
        """
        lines = think_aloud_lines(tool_name, query=query, tool_what=tool_what, lead_in=lead_in)
        label = _human_tool_label(tool_name, tool_what)
        if on_event and lines:
            try:
                on_event({"event": "stall", "text": lines[0], "kind": "opening", "tool": tool_name})
            except Exception as e:
                print(f"[bg-lookup] failed to emit opening stall: {e}", flush=True)

        started = self.clock()
        future = self._executor.submit(fn)
        job = LookupJob(
            lookup_id=f"lk-{uuid.uuid4().hex[:10]}",
            tool_name=tool_name,
            tool_label=label,
            query=query,
            transcript=transcript,
            started_at=started,
            future=future,
            for_whom=for_whom or "master",
        )

        if allow_preempt:
            with self._lock:
                self._active_wait = job
                if self._preempt_pending:
                    self._preempt_pending = False
                    job.preempt_event.set()

        next_stage = 0
        try:
            while True:
                if future.done():
                    with self._lock:
                        if self._active_wait is job:
                            self._active_wait = None
                    try:
                        res = future.result()
                    except Exception as e:
                        res = {"error": f"{tool_name} failed: {type(e).__name__}: {e}", "_tool": tool_name}
                    job.result = res
                    job.finished_at = self.clock()
                    return "done", res

                if allow_preempt and job.preempt_event.is_set():
                    with self._lock:
                        if self._active_wait is job:
                            self._active_wait = None
                        job.backgrounded = True
                        self._running[job.lookup_id] = job
                    future.add_done_callback(lambda _f, j=job: self._on_bg_done(j))
                    if on_event:
                        try:
                            on_event({
                                "event": "backgrounded",
                                "lookup_id": job.lookup_id,
                                "tool": tool_name,
                                "label": label,
                                "query": query,
                                "text": f"Keeping {label} running in the background so I can answer you first.",
                            })
                        except Exception as e:
                            print(f"[bg-lookup] failed to emit backgrounded event: {e}", flush=True)
                    return "backgrounded", job

                # Emit gentle, spaced think-aloud progress tag lines if Master stays quiet
                elapsed = self.clock() - started
                if next_stage < len(self.progress_thresholds) and elapsed >= self.progress_thresholds[next_stage]:
                    line_idx = min(next_stage + 1, len(lines) - 1)
                    next_stage += 1
                    if on_event and line_idx > 0:
                        try:
                            on_event({
                                "event": "stall",
                                "text": lines[line_idx],
                                "kind": "progress",
                                "tool": tool_name,
                                "elapsed_s": round(elapsed, 1),
                            })
                        except Exception as e:
                            print(f"[bg-lookup] failed to emit progress stall: {e}", flush=True)

                job.preempt_event.wait(timeout=self.poll_slice_s)
        finally:
            with self._lock:
                if self._active_wait is job:
                    self._active_wait = None

    def _on_bg_done(self, job: LookupJob) -> None:
        now = self.clock()
        try:
            res = job.future.result()
            job.result = res if isinstance(res, dict) else {"output": res}
            if isinstance(job.result, dict) and job.result.get("error"):
                job.error = str(job.result["error"])
        except Exception as e:
            job.error = f"{type(e).__name__}: {e}"
            job.result = {"error": job.error, "_tool": job.tool_name}
        job.finished_at = now
        with self._lock:
            self._running.pop(job.lookup_id, None)
            self._ready.append(job)
            self._prune_locked(now)
        cb = self.on_background_complete
        if cb is not None:
            try:
                cb(job)
            except Exception as e:
                print(f"[bg-lookup] completion callback failed for {job.lookup_id}: {e}", flush=True)

    def _prune_locked(self, now: float) -> None:
        cut = now - KEEP_FINISHED_S
        self._ready = self._ready[-MAX_KEPT:]       # not yet told: kept for his next turn, however long that takes (R4)
        self._delivered = [j for j in self._delivered if (j.finished_at or now) >= cut][-MAX_KEPT:]

    # ---- Prompt visibility & atomic claim/delivery ----
    def snapshot_for_prompt(self, now: Optional[float] = None, person: str = "master",
                            name: str = "Master") -> Tuple[str, List[str]]:
        """
        Returns (xml_block, ready_ids_shown): only the lookups made for `person`, who is called `name` in it.
        Caller should pass `ready_ids_shown` to `mark_delivered()` once the reply using them succeeds.
        """
        now = self.clock() if now is None else now
        person = person or "master"
        with self._lock:
            self._prune_locked(now)
            running = [j for j in self._running.values() if j.for_whom == person]
            ready = [j for j in self._ready if not j.delivered and j.for_whom == person]

        if not running and not ready:
            return "", []

        lines: List[str] = []
        ready_ids: List[str] = []
        for j in running[:3]:
            age = max(1, int(now - j.started_at))
            lines.append(
                f'  <lookup status="in_progress" tool="{escape(j.tool_name)}" started="{age}s ago">'
                f'Still checking {escape(j.tool_label)} for "{escape(j.query)}" in the background while you talk to '
                f"{escape(name)}. Answer {escape(name)}'s current message FIRST; do not invent any results yet.</lookup>"
            )
        for j in ready[:3]:
            ready_ids.append(j.lookup_id)
            age = max(1, int(now - (j.finished_at or now)))
            payload_str = json.dumps(j.result, ensure_ascii=False, default=str)[:3200]
            lines.append(
                f'  <lookup status="finished" tool="{escape(j.tool_name)}" finished="{age}s ago" '
                f'query="{escape(j.query)}">{escape(payload_str)}</lookup>'
            )

        note = (
            ("Background lookups you started earlier while keeping Master first priority. " if person == "master" else
             f"Background lookups you started earlier for {name}, keeping {name} first priority. ") +
            f"For any lookup with status='finished', share the real findings naturally alongside answering {name}'s "
            "latest message (never fabricate beyond what is written here). "
            f"For status='in_progress', prioritize what {name} just said — do NOT repeat that it's still running "
            f"unless {name} asks about it."
        )
        return f"<background_lookups note='{note}'>\n" + "\n".join(lines) + "\n</background_lookups>", ready_ids

    def mark_delivered(self, lookup_ids: List[str]) -> None:
        if not lookup_ids:
            return
        ids = set(lookup_ids)
        with self._lock:
            still_ready = []
            for j in self._ready:
                if j.lookup_id in ids:
                    j.delivered = True
                    self._delivered.append(j)
                else:
                    still_ready.append(j)
            self._ready = still_ready
            self._prune_locked(self.clock())

    def claim_proactive(self, lookup_id: str, outcome: str = "claim", person: str = "master") -> Dict[str, Any]:
        """
        Browser claims a `BACKGROUND_RESULT` SSE push so only one open tab speaks it
        and the next turn won't repeat it. `outcome='not_now'` leaves it undelivered
        so the next reply can weave it in naturally.
        """
        with self._lock:
            job = next((j for j in self._ready if j.lookup_id == lookup_id), None)
            if job is None:
                return {"ok": True, "spoken": False, "reason": "already_delivered_or_missing"}
            if job.for_whom != (person or "master"):
                return {"ok": False, "spoken": False, "reason": "not_yours"}
            if outcome != "claim":
                return {"ok": True, "spoken": False, "reason": "deferred"}
            if job.delivered:
                return {"ok": True, "spoken": False, "reason": "already_claimed"}
            job.delivered = True
            self._ready = [j for j in self._ready if j.lookup_id != lookup_id]
            self._delivered.append(job)
            self._prune_locked(self.clock())
            return {"ok": True, "spoken": True, "lookup_id": lookup_id}

    def state(self) -> Dict[str, Any]:
        now = self.clock()
        with self._lock:
            self._prune_locked(now)
            return {
                "active_wait": self._active_wait.to_dict(now) if self._active_wait else None,
                "running": [j.to_dict(now) for j in self._running.values()],
                "ready": [j.to_dict(now) for j in self._ready],
                "delivered": [j.to_dict(now) for j in self._delivered[-5:]],
            }
