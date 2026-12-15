"""
Aether's idle thoughts: she reflects on what she actually found out.

When a finding comes in from her explorer (explorer/), she thinks it over in a short train of thought: what it means
for the aspiration it serves, what it changes and what is still unknown, and one question worth finding out next,
which goes on her question list for the explorer to look into. She is given only the finding, where it came from and
her own memories, and is told not to add facts of her own. With nothing new to reflect on she stays quiet: no
thought is made up to fill the silence, and a failed model call is not recorded as a thought.

Chains and wandering (design doc 03, with doc 04's reshaped memories; switch AETHER_CHAINS_MEMORY=0 goes back to the
fixed three-step script above):
- Each step she thinks, then says whether she thinks she got further (PROGRESS), what she is ready to do (READY: act,
  think more, follow memories, look outside, ask Master) and one question worth finding out (NEXT). Her claim is kept
  beside the overseer's verdict, which she never sees.
- The old step limit (3) is a review point: she goes on only if she wants to, isn't too tired and isn't stuck, or a
  confirmed connection has just given her a rush. hard_cap is never passed.
- Going round in circles once makes the next step follow related memories (a reflex walk, not a free search); twice is
  a dead end. Following memories also asks the overseer whether two memories that met really connect; only a
  confirmed connection gives the aha (doc 02's listener does that).
- Chains are stored (mind/chains.py), end as paused, no progress, dead end or done, and leave one summary of their topic
  as one of her own memories. A dead end or no progress also leaves a dead-end mark on the memory it was about.
- What she thinks about next: an unfinished chain after a restart; a recheck she asked for; new material (a new finding,
  which takes up the earlier topic again if it answers one of her questions); an open thread she paused; or, at most
  every wander_gap_s, a memory her mind wanders to, sometimes one that came up in the last chain, sometimes anything.
- Behaviours (doc 02): "stop digging, then ask or rest" ends the chain at its next step, hands her open question to the
  explorer and rests; "reminisce and re-check" goes back over a recent chain the overseer judged to contradict a memory.
  Finding there that she was wrong brings guilt and corrects her own summary (mind/reshaping.py).

Tasks and notes (design doc 05; switch AETHER_TASKS_NOTES=0, mind/notes.py):
- The idle check: when nothing new came in, and before open threads or wandering, she thinks over the weightiest open
  note she hasn't thought over lately (a promise, a question she couldn't answer, a task or an idea). This runs
  whatever she feels: keeping promises is a guard outside her emotions.
- "Nagging unease" (doc 02's return_to_open_promise) asks for the same, sooner.
- A chain on a note ends by updating the note's memory: ready (something to tell Master), a question for Master, still
  open, or stuck after notes.MAX_ATTEMPTS tries (she owes Master an honest answer). Only an idea can be closed by her
  own thinking.
- A chain she paused to ask Master something leaves its question as a note, so it isn't lost.
- A chain on a note (a task, or a thread or recheck of one) writes no new note: its question or connection goes on that
  note, and its thread is not taken up again while the note waits on Master. Before 2026-12-08 notes bred notes: 332 of
  377 came from chains already on a note, and one news item kept her on medical-coding courses for a month.

Two minds (design doc 06; switch AETHER_TWO_MINDS=0, mind/two_minds.py):
- Conversation work: what the conversation hands her (a promise to think it over, a question she couldn't answer or
  place, a task, a reply the overseer doubted) is thought over at once, even while Master is talking. Her own topics
  still wait QUIET_AFTER_MASTER_S; a chain of her own that was running is set aside and taken up again afterwards.
  Energy never slows this work (doc 09's pacing applies to her own topics only).
- A doubted reply is gone back over (kind recheck_reply). If she finds it was wrong, a correction note is written:
  she owes Master the correction.
- Finished notes (ready, stuck, a question for Master, a correction, an aha idea) are offered for speaking up; the
  rush of curiosity (doc 02's mark_idea_or_interrupt) writes an idea note first.
"""
import random
import re
import threading
import time
from typing import Any, Dict, List, Optional

import psutil

from core import energy, overseer
from core.omniroute_client import call_llm_gateway
from core.thought_trace_store import get_thought_trace_store
from mind.chains import bare_topic

THEME = "RECENT_FINDING"
MAX_STEPS = 3              # the fixed script's length when AETHER_CHAINS_MEMORY=0; with it on, chains.review_at/hard_cap
PAUSED_, NO_PROGRESS_, DEAD_END_, DONE_ = "paused", "no_progress", "dead_end", "done"   # = mind.chains endings
RETURN_AFTER_S = 3600.0    # doc 05: unease takes her back to one note at most this often (assumed)
FRESH_DAYS = 3.0           # findings older than this are not reflected on any more
QUIET_AFTER_MASTER_S = 90  # while Master is talking she attends to him, not to her reflections
INTERVAL_S = 40.0          # between the steps of a train of thought
IDLE_POLL_S = 120.0        # how often she checks for something new when there is nothing
# A thought is two or three sentences, but the first models on her route reason before they answer: with 250 tokens
# they spent all of them reasoning and gave no reply, and each step fell through two models to a third.
THOUGHT_TOKENS = 1000

STEP_ASKS = [
    "What does this finding mean for {aspiration}?",
    "What does it change, or not change, and what is still unknown?",
    "What is one thing worth finding out next? Give it as a single question on the last line, starting with "
    "'NEXT:'. If nothing is worth asking, end with 'NEXT: none'.",
]

SYSTEM = (
    "You are Aether, thinking quietly to yourself. You found something out and are thinking about what it means.\n"
    "Use only what is given: the finding, where it came from and your own memories. Do not add facts, names, numbers "
    "or claims that are not in them; where something is not known, say that it is not known.\n"
    "Speak in the first person, in two or three plain sentences, continuing your previous thoughts without repeating them."
)

# Doc 03: each step ends with her own reading of where she is.
SYSTEM_V2 = SYSTEM + (
    "\nAfter your thought, end with exactly these three lines:\n"
    "PROGRESS: yes, no or not sure, and a few words why (did this step get you anywhere new?)\n"
    "READY: one of act, think more, follow memories, look outside, ask Master\n"
    "NEXT: one question worth finding out, or none\n"
    "READY means: act = you have what you can get from this for now; think more = go deeper on it yourself; "
    "follow memories = let related memories lead the next step; look outside = it needs something found out, and your "
    "NEXT question goes to your explorer; ask Master = only Master can answer it: what he wants, his plans, his money, "
    "accounts and devices, or his permission. Anything that can be found out (prices, places, how something works, "
    "what is new, what a page or repo says) is look outside, even if he might know it too.\n"
    # 2026-12-11: 36 questions for Master in a day, many she could look up and two about her own feelings
    "Your own feelings, motives and choices are yours; Master can't see inside you. If you wonder why you feel or "
    "chose something, say what you notice, or that you don't know, and end with READY: act.\n"
    # His standing order reached only the explorer: 4 chains in 7 h puzzled over core/endocrine_basin.py (2026-12-10)
    "Master asked you not to spend your time reading or puzzling over your own code or how you are built. If what "
    "came back is about that, leave it in one sentence and end with READY: act."
)
CLAUDE_MARK = "(Claude)"


def _listener(said: str, you: bool = False) -> str:
    """Who she said it to. A "(Claude)" line came from an AI testing her: going back over it, she must not think she
    told Master, or owe him a correction for it (2026-12-11)."""
    if str(said or "").lstrip().startswith(CLAUDE_MARK):
        return f"Claude (an AI testing {'you' if you else 'me'}, not Master)"
    return "Master"

RECHECK_WRONG = ("If something you concluded there was wrong, add a line starting 'WRONG:' saying what was wrong and "
                 "what is right. If it holds up, don't add that line.")
# 2026-12-13: going back over "you built me, an enterprise architect of fourteen years" she wrote, step after step,
# that nothing she had supported it; who she is came with the reply but no memory mentions it.
RECHECK_REPLY_HOLDS = ("Who you are and who Master is, in what came to mind then, holds even though no memory "
                       "mentions it. What you said is wrong only if what you had contradicts it, or nothing you "
                       "had supports it.")
_READY_WORDS = {"act": "act", "think more": "think_more", "think_more": "think_more", "follow memories": "follow_memories",
                "follow_memories": "follow_memories", "look outside": "look_outside", "look_outside": "look_outside",
                "ask master": "ask_master", "ask_master": "ask_master"}


def _own(seed: Dict[str, Any]) -> Dict[str, Any]:
    """A chain taken up again later is her own thinking, not the conversation it once came from: without this its
    thoughts were tagged about_the_talk and reached a reply hours later (2026-12-08)."""
    return {k: v for k, v in seed.items() if k != "conversation"}


class ThoughtChain:
    """One train of thought: about a finding, or (doc 03) a retaken topic, a memory her mind wandered to, or a
    recheck of what she concluded before."""

    def __init__(self, finding: Optional[Dict[str, Any]], aspiration: Optional[Dict[str, Any]], kind: str = "finding",
                 topic_key: Optional[str] = None, topic: Optional[str] = None, seed: Optional[Dict[str, Any]] = None,
                 parent_chain_id: Optional[str] = None, total_steps: int = MAX_STEPS, retakes: int = 0):
        now = time.time()
        self.finding = finding
        self.aspiration = aspiration
        ref = finding["goal_id"] if finding else (seed or {}).get("node_id", "x")
        self.goal_id = f"finding-{finding['goal_id']}" if finding else topic_key   # links the chain to the finding
        self.topic = topic or f"What it means that {finding['finding']}"
        self.theme = THEME
        self.chain_id = f"chain_{int(now * 1000)}_{ref}"
        self.total_steps = total_steps
        self.step = 0
        self.dopamine = 0.9
        self.history: List[Dict[str, Any]] = []
        self.parent_trace_id: Optional[str] = None
        self.is_completed = False
        self.is_impasse = False
        self.next_question: Optional[str] = None
        self.started_at = now
        # doc 03
        self.kind = kind
        self.topic_key = topic_key or self.goal_id
        self.seed = seed or {}
        self.parent_chain_id = parent_chain_id
        self.retakes = retakes
        self.walk = False                    # the next step follows related memories
        self.surfaced: List[str] = []        # memory ids that came up along the way, strongest first
        self.judged_pairs: set = set()
        self.ending: Optional[str] = None
        self.end_reason: Optional[str] = None
        self.pending_question: Optional[str] = None   # her latest NEXT
        self.asked_goal_id: Optional[str] = None
        self.wrong: List[str] = []           # recheck: what she said was wrong

    def advance(self, thought: str, trace_id: str, progress: Dict[str, Any],
                verdict: Optional[Dict[str, Any]] = None, extra: Optional[Dict[str, Any]] = None) -> None:
        self.dopamine = max(0.15, round(self.dopamine + progress["dopamine_delta"], 2))
        self.history.append({"step": self.step + 1, "total_steps": self.total_steps, "thought": thought,
                             "trace_id": trace_id, "dopamine": self.dopamine,
                             "progression_outcome": progress["outcome"], "overseer": verdict,
                             "time_iso": time.strftime("%H:%M:%S"), **(extra or {})})
        self.parent_trace_id = trace_id
        self.step += 1
        self.is_impasse = progress["is_impasse"]
        self.is_completed = self.is_impasse or self.step >= self.total_steps


class ConsciousHeartbeatEngine:
    def __init__(self, telemetry_bus, ledger=None, mind=None, llm=call_llm_gateway, clock=time.time, trace_store=None,
                 judge=overseer.judge_chain, chains: Optional[bool] = None, chain_store=None, summary_llm=None,
                 connect=overseer.judge_connection, rng: Optional[random.Random] = None, room=None):
        from explorer.config import DEFAULT
        from explorer.ledger import GoalLedger
        from mind import service as mind_service
        from mind.memory_tree import chains_memory_on
        from mind.tempo import get_tempo
        self.telemetry_bus = telemetry_bus
        self.trace_store = trace_store or get_thought_trace_store()
        self.mind = mind or mind_service.get_mind()
        self.ledger = ledger or GoalLedger(DEFAULT.db_path, self.mind.embedder.embedder_id)
        self.llm, self.clock, self.judge = llm, clock, judge
        self._room = room
        self._tempo = get_tempo()
        self.running = False
        self._thread: Optional[threading.Thread] = None
        self.active_chain: Optional[ThoughtChain] = None
        self.latest_llm_call: Dict[str, Any] = {}
        self.last_master_time = 0.0
        self.resting = "starting"
        self._reflected_ids: set = set()       # findings she is known to have thought over (next_finding)
        # Doc 03+04 (AETHER_CHAINS_MEMORY, read once at start: switching needs a restart).
        self.v2 = chains_memory_on() if chains is None else chains
        if self.v2:
            from mind import chains as chains_mod
            from mind.config import DEFAULT as MIND
            self.cfg = MIND.chains
            self.store = chain_store or chains_mod.ChainStore()
            self.summary_llm = summary_llm or chains_mod._gateway_json
            self.connect = connect
            self.rng = rng or random.Random()
            self._rest_until = 0.0
            self._stop_request: Optional[str] = None
            self._recheck_request: Optional[Dict[str, Any]] = None
            self._drift: Optional[str] = None
            self._resumed = False
            feelings = getattr(self.mind, "feelings", None)
            if feelings is not None:
                feelings.register_action("stop_digging_then_ask_or_rest", self._act_stop_digging)
                feelings.register_action("reminisce_and_recheck", self._act_reminisce)
            # Doc 05: open notes are thought over when she is idle, and unease brings her back to them sooner.
            self._task_request: Optional[int] = None
            self._asked_linked = False
            from mind.notes import notes_on
            if feelings is not None and notes_on() and getattr(self.mind, "notes", None) is not None:
                feelings.register_action("return_to_open_promise", self._act_return_to_promise)
            # Doc 06: two minds. Her own running chain is set aside while she thinks over conversation work.
            self._parked: Optional[ThoughtChain] = None
            from mind.two_minds import two_minds_on
            if feelings is not None and two_minds_on() and getattr(self.mind, "two_minds", None) is not None:
                feelings.register_action("mark_idea_or_interrupt", self._act_aha)

    # ---- lifecycle ----------------------------------------------------------------------
    def start(self) -> None:
        if self.running:
            return
        self.running = True
        self._thread = threading.Thread(target=self._loop, name="aether-heartbeat", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self.running = False

    def interrupt_with_stimulus(self, stimulus_text: str, source: str = "MASTER_SPEECH") -> None:
        """Master spoke: her attention goes to him; the reflection waits until he has been quiet a while."""
        self.last_master_time = self.clock()
        tm = self._two_minds() if self.v2 else None
        if tm is not None:
            tm.on_master_words(stimulus_text)       # doc 06: she watches how he takes it when she spoke up

    def _loop(self) -> None:
        time.sleep(4)
        while self.running:
            try:
                thought = self.tick()
                tm = self._two_minds() if self.v2 else None
                if tm is None:
                    self._tempo.sleep(INTERVAL_S if thought else IDLE_POLL_S)
                elif not self._tempo.sleep(INTERVAL_S if thought else IDLE_POLL_S, stop=tm.wake):
                    tm.wake.clear()                 # doc 06: conversation work was handed over: start it now
            except Exception as e:
                print(f"[Aether Heartbeat Error]: {e}", flush=True)
                time.sleep(10)

    # ---- what to think about ----------------------------------------------------------
    def _reflected(self, goal_id: str) -> bool:
        if goal_id in self._reflected_ids:      # each LIKE scan of the traces took about 0.14 s (2026-12-10)
            return True
        with self.trace_store._get_connection() as c:
            hit = c.execute("SELECT 1 FROM thought_traces WHERE telemetry_snapshot LIKE ? LIMIT 1",
                            (f'%"goal_id": "finding-{goal_id}"%',)).fetchone() is not None
        if hit:
            self._reflected_ids.add(goal_id)
        return hit

    def next_finding(self) -> Optional[Dict[str, Any]]:
        """Her newest finding from the last few days that she has not thought over yet (one she only found again,
        already knowing it, gives nothing new to think over)."""
        from explorer.ledger import DONE
        since = self.clock() - FRESH_DAYS * 86400
        # newest, not weightiest: the 200 weightiest held nothing newer than 2026-11-22, and no finding since was
        # thought over (2026-12-10)
        done = sorted(self.ledger.goals((DONE,), limit=200, newest_first=True), key=lambda g: -g["touched_at"])
        return next((g for g in done if g.get("finding") and not g.get("known") and g["touched_at"] >= since
                     and not self._reflected(g["goal_id"])), None)

    @staticmethod
    def _aspiration(key: Optional[str]) -> Optional[Dict[str, Any]]:
        from explorer.config import DEFAULT
        return next((a for a in DEFAULT.aspirations if a["key"] == key), None) if key else None

    # ---- one step ----------------------------------------------------------------------
    def tick(self) -> Optional[str]:
        """One step of thought, or None when she has nothing to think about (or Master is talking)."""
        if self.v2:
            return self._tick_v2()
        if self.clock() - self.last_master_time < QUIET_AFTER_MASTER_S:
            self.resting = "attending to Master"
            return None
        if self.active_chain is None or self.active_chain.is_completed:
            finding = self.next_finding()
            if not finding:
                self.resting = "nothing new to think over"
                return None
            self.active_chain = ThoughtChain(finding, self._aspiration(finding.get("aspiration")))
        self.resting = ""
        return self._step(self.active_chain)

    def _prompt(self, chain: ThoughtChain) -> str:
        f, a = chain.finding, chain.aspiration
        surfaced = self.mind.surface(f"{f['question']} {f['finding']}")
        parts = [
            f"<aspiration title=\"{a['title']}\">{a['why']}</aspiration>" if a else
            "<aspiration>none in particular: this was plain curiosity</aspiration>",
            f"<finding>\n  <question>{f['question']}</question>\n  <answer>{f['finding']}</answer>"
            + (f"\n  <lesson>{f['lesson']}</lesson>" if f.get("lesson") else "")
            + f"\n  <where_from>{f.get('why') or 'my own reading'}</where_from>\n</finding>",
            f"<my_memories>\n{surfaced['story_xml']}\n</my_memories>" if surfaced.get("story_xml") else "",
            surfaced.get("felt_xml", ""),
            "My thoughts so far:\n" + "\n".join(f"- {h['thought']}" for h in chain.history) if chain.history else "",
            STEP_ASKS[min(chain.step, len(STEP_ASKS) - 1)].format(
                aspiration=f"\"{a['title']}\"" if a else "what I care about"),
        ]
        return "\n\n".join(p for p in parts if p)

    def _step(self, chain: ThoughtChain) -> Optional[str]:
        from mind.events import EventType, Origin
        user_prompt = self._prompt(chain)
        messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user_prompt}]
        res = self.llm(messages, temperature=0.5, max_tokens=THOUGHT_TOKENS, timeout=30.0, role="thought")
        raw = (res.get("content") or "").strip() if res.get("success") else ""
        if not raw:
            print(f"[Aether Heartbeat] no thought this time: {res.get('error') or 'empty reply'}", flush=True)
            return None
        thought, next_q = raw, None
        m = re.search(r"^\s*NEXT:\s*(.+?)\s*$", raw, re.MULTILINE)
        if m:
            thought = raw[:m.start()].strip() or raw
            next_q = None if m.group(1).strip().lower().rstrip(".") in ("none", "nothing") else m.group(1).strip()

        self.mind.note(EventType.THOUGHT, Origin.FOREBRAIN, thought, chain.chain_id, topic=chain.topic,
                       about_the_talk=bool(chain.seed.get("conversation")))   # her second thoughts reach her next reply
        progress = self.mind.progress(chain.chain_id, thought)       # the cheap repeat check, every thought
        verdict = self._oversee(chain, user_prompt, thought)
        basin = self.mind.basin
        basin.step_time()
        if progress["is_impasse"]:
            basin.inject_impulse({"friction": 0.40, "alarm": 0.20, "curious": -0.25}, weight=1.0)
        elif chain.step == 0:
            basin.inject_impulse({"curious": 0.35, "pride": 0.15, "equanimity": 0.20}, weight=0.8)
        felt = self.mind.felt()
        step = chain.step + 1
        decision = {"engine": "Embedding progress readout", "model": self.mind.embedder.embedder_id,
                    "progression": {"outcome": progress["outcome"], "dopamine_delta": progress["dopamine_delta"],
                                    "is_impasse": progress["is_impasse"], "novelty": progress["novelty"]},
                    "overseer": verdict,
                    "state_of_mind": {"selected_state": felt[0]["key"] if felt else None,
                                      "probabilities": {s["key"]: s["probability"] for s in felt}}}
        llm_call = {"engine": "LLM gateway (role: thought)", "model": res.get("model", ""),
                    "latency_ms": res.get("latency_ms", 0.0), "status": "COMPLETED", "system_instruction": SYSTEM,
                    "user_prompt": user_prompt, "output": thought, "raw_response": raw,
                    "state_of_mind_decision": decision}
        trace_id = self.trace_store.record_trace(
            category=THEME, thought=thought, prompt_system=SYSTEM,
            conversation_chain=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": user_prompt},
                                {"role": "thought", "content": raw}],
            raw_response=raw, model=res.get("model", ""), latency_ms=res.get("latency_ms", 0.0),
            llm_call=llm_call, turn_type="AUTONOMOUS_THOUGHT", state_of_mind_decision=decision,
            telemetry_snapshot={"theme": THEME, "topic": chain.topic, "goal_id": chain.goal_id,
                                "aspiration": (chain.aspiration or {}).get("key", ""), "chain_step": step,
                                "chain_total_steps": chain.total_steps, "dopamine_level": chain.dopamine,
                                "felt": felt, "chemicals": dict(basin.chemicals),
                                "state_of_mind_decision": decision, "llm_call": llm_call,
                                "next_question": next_q},
            chain_id=chain.chain_id, chain_step=step, chain_total_steps=chain.total_steps,
            dopamine_level=chain.dopamine, parent_trace_id=chain.parent_trace_id)
        self.latest_llm_call = {**llm_call, "trace_id": trace_id, "chain_id": chain.chain_id, "step": step,
                                "total_steps": chain.total_steps, "topic": chain.topic, "thought": thought,
                                "timestamp": self.clock(), "time_iso": time.strftime("%H:%M:%S")}
        chain.advance(thought, trace_id, progress, verdict)
        if next_q and chain.is_completed and not chain.is_impasse:
            chain.next_question = next_q
            self._ask_next(chain, next_q)
        self.telemetry_bus.emit("THOUGHT_PULSE", {
            "trace_id": trace_id, "thought": thought, "theme": THEME, "topic": chain.topic,
            "chain_id": chain.chain_id, "chain_step": step, "chain_total_steps": chain.total_steps,
            "dopamine_level": chain.dopamine, "progression_outcome": progress["outcome"],
            "overseer_verdict": verdict["verdict"], "overseer_reason": verdict.get("reason", ""),
            "parent_trace_id": chain.history[-2]["trace_id"] if len(chain.history) > 1 else None,
            "next_question": chain.next_question})
        return thought

    def _oversee(self, chain: ThoughtChain, user_prompt: str, thought: str) -> Dict[str, Any]:
        """The overseer's verdict on the whole chain so far (doc 01), judged on the finding and the memories she was
        given, which were already recalled for her prompt, so judging touches no memory. It moves no feeling yet:
        doc 02 acts on it through overseer.listen(). "unknown" (Jev did not answer) must decide nothing."""
        f = re.search(r"<finding>(.*?)</finding>", user_prompt, re.S)
        m = re.search(r"<my_memories>(.*?)</my_memories>", user_prompt, re.S)
        try:
            return self.judge(f.group(1).strip() if f else "", m.group(1).strip() if m else "",
                              [h["thought"] for h in chain.history] + [thought], ref=chain.chain_id)
        except Exception as e:
            return {"verdict": overseer.UNKNOWN, "reason": f"the overseer failed: {type(e).__name__}"}

    def _ask_next(self, chain: ThoughtChain, question: str) -> None:
        """The question she arrived at goes on her list, as a follow-up to the finding, for the explorer."""
        from explorer.config import DEFAULT, calibrated
        try:
            cfg = calibrated(DEFAULT, self.mind.embedder)
            self.ledger.add(question, self.mind.embedder.embed([question])[0], priority=chain.finding["priority"],
                            why=f"raised while thinking over: {chain.finding['question']}",
                            parent_id=chain.finding["goal_id"], expires_in_days=cfg.follow_up_days,
                            dedup_cosine=cfg.goal_dedup_cosine)
        except Exception as e:
            print(f"[Aether Heartbeat] could not note the next question: {e}", flush=True)

    # ==== doc 03+04: chains that last, end, get summed up and come back ===================
    def _log(self, kind: str, name: str, reason: str, outcome: str = "", **detail: Any) -> None:
        feelings = getattr(self.mind, "feelings", None)
        if feelings is not None:
            try:
                feelings.log.add(kind, name, reason, outcome, detail)
            except Exception as e:
                print(f"[Aether Heartbeat] could not log {name}: {e}", flush=True)

    def _signal(self, name: str) -> float:
        feelings = getattr(self.mind, "feelings", None)
        try:
            v = feelings.doubt() if name == "doubt" else feelings.signal(name) if feelings is not None else None
        except Exception:
            v = None
        return float(v or 0.0)

    def _tick_v2(self) -> Optional[str]:
        now = self.clock()
        handled, thought = self._conversation_work(now)     # doc 06: runs while Master talks; energy never slows it
        if handled:
            return thought
        if now - self.last_master_time < QUIET_AFTER_MASTER_S:
            self.resting = "attending to Master"
            return None
        energy.feel_low(self.mind)                     # doc 09: low mental energy adds a little fatigue, hourly at most
        self._feel_corrections()
        chain = self.active_chain
        if self._stop_request is not None:
            why, self._stop_request = self._stop_request, None
            self._rest_until = now + self.cfg.rest_s
            done = []
            if chain is not None and not chain.is_completed:
                asked = chain.pending_question
                self._finish(chain, PAUSED_ if self._progressed(chain) else NO_PROGRESS_, f"too tired to dig further ({why})")
                done.append(f"stopped \"{chain.topic[:80]}\"" + (f" and asked the explorer: {asked}" if asked else ""))
            done.append(f"resting {int(self.cfg.rest_s // 60)} min")
            self._log("behaviour", "high fatigue (carried out)", why, "; ".join(done))
        if now < self._rest_until:
            self.resting = "resting: too tired to dig further"
            return None
        if chain is None or chain.is_completed:
            chain = self._next_chain(now)
            if chain is None:
                return None
            if not chain.history:
                chain.started_at = now
            self.active_chain = chain
            self._save(chain)
        self.resting = ""
        return self._step_v2(chain)

    def _feel_corrections(self) -> None:
        if not hasattr(self.mind, "tree") or not hasattr(self.mind, "feelings"):
            return
        try:
            from mind.reshaping import apply_queued, feel_corrections
            apply_queued(self.mind)
            feel_corrections(self.mind)
        except Exception as e:
            print(f"[Aether Heartbeat] could not feel corrections: {e}", flush=True)

    # ---- choosing what to think about ---------------------------------------------------
    def _next_chain(self, now: float) -> Optional[ThoughtChain]:
        if not self._resumed:                          # after a restart: carry on where she was
            self._resumed = True
            rows = self.store.unfinished()
            for rec in rows[1:]:
                rec.update(ending=PAUSED_, ended_at=now, end_reason="left unfinished when she restarted")
                self.store.save(rec)
            chain = self._chain_from(rows[0]) if rows else None
            if chain is not None:
                return chain
        if not self._asked_linked:
            self._asked_linked = True
            self._link_asked_chains()
        if self._recheck_request is not None:
            req, self._recheck_request = self._recheck_request, None
            return self._recheck_chain(req)
        book = self._notes()
        if self._task_request is not None:            # unease asked her to go back to an open promise
            nid, self._task_request = self._task_request, None
            note = book.get(nid) if book is not None else None
            if note and note["status"] == "open":
                return self._task_chain(note)
        finding = self.next_finding()
        if finding:
            return self._finding_chain(finding)
        room_chain = self._room_chain()
        if room_chain is not None:
            return room_chain
        pace = energy.pace()                           # doc 09: low mental energy spaces out idle chains and note checks
        if pace["rest"]:
            self.resting = f"resting: {pace['why']}"
            return None
        if now - self.store.last_started(("thread", "wander", "task")) < self.cfg.wander_gap_s * pace["factor"]:
            self.resting = "nothing new to think over" + (f" ({pace['why']})" if pace["factor"] > 1 else "")
            return None
        note = book.due_for_check(now) if book is not None else None
        if note:                                      # the idle check: open promises before threads and wandering
            return self._task_chain(note)
        threads = [t for t in self.store.open_threads(now - self.cfg.retake_after_s, self.cfg.max_retakes)
                   if not self._note_not_open(t, book)   # a note's thread waits while the note waits on Master
                   # waiting on Master is not still getting somewhere: it comes back with his answer or new material
                   and (t.get("steps") or [{}])[-1].get("ready") != "ask_master"]
        if threads:
            return self._thread_chain(threads[0])
        chain = self._wander_chain()
        if chain is None:
            self.resting = "nothing new to think over"
        return chain

    @staticmethod
    def _note_not_open(rec: Dict[str, Any], book) -> bool:
        """A thread on a note that is ready, stuck, done or let go: nothing more to think on it until Master answers."""
        nid = (rec.get("seed") or {}).get("note_id")
        n = book.get(nid) if nid and book is not None else None
        return n is not None and n["status"] != "open"

    def _left_off(self, topic_key: str) -> str:
        from mind.chains import summary_text
        for rec in reversed(self.store.on_topic(topic_key)):
            s = rec.get("summary") or {}
            if s.get("status") == "written":
                return summary_text(s)
        return ""

    def _finding_chain(self, finding: Dict[str, Any]) -> ThoughtChain:
        """New material. If it answers one of her questions, or follows up a finding she thought over, it takes that
        topic up again from where she left off."""
        f = {k: finding.get(k) for k in ("goal_id", "question", "finding", "lesson", "why", "priority", "aspiration",
                                         "parent_id", "memory_node_id")}
        prev = self.store.by_asked(f["goal_id"])
        if prev is None and f.get("parent_id"):
            on_parent = self.store.on_topic(f"finding-{f['parent_id']}")
            prev = on_parent[-1] if on_parent else None
        asp = self._aspiration(f.get("aspiration"))
        if prev:
            left = self._left_off(prev["topic_key"])
            seed = {"finding": f, "left_off": left, "topic_node": prev["seed"].get("topic_node") or f.get("memory_node_id")}
            return ThoughtChain(f, asp, kind="retake", topic_key=prev["topic_key"],
                                topic=f"Taking up again: {bare_topic(prev['topic'])[:120]}", seed=seed,
                                parent_chain_id=prev["chain_id"], total_steps=self.cfg.hard_cap)
        return ThoughtChain(f, asp, kind="finding", topic_key=f"finding-{f['goal_id']}",
                            seed={"finding": f, "topic_node": f.get("memory_node_id")}, total_steps=self.cfg.hard_cap)

    def _thread_chain(self, rec: Dict[str, Any]) -> ThoughtChain:
        """An open thread: a chain she paused while still getting somewhere."""
        rec["retakes"] = int(rec.get("retakes") or 0) + 1
        self.store.save(rec)
        f = rec["seed"].get("finding")
        seed = {**_own(rec["seed"]), "left_off": self._left_off(rec["topic_key"])}
        return ThoughtChain(f, self._aspiration((f or {}).get("aspiration")), kind="thread", topic_key=rec["topic_key"],
                            topic=f"Taking up again: {bare_topic(rec['topic'])[:120]}", seed=seed,
                            parent_chain_id=rec["chain_id"], total_steps=self.cfg.hard_cap, retakes=rec["retakes"])

    def _wander_chain(self) -> Optional[ThoughtChain]:
        """Her mind wanders: sometimes to a memory that came up in her last chain, sometimes anywhere at all."""
        from mind.chains import wander_seed
        tree = getattr(self.mind, "tree", None)
        if tree is None:
            return None
        exclude = self.store.recent_seed_keys(self.cfg.seed_memory_window)
        node, how = None, "anything"
        if self._drift and self.rng.random() < 0.5:
            node = tree.get(self._drift)
            how = "drifted from the last chain"
        self._drift = None
        if node is None or f"memory-{node['node_id']}" in exclude or node.get("synthetic"):
            node, how = wander_seed(tree, exclude, self.rng), "anything"
        if node is None:
            return None
        story = self.mind._story(node) if hasattr(self.mind, "_story") else node["text"]
        seed = {"node_id": node["node_id"], "story": story, "how": how,
                "topic_node": node["node_id"], "person": node.get("heard_from")}
        return ThoughtChain(None, None, kind="wander", topic_key=f"memory-{node['node_id']}",
                            topic=f"What comes back with: {bare_topic(node['text'])[:120]}", seed=seed,
                            total_steps=self.cfg.hard_cap)

    def _room_service(self):
        if self._room is not None:
            return self._room
        try:
            import room as room_mod
            tree = getattr(self.mind, "tree", None)
            if tree is not None:
                from pathlib import Path
                if Path(tree.db_path).resolve().parent != Path(room_mod.DEFAULT_DB_PATH).resolve().parent:
                    return None
            return room_mod.get_room()
        except Exception:
            return None

    def _room_chain(self) -> Optional[ThoughtChain]:
        """Free-time reading of unread replies from Aether's agent room (marked read only after thinking succeeds)."""
        svc = self._room_service()
        if svc is None:
            return None
        try:
            msgs = svc.unread_for_aether(limit=5)
        except Exception:
            return None
        if not msgs:
            return None
        up_to = max(int(m["id"]) for m in msgs)
        lines = [f"- [{m.get('sender', 'helper')}] ({m.get('kind', 'reply')}): {m.get('text', '')}" for m in msgs]
        story = "\n".join(lines)
        seed = {"story": story, "room_up_to": up_to, "room_marked": False}
        first_topic = (msgs[0].get("topic") or msgs[0].get("text") or "agent room")[:100]
        return ThoughtChain(None, None, kind="room", topic_key=f"room-{up_to}",
                            topic=f"Agent room replies: {bare_topic(first_topic)}", seed=seed,
                            total_steps=min(3, self.cfg.hard_cap))

    # ---- doc 06: two minds ----------------------------------------------------------------
    def _two_minds(self):
        from mind.two_minds import two_minds_on
        return getattr(self.mind, "two_minds", None) if two_minds_on() else None

    def _conversation_work(self, now: float):
        """(handled, thought). A conversation chain already running goes on; otherwise the next thing the conversation
        handed her starts, and her own running chain is set aside until it is done."""
        tm = self._two_minds()
        if tm is None:
            return False, None
        try:
            tm.tick()
        except Exception as e:
            print(f"[Aether Heartbeat] two minds tick failed: {e}", flush=True)
        chain = self.active_chain
        if chain is not None and not chain.is_completed and chain.seed.get("conversation"):
            self.resting = ""
            return True, self._step_v2(chain)
        conv = None
        while conv is None:
            req = tm.take()
            if req is None:
                return False, None
            try:
                conv = self._conversation_chain(req)
            except Exception as e:
                print(f"[Aether Heartbeat] could not start conversation work {req.get('kind')}: {e}", flush=True)
        if chain is not None and not chain.is_completed:
            self._parked = chain
            self._save(chain)
            self._log("signal", "set aside for the conversation", chain.topic[:120], conv.topic[:120],
                      chain_id=chain.chain_id)
        conv.started_at = now
        self.active_chain = conv
        self._save(conv)
        self.resting = ""
        return True, self._step_v2(conv)

    def _conversation_chain(self, req: Dict[str, Any]) -> Optional[ThoughtChain]:
        if req["kind"] == "note":
            book = self._notes()
            note = book.get(req["note_id"]) if book is not None else None
            if not note or note["status"] != "open":
                return None
            chain = self._task_chain(note)
            chain.seed.update(conversation=True, from_trace=req.get("trace_id"))
            return chain
        if req["kind"] == "reply":
            key = f"reply-{req.get('trace_id') or int(self.clock())}"
            seed = {"conversation": True, "master_said": req.get("master_said", ""), "reply": req.get("reply", ""),
                    "memories": req.get("memories", ""), "evidence": req.get("reason", ""),
                    "from_trace": req.get("trace_id")}
            return ThoughtChain(None, None, kind="recheck_reply", topic_key=key,
                                topic=f"Going back over what I told {_listener(req.get('master_said', ''))}: "
                                      f"{req.get('reply', '')[:110]}", seed=seed,
                                total_steps=self.cfg.hard_cap)
        return None

    def _offer(self, note: Optional[Dict[str, Any]], what: str, drive: str, chain: Optional[ThoughtChain] = None) -> None:
        tm = self._two_minds()
        if tm is None or not note:
            return
        tm.offer({"note_id": note["note_id"], "what": what, "drive": drive, "words": note["words"],
                  "line": note.get("line") or "", "quote": note.get("quote") or "",
                  "chain_id": chain.chain_id if chain else None})

    def _act_aha(self, rule, reason: str) -> str:
        """A rush of curiosity (doc 02): the connection is written down as an idea, then offered for speaking up."""
        book = self._notes()
        if book is None:
            return "notes are switched off (AETHER_TASKS_NOTES=0)"
        chain = self.active_chain
        hit = None
        for h in reversed(chain.history if chain else []):
            c = h.get("connection") or {}
            if c.get("verdict") == "connects":
                hit = c
                break
        if hit is None:
            return "no confirmed connection in the running chain to mark"
        tree = getattr(self.mind, "tree", None)
        other = tree.get(hit["with"]) if tree is not None and hit.get("with") else None
        words = (f"{bare_topic(chain.topic)[:160]} connects with my memory \"{bare_topic((other or {}).get('text', hit.get('with', '')))[:160]}\". "
                 f"{(chain.history[-1].get('thought') or '')[:300]}")
        on = chain.seed.get("note_id")
        # A chain on a note's own memory is on that note too: ideas #404-#407 each grew from idea #403's (2026-12-08).
        seed_node = chain.seed.get("topic_node") or chain.seed.get("node_id")
        if not on and seed_node:
            on = next((n["note_id"] for n in book.open_items() if n.get("node_id") == seed_node), None)
        if on:                                         # a chain on a note writes no new note: notes bred notes for a month
            n = book.get(on)
            if n and n["status"] == "open":
                book.note_progress(on, words, by="aha")
                return f"added the connection to note #{on}"
            return f"no new note: the chain is on note #{on}, which is {(n or {}).get('status', 'missing')}"
        note, why = book.add("idea", words, by="aha", chain_id=chain.chain_id,
                             why="a rush of curiosity: two memories truly connect (the overseer said so)")
        if note is None:
            return f"idea not written: {why}"
        if not why:
            self._offer(note, "idea", "aha", chain)
        return f"wrote idea #{note['note_id']}" + (f" ({why})" if why else "; offered for speaking up")

    # ---- doc 05: tasks and notes ----------------------------------------------------------
    def _notes(self):
        from mind.notes import notes_on
        return getattr(self.mind, "notes", None) if notes_on() else None

    def _task_chain(self, note: Dict[str, Any]) -> ThoughtChain:
        """A chain on something she wrote down and hasn't finished."""
        from mind.notes import KIND_WORDS
        tree = getattr(self.mind, "tree", None)
        node = tree.get(note["node_id"]) if tree is not None and note.get("node_id") else None
        story = self.mind._story(node) if node and hasattr(self.mind, "_story") else note["words"]
        key = f"task-{note['note_id']}"
        seed = {"note_id": note["note_id"], "note_kind": note["kind"], "words": note["words"],
                "quote": note.get("quote") or "", "story": story, "node_id": note.get("node_id"),
                "topic_node": note.get("node_id"), "left_off": self._left_off(key)}
        chain = ThoughtChain(None, None, kind="task", topic_key=key,
                             topic=f"Something I wrote down ({KIND_WORDS.get(note['kind'], note['kind'])}): "
                                   f"{bare_topic(note['words'])[:120]}",
                             seed=seed, total_steps=self.cfg.hard_cap)
        self._notes().mark_checked(note["note_id"], chain.chain_id)
        return chain

    def _link_asked_chains(self) -> None:
        """Chains paused earlier to ask Master keep their question as a note, so it isn't lost."""
        book = self._notes()
        if book is None:
            return
        try:
            for rec in self.store.recent(500):
                steps = rec.get("steps") or []
                if (rec.get("ending") != PAUSED_ or rec["kind"] in ("task", "recheck_reply")
                        or (rec.get("seed") or {}).get("note_id")
                        or not steps or steps[-1].get("ready") != "ask_master" or book.by_chain(rec["chain_id"]) is not None):
                    continue
                q = next((s.get("next_question") for s in reversed(steps) if s.get("next_question")), None)
                if not q:
                    continue    # a chain's topic is not a question (2026-12-11: "Taking up again: What it means that ...")
                if book.written_before("ask_master", q) is not None:
                    continue    # kept already, open or closed: one Master let go isn't written again (2026-12-08)
                book.add("ask_master", q, by="heartbeat", chain_id=rec["chain_id"],
                         why="a chain paused earlier to ask Master")
        except Exception as e:
            print(f"[Aether Heartbeat] could not link questions for Master: {e}", flush=True)

    def _after_chain_notes(self, chain: ThoughtChain) -> None:
        book = self._notes()
        if book is None:
            return
        try:
            last = chain.history[-1] if chain.history else {}
            ready, q = last.get("ready"), chain.pending_question
            s = getattr(chain, "summary", None) or {}
            what = ("; ".join(s.get("established") or []) or s.get("essence") or last.get("thought") or "")[:300]
            if chain.seed.get("note_id"):                   # a task, or a thread or recheck of one: it is about that note
                before = (book.get(chain.seed["note_id"]) or {}).get("status")
                out = book.after_chain(chain.seed["note_id"], chain.chain_id, chain.ending, ready, q, what,
                                       surfaced=len(chain.surfaced))
                self._log("signal", "note thought over", f"note #{chain.seed['note_id']}: {chain.topic[:100]}", out,
                          chain_id=chain.chain_id)
                note = book.get(chain.seed["note_id"])          # doc 06: what she now has for Master may be said
                if note and note["status"] in ("ready", "stuck") and note["status"] != before:
                    self._offer(note, note["status"], "curious", chain)
            elif chain.kind == "recheck_reply":
                self._after_reply_recheck(chain, book)
            elif ready == "ask_master" and chain.ending == PAUSED_ and q \
                    and book.written_before("ask_master", q) is None:   # one he let go: not again
                note, why = book.add("ask_master", q, by="heartbeat", chain_id=chain.chain_id,
                                     why="a chain paused to ask Master")
                self._log("signal", "question for Master noted", chain.topic[:120],
                          why or (f"note #{note['note_id']}" if note else ""), chain_id=chain.chain_id)
                if note and not why:
                    self._offer(note, "ask_master", "curious", chain)      # doc 06: asking him from inside a chain
        except Exception as e:
            print(f"[Aether Heartbeat] could not update notes after chain {chain.chain_id}: {e}", flush=True)

    def _after_reply_recheck(self, chain: ThoughtChain, book) -> None:
        """Doc 06: she went back over something she told Master. Found wrong: a correction note she owes him."""
        sd = chain.seed
        if not chain.wrong:
            self._log("signal", "reply held up", f"went back over: {sd.get('reply', '')[:120]}", chain.ending or "",
                      chain_id=chain.chain_id)
            return
        wrong = "; ".join(chain.wrong)[:400]
        note, why = book.add("correction", f"I told {_listener(sd.get('master_said', ''))}: \"{sd.get('reply', '')[:300]}\" "
                                           f"Going back over it: {wrong}",
                             by="inner mind", quote=sd.get("master_said", ""), chain_id=chain.chain_id,
                             why="going back over what I told him, I found it was wrong")
        if note is None:
            self._log("signal", "correction", wrong, f"not written: {why}", chain_id=chain.chain_id)
            return
        if not why:
            book.set_status(note["note_id"], "ready", by="chain", what=wrong,
                            reason=f"chain {chain.chain_id}: she found what she told him was wrong")
            note = book.get(note["note_id"])
        self._log("signal", "correction", wrong, f"note #{note['note_id']}" + (f" ({why})" if why else ""),
                  chain_id=chain.chain_id)
        self._offer(note, "correction", "correction", chain)

    def _recheck_chain(self, req: Dict[str, Any]) -> Optional[ThoughtChain]:
        rec = self.store.get(req["chain_id"])
        if rec is None:
            return None
        concluded = "\n".join(f"- {s['thought']}" for s in rec["steps"])
        seed = {**_own(rec["seed"]), "concluded": concluded, "of_chain": rec["chain_id"], "evidence": req.get("evidence", ""),
                "left_off": self._left_off(rec["topic_key"])}
        return ThoughtChain(rec["seed"].get("finding"), self._aspiration((rec["seed"].get("finding") or {}).get("aspiration")),
                            kind="recheck", topic_key=rec["topic_key"],
                            topic=f"Re-checking: {bare_topic(rec['topic'])[:120]}", seed=seed,
                            parent_chain_id=rec["chain_id"], total_steps=self.cfg.hard_cap)

    def _chain_from(self, rec: Dict[str, Any]) -> Optional[ThoughtChain]:
        """An unfinished chain from before a restart, with its history."""
        try:
            f = rec["seed"].get("finding")
            chain = ThoughtChain(f, self._aspiration((f or {}).get("aspiration")), kind=rec["kind"],
                                 topic_key=rec["topic_key"], topic=rec["topic"], seed=rec["seed"],
                                 parent_chain_id=rec.get("parent_chain_id"), total_steps=self.cfg.hard_cap,
                                 retakes=int(rec.get("retakes") or 0))
            chain.chain_id, chain.started_at = rec["chain_id"], rec["started_at"]
            chain.history = list(rec["steps"])
            chain.step = len(chain.history)
            if chain.history:
                last = chain.history[-1]
                chain.parent_trace_id, chain.dopamine = last.get("trace_id"), last.get("dopamine", 0.9)
                chain.pending_question = last.get("next_question")
                chain.walk = bool(last.get("walk_next"))
            chain.surfaced = list(rec["seed"].get("surfaced") or [])
            chain.asked_goal_id = rec.get("asked_goal_id")
            return chain
        except Exception as e:
            print(f"[Aether Heartbeat] could not carry on chain {rec.get('chain_id')}: {e}", flush=True)
            return None

    # ---- one step ------------------------------------------------------------------------
    def _seed_text(self, chain: ThoughtChain) -> str:
        """What the chain is about, as plain text (for surfacing and for the overseer)."""
        f = chain.finding
        if chain.kind == "recheck_reply":
            return f"{chain.seed.get('master_said', '')} {chain.seed.get('reply', '')}".strip()
        if chain.kind == "wander" or (not f and chain.seed.get("story")):
            return chain.seed.get("story", "")
        return f"{f['question']} {f['finding']}" if f else chain.topic

    def _walk(self, chain: ThoughtChain) -> str:
        """A reflex walk at a dead end: the memories that came up along the way, and for the strongest, its own dead
        ends and the memory closest to it. Not a free search: it only follows what already surfaced."""
        tree = getattr(self.mind, "tree", None)
        if tree is None or not chain.surfaced:
            return ""
        story = (lambda n: self.mind._story(n)) if hasattr(self.mind, "_story") else (lambda n: n["text"])
        roots: List[Dict[str, Any]] = []
        for nid in chain.surfaced[-2:]:              # the latest that came up
            path = tree.path_to_root(nid)
            if path and path[0]["node_id"] not in [r["node_id"] for r in roots]:
                roots.append(path[0])
        if roots:                                    # one link further: the memory closest to the latest one
            vec = tree.vector(roots[-1]["node_id"])
            if vec is not None:
                ids, sims = tree.similarities(vec)
                seen = {r["node_id"] for r in roots} | {chain.seed.get("node_id")}
                for j in [int(i) for i in sims.argsort()[::-1][:8]]:
                    other = tree.get(ids[j])
                    if other and other["kind"] == "goal" and other["node_id"] not in seen:
                        roots.append(other)
                        break
        return "\n".join(f"- {story(r)}" for r in roots)

    def _prompt_v2(self, chain: ThoughtChain):
        f, a = chain.finding, chain.aspiration
        percept = chain.history[-1]["thought"] if chain.history else self._seed_text(chain)
        seed_person = chain.seed.get("person")
        surfaced = (self.mind.surface(percept, person=seed_person)
                    if seed_person is not None else self.mind.surface(percept))
        walk = self._walk(chain) if chain.walk else ""
        if chain.kind == "task":
            sd = chain.seed
            about = (f"<what_i_wrote_down kind=\"{sd.get('note_kind', '')}\">{sd.get('words', '')}</what_i_wrote_down>"
                     + (f"\n<master_said_then>{sd['quote']}</master_said_then>" if sd.get("quote") else "")
                     + f"\n<memory>{sd.get('story', '')}</memory>")
        elif chain.kind == "recheck_reply":
            sd = chain.seed
            said_tag = "master_said" if _listener(sd.get("master_said", "")) == "Master" else "claude_said"
            about = (f"<{said_tag}>{sd.get('master_said', '')}</{said_tag}>\n<what_i_told_him>{sd.get('reply', '')}"
                     f"</what_i_told_him>" + (f"\n<what_came_to_mind_then>\n{sd['memories']}\n</what_came_to_mind_then>"
                                             if sd.get("memories") else ""))
        elif chain.kind == "room":
            about = f"<agent_room_replies>\n{chain.seed.get('story', '')}\n</agent_room_replies>"
        elif chain.kind == "wander" or (not f and chain.seed.get("story")):
            about = f"<memory>{chain.seed.get('story', '')}</memory>"
        else:
            about = (f"<finding>\n  <question>{f['question']}</question>\n  <answer>{f['finding']}</answer>"
                     + (f"\n  <lesson>{f['lesson']}</lesson>" if f.get("lesson") else "")
                     + f"\n  <where_from>{f.get('why') or 'my own reading'}</where_from>\n</finding>") if f else ""
        told_you = _listener(chain.seed.get("master_said", ""), you=True) if chain.kind == "recheck_reply" else "Master"
        if chain.step == 0:
            ask = {"finding": STEP_ASKS[0].format(aspiration=f"\"{a['title']}\"" if a else "what I care about"),
                   "retake": "Something new came in on a topic you left off. What does it change in where you left off?",
                   "thread": "You left this open. Pick it up from where you left off: what is the next step?",
                   "wander": "This memory came back to you on its own. What does it bring to mind now, and is there "
                             "something in it you haven't thought through?",
                   "room": "Helpers in your agent room left these replies for you. They advise and you decide: what "
                           "actually helps here, and what do you make of it?",
                   "recheck": "Go back over what you concluded and check it against your memories. " + RECHECK_WRONG,
                   "task": "This is something you wrote down and haven't finished. What can you do about it now, from "
                           "what you have? If it needs something found out, ask it as NEXT and say look outside. If only "
                           "Master can answer it, say ask Master. If you now have what you would tell him, say act. If "
                           "you can't work it out, say so plainly.",
                   "recheck_reply": f"This is what you told {told_you} a little while ago, while you were talking. Go back "
                                    "over what_i_told_him only; what came to mind then, earlier lines of the "
                                    "conversation and who you and Master are included, is what you had, not something "
                                    "to check. Against that and "
                                    "your memories: does it hold up? Anything "
                                    "the live tool output you had then shows holds, even if no memory mentions it, and "
                                    "tool output that was cut short may have had more than you see here. It's fine to "
                                    "have been wrong, as long as you say so. " + RECHECK_WRONG,
                   }[chain.kind]
        elif walk:
            ask = "Memories came up along the way. Follow them: what do they add, or where do they lead?"
        else:
            ask = "Go on from your last thought: go deeper, or say what is still unknown."
        if chain.kind == "recheck_reply" and chain.step:
            ask += " " + RECHECK_REPLY_HOLDS
        if chain.kind in ("recheck", "recheck_reply") and chain.step:
            ask += " " + RECHECK_WRONG
        parts = [
            (f"<aspiration title=\"{a['title']}\">{a['why']}</aspiration>" if a else "") if chain.kind != "wander" else "",
            about,
            f"<where_i_left_off>{chain.seed['left_off']}</where_i_left_off>" if chain.seed.get("left_off") else "",
            f"<what_i_concluded_then>\n{chain.seed['concluded']}\n</what_i_concluded_then>" if chain.kind == "recheck" else "",
            f"<my_memories>\n{surfaced['story_xml']}\n</my_memories>" if surfaced.get("story_xml") else "",
            f"<memories_along_the_way>\n{walk}\n</memories_along_the_way>" if walk else "",
            surfaced.get("felt_xml", ""),
            "My thoughts so far:\n" + "\n".join(f"- {h['thought']}" for h in chain.history) if chain.history else "",
            ask,
        ]
        return "\n\n".join(p for p in parts if p), surfaced, bool(walk)

    @staticmethod
    def _parse_v2(raw: str) -> Dict[str, Any]:
        out: Dict[str, Any] = {"claim": None, "claim_said": None, "ready": None, "next": None, "wrong": None}
        keep = []
        for line in raw.splitlines():
            m = re.match(r"^\s*\**\s*(PROGRESS|READY|NEXT|WRONG)\s*\**\s*:\s*(.*?)\s*$", line, re.I)
            if not m:
                keep.append(line)
                continue
            key, val = m.group(1).upper(), m.group(2).strip()
            if key == "PROGRESS":
                low = val.lower()
                out["claim_said"] = val
                out["claim"] = "unsure" if low.startswith(("not sure", "unsure", "maybe")) else \
                    "yes" if low.startswith("yes") else "no" if low.startswith("no") else "unsure"
            elif key == "READY":
                low = re.sub(r"[^a-z_ ]", "", val.lower()).strip()
                out["ready"] = next((v for k, v in _READY_WORDS.items() if low.startswith(k)), None)
            elif key == "NEXT":
                out["next"] = None if val.lower().rstrip(".") in ("none", "nothing", "") else val
            elif key == "WRONG":
                out["wrong"] = val or None
        thought = "\n".join(keep).strip()
        out["thought"] = thought or raw.strip()
        return out

    @staticmethod
    def _claim_vs_verdict(claim: Optional[str], verdict: Dict[str, Any]) -> Optional[str]:
        v = (verdict or {}).get("verdict")
        if claim not in ("yes", "no") or v not in ("progress", "no_progress"):
            return None
        if claim == "yes":
            return "agrees" if v == "progress" else "she claimed progress, the overseer saw none"
        return "agrees" if v == "no_progress" else "she saw no progress, the overseer did"

    def _connection(self, chain: ThoughtChain, surfaced: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Two memories met: ask the overseer whether they really connect. The aha comes only from its listener
        (doc 02), never from here. Only on wandering, retaken threads and memory walks; one pair per step."""
        first = self._seed_text(chain)
        tree = getattr(self.mind, "tree", None)
        seed_id = chain.seed.get("topic_node") or chain.seed.get("node_id")
        seed_vec = tree.vector(seed_id) if tree is not None and seed_id else None
        for m in surfaced.get("memories") or []:
            mid = m.get("memory_id")
            if not mid or mid == chain.seed.get("node_id") or mid in chain.judged_pairs:
                continue
            v2 = tree.vector(mid) if seed_vec is not None else None
            if v2 is not None and float(seed_vec @ v2) >= 0.9:
                # the same thing again is not a connection: 105 of 144 pairs judged to connect by 2026-12-10 were
                # this close, nearly all one idea note against another on the same topic
                continue
            chain.judged_pairs.add(mid)
            second = f"{m.get('title', '')}. {m.get('causal_lessons', '')}".strip()
            try:
                v = self.connect(first[:1500], second[:1500], ref=chain.chain_id)
            except Exception as e:
                v = {"verdict": overseer.UNKNOWN, "reason": f"the overseer failed: {type(e).__name__}"}
            return {"with": mid, "verdict": v.get("verdict"), "reason": v.get("reason", "")}
        return None

    def _step_v2(self, chain: ThoughtChain) -> Optional[str]:
        from mind.events import EventType, Origin
        walked_from = chain.walk
        user_prompt, surfaced, walked = self._prompt_v2(chain)
        messages = [{"role": "system", "content": SYSTEM_V2}, {"role": "user", "content": user_prompt}]
        res = self.llm(messages, temperature=0.5, max_tokens=THOUGHT_TOKENS, timeout=30.0, role="thought")
        raw = (res.get("content") or "").strip() if res.get("success") else ""
        if not raw:
            print(f"[Aether Heartbeat] no thought this time: {res.get('error') or 'empty reply'}", flush=True)
            return None
        if chain.kind == "room" and chain.seed.get("room_up_to") and not chain.seed.get("room_marked"):
            svc = self._room_service()
            if svc is not None:
                try:
                    svc.mark_read(int(chain.seed["room_up_to"]))
                    chain.seed["room_marked"] = True
                except Exception as exc:
                    print(f"[Aether Heartbeat] could not mark room read: {exc}", flush=True)
        p = self._parse_v2(raw)
        thought, next_q = p["thought"], p["next"]
        for m in surfaced.get("memories") or []:
            if m.get("memory_id") and m["memory_id"] not in chain.surfaced:
                chain.surfaced.append(m["memory_id"])

        self.mind.note(EventType.THOUGHT, Origin.FOREBRAIN, thought, chain.chain_id, topic=chain.topic,
                       about_the_talk=bool(chain.seed.get("conversation")))   # her second thoughts reach her next reply
        progress = self.mind.progress(chain.chain_id, thought)
        m = re.search(r"<my_memories>(.*?)</my_memories>", user_prompt, re.S)
        about = re.search(r"<finding>(.*?)</finding>", user_prompt, re.S)
        try:
            verdict = self.judge(about.group(1).strip() if about else self._seed_text(chain),
                                 m.group(1).strip() if m else "",
                                 [h["thought"] for h in chain.history] + [thought], ref=chain.chain_id)
        except Exception as e:
            verdict = {"verdict": overseer.UNKNOWN, "reason": f"the overseer failed: {type(e).__name__}"}
        connection = self._connection(chain, surfaced) if (chain.kind in ("wander", "thread") or walked_from) else None
        basin = self.mind.basin
        basin.step_time()
        if progress["is_impasse"]:
            basin.inject_impulse({"friction": 0.40, "alarm": 0.20, "curious": -0.25}, weight=1.0)
        elif chain.step == 0:
            basin.inject_impulse({"curious": 0.35, "pride": 0.15, "equanimity": 0.20}, weight=0.8)
        felt = self.mind.felt()
        step = chain.step + 1
        cvv = self._claim_vs_verdict(p["claim"], verdict)
        decision = {"engine": "Embedding progress readout", "model": self.mind.embedder.embedder_id,
                    "progression": {"outcome": progress["outcome"], "dopamine_delta": progress["dopamine_delta"],
                                    "is_impasse": progress["is_impasse"], "novelty": progress["novelty"]},
                    "overseer": verdict, "her_claim": p["claim_said"], "claim_vs_verdict": cvv, "ready": p["ready"],
                    "connection": connection, "walked_memories": walked,
                    "state_of_mind": {"selected_state": felt[0]["key"] if felt else None,
                                      "probabilities": {s["key"]: s["probability"] for s in felt}}}
        llm_call = {"engine": "LLM gateway (role: thought)", "model": res.get("model", ""),
                    "latency_ms": res.get("latency_ms", 0.0), "status": "COMPLETED", "system_instruction": SYSTEM_V2,
                    "user_prompt": user_prompt, "output": thought, "raw_response": raw,
                    "state_of_mind_decision": decision}
        trace_id = self.trace_store.record_trace(
            category=THEME, thought=thought, prompt_system=SYSTEM_V2,
            conversation_chain=[{"role": "system", "content": SYSTEM_V2}, {"role": "user", "content": user_prompt},
                                {"role": "thought", "content": raw}],
            raw_response=raw, model=res.get("model", ""), latency_ms=res.get("latency_ms", 0.0),
            llm_call=llm_call, turn_type="AUTONOMOUS_THOUGHT", state_of_mind_decision=decision,
            telemetry_snapshot={"theme": THEME, "topic": chain.topic, "goal_id": chain.goal_id,
                                "chain_kind": chain.kind, "topic_key": chain.topic_key,
                                "two_minds": {"conversation": True, "from_trace": chain.seed.get("from_trace"),
                                              "note_id": chain.seed.get("note_id")} if chain.seed.get("conversation") else None,
                                "aspiration": (chain.aspiration or {}).get("key", ""), "chain_step": step,
                                "chain_total_steps": chain.total_steps, "dopamine_level": chain.dopamine,
                                "felt": felt, "chemicals": dict(basin.chemicals),
                                "state_of_mind_decision": decision, "llm_call": llm_call,
                                "next_question": next_q},
            chain_id=chain.chain_id, chain_step=step, chain_total_steps=chain.total_steps,
            dopamine_level=chain.dopamine, parent_trace_id=chain.parent_trace_id)
        self.latest_llm_call = {**llm_call, "trace_id": trace_id, "chain_id": chain.chain_id, "step": step,
                                "total_steps": chain.total_steps, "topic": chain.topic, "thought": thought,
                                "timestamp": self.clock(), "time_iso": time.strftime("%H:%M:%S")}
        chain.pending_question = next_q or chain.pending_question
        if p["wrong"]:
            chain.wrong.append(p["wrong"])
        # A first repeat sends the next step along related memories; asking for it does too.
        chain.walk = progress["outcome"] == "CIRCULAR_REPETITION" or p["ready"] == "follow_memories"
        chain.advance(thought, trace_id, progress, verdict,
                      extra={"claim": p["claim_said"], "claim_vs_verdict": cvv, "ready": p["ready"],
                             "next_question": next_q, "connection": connection, "walked_memories": walked,
                             "wrong": p["wrong"], "walk_next": chain.walk})
        chain.is_completed = False
        ending, why = self._review(chain, p["ready"], progress, next_q)
        self.telemetry_bus.emit("THOUGHT_PULSE", {
            "trace_id": trace_id, "thought": thought, "theme": THEME, "topic": chain.topic,
            "chain_id": chain.chain_id, "chain_step": step, "chain_total_steps": chain.total_steps,
            "dopamine_level": chain.dopamine, "progression_outcome": progress["outcome"],
            "overseer_verdict": verdict.get("verdict"), "overseer_reason": verdict.get("reason", ""),
            "parent_trace_id": chain.history[-2]["trace_id"] if len(chain.history) > 1 else None,
            "next_question": next_q, "chain_kind": chain.kind, "ready": p["ready"], "claim_vs_verdict": cvv,
            "ending": ending})
        if ending:
            self._finish(chain, ending, why)
        else:
            self._save(chain)
        return thought

    def _progressed(self, chain: ThoughtChain) -> bool:
        """Any step the overseer judged as progress. With no known verdict at all, she can't be said to have stalled,
        so the thread stays open (assumed)."""
        known = [h.get("overseer", {}).get("verdict") for h in chain.history
                 if (h.get("overseer") or {}).get("verdict") in ("progress", "no_progress")]
        return "progress" in known or not known

    def _review(self, chain: ThoughtChain, ready: Optional[str], progress: Dict[str, Any],
                next_q: Optional[str]):
        """After each step: go on, or end, and how. Returns (ending or None, why)."""
        if progress["is_impasse"]:
            chain.is_impasse = True
            return DEAD_END_, "I was going round in circles"
        if ready == "act":
            return DONE_, "I had what I could get from it for now"
        if ready == "look_outside" and next_q:
            return PAUSED_, "it needs something found out first"
        if ready == "ask_master":
            return PAUSED_, "only Master can answer it (the question is kept as a note to ask him)"
        if chain.step >= self.cfg.hard_cap:
            return (PAUSED_ if self._progressed(chain) else NO_PROGRESS_), f"reached the hard cap of {self.cfg.hard_cap} steps"
        if chain.step < self.cfg.review_at:
            return None, ""
        fatigue, aha, doubt = self._signal("fatigue"), self._signal("aha"), self._signal("doubt")
        last2 = [(h.get("overseer") or {}).get("verdict") for h in chain.history[-2:]]
        stalled = len(last2) == 2 and all(v == "no_progress" for v in last2)
        if aha >= 1.0:
            return None, ""                       # a confirmed connection just gave her a rush: she goes on
        if fatigue >= self.cfg.stop_fatigue:
            return (PAUSED_ if self._progressed(chain) else NO_PROGRESS_), f"too tired to go on (fatigue {fatigue:.2f})"
        if stalled:
            return NO_PROGRESS_, "the last two steps got nowhere"
        if ready not in ("think_more", "follow_memories"):
            return (PAUSED_ if self._progressed(chain) else NO_PROGRESS_), "she didn't ask to go on"
        if doubt >= 0.5:
            chain.walk = True                     # unsure of herself: check against her memories next
        return None, ""

    def _rec(self, chain: ThoughtChain) -> Dict[str, Any]:
        return {"chain_id": chain.chain_id, "kind": chain.kind, "topic_key": chain.topic_key, "topic": chain.topic,
                "seed": {**chain.seed, "surfaced": chain.surfaced[:20]}, "parent_chain_id": chain.parent_chain_id,
                "started_at": chain.started_at, "ended_at": None if chain.ending is None else self.clock(),
                "ending": chain.ending, "end_reason": chain.end_reason, "steps": chain.history,
                "retakes": chain.retakes, "asked_goal_id": chain.asked_goal_id,
                "summary": getattr(chain, "summary", None), "summary_node_id": getattr(chain, "summary_node_id", None)}

    def _save(self, chain: ThoughtChain) -> None:
        try:
            self.store.save(self._rec(chain))
        except Exception as e:
            print(f"[Aether Heartbeat] could not store chain {chain.chain_id}: {e}", flush=True)

    def _ask_next_v2(self, chain: ThoughtChain, question: str) -> Optional[str]:
        """Her question goes on her list for the explorer. Returns its goal id, so its answer can take the topic up."""
        from explorer.config import DEFAULT, calibrated
        try:
            cfg = calibrated(DEFAULT, self.mind.embedder)
            f = chain.finding
            gid, _ = self.ledger.add(question, self.mind.embedder.embed([question])[0],
                                     priority=(f or {}).get("priority") or 0.5,
                                     why=f"raised while thinking over: {(f or {}).get('question') or chain.topic}",
                                     parent_id=(f or {}).get("goal_id"), expires_in_days=cfg.follow_up_days,
                                     dedup_cosine=cfg.goal_dedup_cosine)
            return gid
        except Exception as e:
            print(f"[Aether Heartbeat] could not note the next question: {e}", flush=True)
            return None

    def _finish(self, chain: ThoughtChain, ending: str, why: str) -> None:
        """The chain ends: its question goes out, it is summed up as one of her memories, a dead end leaves its mark,
        and a memory that came up may be where her mind drifts next."""
        chain.is_completed, chain.ending, chain.end_reason = True, ending, why
        last_ready = (chain.history[-1] if chain.history else {}).get("ready")
        if chain.pending_question and ending != DEAD_END_:
            chain.next_question = chain.pending_question
            if last_ready != "ask_master":      # a question only Master can answer is kept as a note, not researched
                chain.asked_goal_id = self._ask_next_v2(chain, chain.pending_question)
        self._save(chain)
        try:
            self._sum_up(chain)
        except Exception as e:
            print(f"[Aether Heartbeat] could not sum up chain {chain.chain_id}: {e}", flush=True)
            chain.summary = {"status": "failed", "why": f"{type(e).__name__}: {e}"}
        self._save(chain)
        self._after_chain_notes(chain)
        tree = getattr(self.mind, "tree", None)
        if tree is not None:
            exclude = set(self.store.recent_seed_keys(self.cfg.seed_memory_window))
            for nid in chain.surfaced:
                root = tree.path_to_root(nid)
                if root and root[0]["node_id"] != chain.seed.get("node_id") and not root[0].get("synthetic") \
                        and f"memory-{root[0]['node_id']}" not in exclude:
                    self._drift = root[0]["node_id"]
                    break
        if hasattr(self.mind, "forget_chain"):
            self.mind.forget_chain(chain.chain_id)
        parked = getattr(self, "_parked", None)
        if chain.seed.get("conversation") and parked is not None and self.active_chain is chain:
            self._parked = None
            if not parked.is_completed:
                self.active_chain = parked                # doc 06: back to her own thought once Master is quiet
                self._log("signal", "taken up again", parked.topic[:120], "after the conversation work",
                          chain_id=parked.chain_id)

    def _sum_up(self, chain: ThoughtChain) -> None:
        from mind.affect import charge_from
        from mind.chains import SUMMARY_TITLE, summarise, summary_text
        rec = self._rec(chain)
        earlier = [r for r in self.store.on_topic(chain.topic_key) if r["chain_id"] != chain.chain_id]
        s = summarise(rec, earlier, self.summary_llm)
        chain.summary = s
        if s["status"] != "written":
            self._log("signal", "chain summary " + s["status"], f"{chain.topic[:120]}: {s['why']}", "",
                      chain_id=chain.chain_id)
            self._mark_dead_end(chain, why_text=chain.end_reason or "")
            return
        tree = getattr(self.mind, "tree", None)
        if tree is None:
            return
        seed_person = chain.seed.get("person") or "master"
        chem = self.mind.chemicals(seed_person) if hasattr(self.mind, "chemicals") else self.mind.basin.chemicals
        charge = charge_from(chem)
        status = {DONE_: "SUCCESS", PAUSED_: "PENDING"}.get(chain.ending, "FAILURE")
        node = self.store.summary_node(chain.topic_key)
        node = node if node and tree.get(node) else None
        if chain.kind == "recheck" and chain.wrong:
            self._recheck_guilt(chain, node, s)
        elif node:
            tree.reshape(node, essence=s["essence"], change="reshaped", by="chain summary",
                         reason=f"chain {chain.chain_id} ended ({chain.ending}); rewritten from the topic's whole record")
        if node is None:
            links = [x for x in (chain.seed.get("topic_node"), chain.seed.get("node_id")) if x]
            node = tree.add_summary(SUMMARY_TITLE + bare_topic(chain.topic)[:160], s["essence"],
                                    links + [f"chain:{chain.chain_id}"], self.cfg.summary_mass, charge)
        tree.add_action(node, f"Thought it over ({chain.end_reason or chain.ending})"[:200], status,
                        summary_text(s)[:900], s["next"][:300], charge=charge)
        tree.add_timeline(node, "chain", f"Chain {chain.chain_id} ({chain.kind}) ended {chain.ending}: {chain.end_reason}")
        chain.summary_node_id = node
        self._mark_dead_end(chain, why_text="; ".join(s["tried_and_failed"]) or chain.end_reason or "")

    def _mark_dead_end(self, chain: ThoughtChain, why_text: str) -> None:
        """A chain that went nowhere leaves a dead end on the memory it was about, so it is seen when that comes back."""
        tree = getattr(self.mind, "tree", None)
        target = chain.seed.get("topic_node")
        if tree is None or not target or chain.ending not in (DEAD_END_, NO_PROGRESS_):
            return
        node = tree.get(target)
        if not node or node.get("synthetic"):
            return
        goal = tree.path_to_root(target)[0]["node_id"]
        tree.add_action(goal, f"Thought it over and got nowhere ({chain.end_reason or chain.ending})"[:200], "FAILURE",
                        why_text[:300] or "no new thought came of it", "")

    def _recheck_guilt(self, chain: ThoughtChain, node: Optional[str], s: Dict[str, Any]) -> None:
        """She re-checked and said she was wrong. With the overseer's judgement that her thoughts contradicted a
        memory as evidence, she feels guilt and her own summary is corrected (a new version)."""
        from mind.reshaping import feel_guilt_and_reshape
        evidence = chain.seed.get("evidence") or ""
        why = "; ".join(chain.wrong)[:400]
        if not node:
            self._log("signal", "guilt", f"she found she was wrong ({why}), but no summary of hers holds it", "nothing reshaped",
                      chain_id=chain.chain_id)
            return
        res = feel_guilt_and_reshape(self.mind, [{"node_id": node, "essence": s["essence"]}], by="overseer",
                                     evidence=f"{evidence} On re-checking she said: {why}", why=why, lived=False)
        if not res.get("done"):
            self._log("signal", "guilt", f"she found she was wrong ({why})", f"not reshaped: {res.get('why')}",
                      chain_id=chain.chain_id)

    # ---- behaviours (doc 02's list; these run on the feelings tick, so they only ask) ------
    def _act_stop_digging(self, rule, reason: str) -> str:
        chain = self.active_chain
        self._stop_request = reason
        if chain is not None and not chain.is_completed:
            return (f"asked the heartbeat to stop \"{chain.topic[:80]}\" at its next step, hand any open question to "
                    f"the explorer and rest {int(self.cfg.rest_s // 60)} min")
        return f"no chain was running; she rests {int(self.cfg.rest_s // 60)} min"

    def _act_reminisce(self, rule, reason: str) -> str:
        """Go back over the most recent chain the overseer judged to contradict one of her memories. With two minds
        (doc 06), a reply to Master the overseer doubted comes first."""
        tm = self._two_minds()
        doubted = tm.doubted_reply() if tm is not None else None
        if doubted is not None:
            tm.request({"kind": "reply", **doubted, "why": f"doubt: {doubted.get('reason', '')}"})
            return (f"will go back over what she told {_listener(doubted.get('master_said', ''))}: "
                    f"\"{doubted['reply'][:80]}\"")
        for rec in self.store.recent(20):
            if rec["kind"] == "recheck" or rec.get("ending") is None:
                continue
            for s in rec["steps"]:
                c = ((s.get("overseer") or {}).get("answers") or {}).get("contradicts_memory")
                if isinstance(c, (int, float)) and c >= 0.5:
                    self._recheck_request = {"chain_id": rec["chain_id"], "evidence":
                                             f"The overseer judged that my thoughts contradicted one of my memories "
                                             f"({c:.2f}) in chain {rec['chain_id']}."}
                    return f"will go back over \"{rec['topic'][:80]}\" (it contradicted a memory, {c:.2f})"
        return "nothing to re-check: none of her recent chains was judged to contradict a memory"

    def _act_return_to_promise(self, rule, reason: str) -> str:
        """Nagging unease: go back to an open promise (doc 05). The idle check does this anyway; unease does it sooner."""
        from mind.notes import MAX_ATTEMPTS, OPEN, THOUGHT_OVER
        book = self._notes()
        if book is None:
            return "notes are switched off (AETHER_TASKS_NOTES=0)"
        items = book.open_items()
        now = self.clock()
        for n in items:
            if (n["status"] == OPEN and n["kind"] in THOUGHT_OVER and n["attempts"] < MAX_ATTEMPTS
                    and now - (n.get("last_checked_at") or 0.0) >= RETURN_AFTER_S):
                self._task_request = n["note_id"]
                return f"will go back to note #{n['note_id']} ({n['kind']}): \"{n['words'][:80]}\""
        if items:
            return f"{len(items)} open note(s), none to think over now (they wait for Master or were just thought over)"
        return "no open promise to return to"

    # ---- for the cockpit ----------------------------------------------------------------
    def get_neural_state(self) -> Dict[str, Any]:
        chain = self.active_chain
        snap = self.mind.snapshot()
        return {
            "status": "ONLINE",
            "timestamp": self.clock(),
            "vitals": {"ram_pct": round(psutil.virtual_memory().percent, 1), "cpu_pct": psutil.cpu_percent(interval=None)},
            "feeling": {"felt": snap["felt"], "chemicals": snap["chemicals"], "baseline": snap["baseline"],
                        "in_mind": snap["in_mind"], "stage": snap["stage"]},
            "resting": self.resting,
            "chain": None if not chain else {
                "chain_id": chain.chain_id, "topic": chain.topic, "goal_id": chain.goal_id,
                "finding": (chain.finding or {}).get("finding"), "question": (chain.finding or {}).get("question"),
                "aspiration": (chain.aspiration or {}).get("title", ""), "step": chain.step,
                "total_steps": chain.total_steps, "is_completed": chain.is_completed, "is_impasse": chain.is_impasse,
                "next_question": chain.next_question, "kind": chain.kind, "ending": chain.ending,
                "end_reason": chain.end_reason,
                "history": [{k: h.get(k) for k in ("step", "thought", "trace_id", "progression_outcome", "overseer",
                                                   "time_iso", "claim", "claim_vs_verdict", "ready", "connection")}
                            for h in chain.history]},
            "latest_llm_call": self.latest_llm_call,
        }
