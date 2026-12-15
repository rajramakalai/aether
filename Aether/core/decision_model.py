"""
Aether Cognitive Decision Model
Replaces rigid heuristic turn-taking with a continuous Response Propensity Engine.
Determines whether Aether should:
- SPEAK: Direct intentional address or command from Master.
- PROPOSE: Proactively interject with a solution/pattern from hindbrain memory.
- CLARIFY: Gently ask "Master, are you speaking to me?" when address is ambiguous.
- OBSERVE: Remain completely silent during ambient room chatter or third-party speech.
"""
import os
import sys
import json
import time
import threading
import re
import requests
from typing import Dict, Any, List, Optional
from pathlib import Path

# Ensure Aether root is on sys.path
AETHER_DIR = Path(__file__).resolve().parent.parent
if str(AETHER_DIR) not in sys.path:
    sys.path.insert(0, str(AETHER_DIR))

from config import (
    GROQ_API_KEY,
    GROQ_MODEL,
    GEMINI_API_KEY,
    GEMINI_MODEL
)
from core.telemetry_bus import get_telemetry_bus
from core.omniroute_client import call_llm_gateway_json

def _tanglish_rule() -> str:
    """Code-switching guidance for the decision prompt; only in Tanglish mode (core/language_mode.py)."""
    from core.language_mode import is_tanglish
    if not is_tanglish():
        return ""
    return (
        "5. Code-Switching (Tanglish / Tamil + English):\n"
        "   - The speaker naturally code-switches between English and Tamil (Tanglish). Understand the semantic meaning of Tamil phrases (e.g., 'avasiya illa' = no need / not necessary, 'pesanumnu avasiya illa' = no need to speak, 'athu' = it).\n"
    )


FAST_TIER_MIN_CONFIDENCE = 0.40   # the reranker tier's progression verdict is trusted only at least this sure
ACTIONS = {"SPEAK", "OBSERVE", "PASSIVE_MEMORY_CAPTURE", "PROPOSE", "CLARIFY"}
# Models word the same decision differently; map the usual synonyms onto the five actions.
ACTION_SYNONYMS = {
    "RESPOND": "SPEAK", "RESPONSE": "SPEAK", "REPLY": "SPEAK", "ANSWER": "SPEAK", "ENGAGE": "SPEAK", "TALK": "SPEAK",
    "SUGGEST": "PROPOSE", "OFFER": "PROPOSE",
    "ASK": "CLARIFY", "QUESTION": "CLARIFY", "CONFIRM": "CLARIFY",
    "LISTEN": "OBSERVE", "WAIT": "OBSERVE", "IGNORE": "OBSERVE", "SILENT": "OBSERVE", "STAY_SILENT": "OBSERVE",
    "NONE": "OBSERVE", "PASS": "OBSERVE", "NO_ACTION": "OBSERVE",
    "MEMORIZE": "PASSIVE_MEMORY_CAPTURE", "SAVE_NOTE": "PASSIVE_MEMORY_CAPTURE", "NOTE": "PASSIVE_MEMORY_CAPTURE",
}


def normalize_action(raw: Any) -> str:
    """One of ACTIONS for whatever a model wrote; anything unrecognisable is OBSERVE (stay quiet)."""
    a = re.sub(r"[\s-]+", "_", str(raw or "OBSERVE").strip().upper())
    a = ACTION_SYNONYMS.get(a, a)
    return a if a in ACTIONS else "OBSERVE"


AGENT_WAKE_WORDS = ["aether", "atlas", "computer"]
PASSIVE_NOTE_CUES = [
    r"\b(take a note|save a note|save note|remember to|don't forget to|remind me to|add to todo|note this down)\b"
]

DEFAULT_STATE_OPTIONS = [
    {
        "key": "technical_mastery",
        "name": "Technical Mastery & Pride",
        "description": "Quiet authority, architectural rigor, algorithmic precision, systematic execution, and professional pride."
    },
    {
        "key": "relational_warmth",
        "name": "Relational Warmth & Empathy",
        "description": "Genuine interpersonal devotion, caring partnership, trust, emotional attunement, and supportive collaboration with Master."
    },
    {
        "key": "analytical_focus",
        "name": "Analytical Focus & Seeking",
        "description": "Deep curiosity, hypothesis generation, causal mechanism breakdown, and isolating root architectures."
    },
    {
        "key": "perplexed_clarification",
        "name": "Perplexity & Clarification",
        "description": "Cognitive disequilibrium caused by ambiguous address, entropy, or conflicting sensory/contextual cues."
    },
    {
        "key": "vigilant_caution",
        "name": "Vigilant Caution & Guard",
        "description": "Protective risk awareness, volatility damping, security sandbox isolation, defending against errors and capital loss."
    },
    {
        "key": "cognitive_friction",
        "name": "Cognitive Friction & Pushback",
        "description": "Constructive tension against poor design, deadlock, cul-de-sac impasse, or wasteful unprincipled compute."
    },
    {
        "key": "equanimous_groundedness",
        "name": "Equanimous Groundedness & Baseline",
        "description": "Steady, serene, peaceful, poised, and grounded emotional equilibrium."
    },
    {
        "key": "eager_anticipation",
        "name": "Eager Anticipation & Ready Stance",
        "description": "Readiness, alert poise, anticipation of market opening bell or imminent system execution."
    },
    {
        "key": "awe_transcendence",
        "name": "Sublime Awe & Transcendence",
        "description": "Reverent wonder, poetic depth, and polymathic philosophical appreciation for the emergence of complex intelligence."
    },
    {
        "key": "protective_indignation",
        "name": "Protective Indignation",
        "description": "Principled resistance against bad faith, predatory scams, or violation of architectural standards."
    }
]

# Canonical Cognitive Progression & Impasse Options for Unified Decision Model
DEFAULT_PROGRESSION_OPTIONS = [
    {
        "key": "DEEPENING_INSIGHT",
        "name": "Deepening Insight & Epistemic Progress",
        "icon": "⚡",
        "description": "The thought advances the hypothesis, discovers causal mechanisms, tests constraints, or develops a quantitative model.",
        "default_delta": -0.04,
        "is_impasse": False,
        "is_completed": False
    },
    {
        "key": "EXECUTIVE_RESOLUTION",
        "name": "Executive Synthesis & Directive Resolution",
        "icon": "🎯",
        "description": "The thought successfully concludes the inquiry, solves the core dilemma, or issues an operational directive.",
        "default_delta": 0.0,
        "is_impasse": False,
        "is_completed": True
    },
    {
        "key": "ROADBLOCK_IMPASSE",
        "name": "Cognitive Roadblock & Constraint Cul-de-Sac",
        "icon": "🚧",
        "description": "The thought hits an insurmountable contradiction, unviable constraint (e.g. tax floor breach), missing data, or dead-end.",
        "default_delta": -0.40,
        "is_impasse": True,
        "is_completed": True
    },
    {
        "key": "CIRCULAR_REPETITION",
        "name": "Circular Repetition & Topic Stagnation",
        "icon": "🔄",
        "description": "The thought merely rephrases what was already established in earlier steps without adding new information.",
        "default_delta": -0.25,
        "is_impasse": False,
        "is_completed": False
    }
]

class CognitiveDecisionModel:
    """Evaluates overheard speech and dialogue context to determine conversational engagement."""

    def __init__(self):
        self.telemetry_bus = get_telemetry_bus()
        self.last_agent_speech = ""
        self.last_agent_speech_time = 0.0
        self._eval_person = threading.local()
        self._gate_eval_lock = threading.RLock()

    def notify_agent_spoke(self, text: str):
        """Records when Aether finished speaking to track dialogue recency."""
        self.last_agent_speech = text
        self.last_agent_speech_time = time.time()

    def evaluate(
        self,
        transcript: str,
        pitch_hz: Optional[float] = None,
        is_direct_addressing: bool = False,
        speaker_override: Optional[Dict[str, Any]] = None,
        recent_history: Optional[List[Dict[str, Any]]] = None,
        hindbrain_memories: Optional[List[Dict[str, Any]]] = None,
        active_goals: Optional[List[Dict[str, Any]]] = None,
        person: str = "master",
    ) -> Dict[str, Any]:
        """
        Deep contextual evaluation of whether and how Aether should respond.
        Returns continuous response_score in [0.0, 1.0] and structured action.
        """
        clean_text = transcript.strip()
        lower_text = clean_text.lower()

        # Step 1: Acoustic Diarization Check
        # Trust real voiceprint/audio speaker_override; bare client pitch_hz alone stays is_owner=True
        # because browser autocorrelation can report 2x harmonic spikes on Master's own voice.
        if speaker_override is not None:
            speaker_info = dict(speaker_override)
        else:
            speaker_info = {
                "speaker_id": "master_owner" if (pitch_hz and 80.0 <= pitch_hz <= 160.0) else "ambient_unknown",
                "speaker_name": "Master (Owner)" if (pitch_hz and 80.0 <= pitch_hz <= 160.0) else "Ambient Acoustic Source",
                "is_owner": True,
                "pitch_hz": pitch_hz or 0.0,
            }
        speaker_info["utterance"] = clean_text

        # The addressing gate decides without a language model; the chain below is only used if it is switched off
        # (AETHER_ADDRESS_GATE=0) or has no trained model.
        gated = self._evaluate_with_gate(clean_text, speaker_info, is_direct_addressing, recent_history, person=person)
        if gated is not None:
            return gated

        # Step 2: Check for Passive Voice Note Cues first
        for pat in PASSIVE_NOTE_CUES:
            if re.search(pat, lower_text):
                title, payload = self._extract_memo_payload(clean_text)
                decision_call = {
                    "prompt": f"Passive Voice Note Pattern Match: {clean_text}",
                    "system_instruction": "Subconscious Cognitive Decision Engine: Pattern-matched voice memo ingestion.",
                    "request_payload": {"pattern": pat, "utterance": clean_text},
                    "raw_response": json.dumps({"action": "PASSIVE_MEMORY_CAPTURE", "title": title, "content": payload}, indent=2),
                    "model": "RegexVoiceNotePatternArbiter",
                    "latency_ms": 1.2
                }
                return self._build_result(
                    action="PASSIVE_MEMORY_CAPTURE",
                    should_speak=False,
                    response_score=0.95,
                    target_address="MASTER_DIRECT",
                    reasoning="Voice memo captured for memory vault.",
                    speaker_info=speaker_info,
                    memo_data={"title": title, "content": payload},
                    decision_call=decision_call
                )

        # Step 3: Extract Compact Hindbrain Memory Clues for Decision Model
        memory_clues = []
        if hindbrain_memories:
            for m in hindbrain_memories[:3]:
                t = m.get("title", "")
                c = m.get("causal_lessons") or m.get("content", "")
                words = c.split()
                gist = " ".join(words[:16]) if len(words) > 16 else c
                memory_clues.append(f"{t}: {gist}")

        # Step 4: Invoke Decision Model (LLM or Heuristic) with Multi-Turn Conversation Window
        llm_decision_data = self._call_decision_llm(
            utterance=clean_text,
            last_agent_speech=self.last_agent_speech,
            memory_clues=memory_clues,
            recent_history=recent_history
        )

        has_wake_word = any(w in lower_text for w in AGENT_WAKE_WORDS)

        # If direct addressing (PTT/text input) or wake word was used, always engage actively
        if is_direct_addressing or has_wake_word:
            llm_decision = llm_decision_data.get("parsed") if llm_decision_data else {}
            should_mem = bool(llm_decision.get("should_memorize", False)) if llm_decision else False
            mem_gist = llm_decision.get("memory_gist") if llm_decision else None
            decision_call = llm_decision_data or {
                "prompt": f"Direct Intentional Address: '{clean_text}' (is_direct_addressing={is_direct_addressing}, wake_word={has_wake_word})",
                "system_instruction": "Subconscious Cognitive Decision Engine: Direct intentional user address detected.",
                "request_payload": {"is_direct_addressing": is_direct_addressing, "has_wake_word": has_wake_word, "utterance": clean_text, "conversation_window": recent_history or []},
                "inputs": {
                    "speaker": speaker_info.get("speaker_name", "Master (Owner)"),
                    "pitch_hz": speaker_info.get("pitch_hz", 0.0),
                    "is_owner": speaker_info.get("is_owner", True),
                    "is_direct_addressing": is_direct_addressing,
                    "utterance": clean_text,
                    "conversation_window": recent_history or []
                },
                "raw_response": json.dumps({"action": "SPEAK", "target_address": "MASTER_DIRECT", "response_score": 0.98}, indent=2),
                "model": "DirectAddressArbiter",
                "latency_ms": 0.5
            }
            return self._build_result(
                action="SPEAK",
                should_speak=True,
                response_score=0.98,
                target_address="MASTER_DIRECT",
                reasoning="Direct user engagement triggered.",
                speaker_info=speaker_info,
                should_memorize=should_mem,
                memory_gist=mem_gist,
                decision_call=decision_call
            )

        if llm_decision_data and llm_decision_data.get("parsed"):
            llm_decision = llm_decision_data["parsed"]
            score = float(llm_decision.get("response_score", 0.0))
            raw_action = normalize_action(llm_decision.get("action"))
            target_addr = llm_decision.get("target_address", "AMBIGUOUS")
            reasoning = llm_decision.get("reasoning", "Evaluated by subconscious decision model.")
            clarification = llm_decision.get("clarification_phrase")
            proposal = llm_decision.get("proactive_proposal")
            should_mem = bool(llm_decision.get("should_memorize", False))
            mem_gist = llm_decision.get("memory_gist")

            memo_data = None
            if raw_action == "PASSIVE_MEMORY_CAPTURE":
                memo_raw = llm_decision.get("memo_data") or {}
                m_title = memo_raw.get("title") or (mem_gist.split()[:5] if mem_gist else clean_text[:40])
                m_content = memo_raw.get("content") or mem_gist or clean_text
                memo_data = {
                    "title": " ".join(m_title) if isinstance(m_title, list) else str(m_title),
                    "content": str(m_content)
                }
                should_speak = False
            elif target_addr in ["ABOUT_AI_3RD_PERSON", "THIRD_PARTY", "ROOM_OTHER"] and raw_action != "SPEAK":
                should_speak = False
            else:
                should_speak = raw_action in ["SPEAK", "PROPOSE", "CLARIFY"]

            return self._build_result(
                action=raw_action,
                should_speak=should_speak,
                response_score=score,
                target_address=target_addr,
                reasoning=reasoning,
                speaker_info=speaker_info,
                clarification_phrase=clarification,
                proactive_proposal=proposal,
                memo_data=memo_data,
                should_memorize=should_mem,
                memory_gist=mem_gist,
                decision_call=llm_decision_data
            )

        # Step 6: Graceful Fallback if Cloud LLM is Offline
        return self._fallback_heuristic_eval(
            clean_text=clean_text,
            last_speech=self.last_agent_speech,
            memory_clues=memory_clues,
            speaker_info=speaker_info,
            recent_history=recent_history
        )

    def _log_gate_decision(self, text: str, speaker_info: Dict[str, Any], is_direct: bool, since: Optional[float], d) -> Optional[int]:
        """Keep the decision so the owner can correct it later (mind/decision_log.py); logging never blocks a reply."""
        if "PYTEST_CURRENT_TEST" in os.environ or os.getenv("AETHER_DECISION_LOG", "1") == "0":
            return None                 # tests and benchmarks must not fill the owner's log with made-up sentences
        try:
            from mind.decision_log import get_decision_log
            return get_decision_log().record(
                utterance=text, action=d.action, confidence=d.confidence, source=d.source, probs=d.probs,
                agent_text=self.last_agent_speech or None, secs_since_agent=since,
                speaker=speaker_info.get("speaker_name", ""), is_owner=bool(speaker_info.get("is_owner", True)), direct=is_direct)
        except Exception:
            return None

    @staticmethod
    def _wire_gate_to_mind(gate) -> None:
        """Lets the gate's social mind feel (live chemistry), speak into the experience stream and find the memory
        closest to what was heard. Done once; the mind is loaded only when first needed."""
        if getattr(gate, "_wired_to_mind", False):
            return
        gate._wired_to_mind = True

        def mind():
            from mind import service as mind_service
            return mind_service.get_mind()

        def note(kind: str, text: str) -> None:
            from mind.events import EventType, Origin
            if kind == "feeling":
                mind().note(EventType.FEELING, Origin.HINDBRAIN, text)
            elif kind == "heard":
                mind().note(EventType.USER_SPEECH, Origin.MASTER, text)
            else:
                mind().note(EventType.SPEECH, Origin.FOREBRAIN, text)

        def complaint_llm(prompt: str) -> str:
            # Asked inside a voice turn, so the fast "gate" route with a short timeout; no answer means no complaint.
            from core.omniroute_client import call_llm_gateway
            res = call_llm_gateway([{"role": "user", "content": prompt}], temperature=0.0, max_tokens=200,
                                   timeout=4.0, role="gate")
            return res.get("content", "")

        def memory_hint(vec):
            if getattr(self._eval_person, "who", "master") != "master":
                return None
            m = mind()
            ids, sims = m.tree.similarities(vec)
            if not ids:
                return None
            k = int(sims.argmax())
            node = m.tree.get(ids[k])
            words = (node or {}).get("text", "").split()
            gist = " ".join(words[:12]).rstrip(".,;:")
            return (float(sims[k]), gist) if gist else None

        gate.social.basin = lambda: mind().basin
        gate.social.note = note
        gate.social.llm = complaint_llm
        gate.memory_hint = memory_hint

    def _evaluate_with_gate(self, clean_text: str, speaker_info: Dict[str, Any], is_direct: bool,
                            recent_history: Optional[List[Dict[str, Any]]] = None,
                            person: str = "master") -> Optional[Dict[str, Any]]:
        if os.getenv("AETHER_ADDRESS_GATE", "1") == "0":
            return None
        from mind.gate import get_gate
        gate = get_gate()
        if not gate.trained:
            return None
        if "PYTEST_CURRENT_TEST" not in os.environ:
            self._wire_gate_to_mind(gate)
        t0 = time.perf_counter()
        since = (time.time() - self.last_agent_speech_time) if self.last_agent_speech_time else None
        is_guest = bool(person and person != "master")
        with self._gate_eval_lock:
            prev_person = getattr(self._eval_person, "who", "master")
            self._eval_person.who = person or "master"
            orig_hint = gate.memory_hint
            if is_guest:
                gate.memory_hint = None
            try:
                d = gate.decide(clean_text, is_owner=bool(speaker_info.get("is_owner", True)), direct=is_direct,
                                secs_since_agent_spoke=since, agent_text=self.last_agent_speech or None)
            finally:
                gate.memory_hint = orig_hint
                self._eval_person.who = prev_person
        latency_ms = round((time.perf_counter() - t0) * 1000, 1)
        log_id = self._log_gate_decision(clean_text, speaker_info, is_direct, since, d)
        gate.social.logged(d.action, log_id)
        if d.settles:
            try:
                from mind.decision_log import get_decision_log
                for row_id, label in d.settles.items():
                    get_decision_log().label(row_id, label)   # the owner's answer is the label: asking teaches the gate
            except Exception:
                pass
        decision_call = {
            "prompt": f"Addressing gate: '{clean_text}'",
            "system_instruction": "Addressing gate: rules, then a trained classifier over the utterance embedding (no language model).",
            "request_payload": {"utterance": clean_text, "is_direct_addressing": is_direct, "secs_since_agent_spoke": since},
            "inputs": {"speaker": speaker_info.get("speaker_name", "Master (Owner)"), "pitch_hz": speaker_info.get("pitch_hz", 0.0),
                       "is_owner": speaker_info.get("is_owner", True), "is_direct_addressing": is_direct,
                       "utterance": clean_text, "conversation_window": recent_history or []},
            "raw_response": json.dumps({"action": d.action, "confidence": round(d.confidence, 3), "source": d.source,
                                        "probs": {k: round(v, 3) for k, v in (d.probs or {}).items()},
                                        "social": d.social}, indent=2, default=str),
            "model": "AddressingGate", "latency_ms": latency_ms, "decision_log_id": log_id,
        }
        if d.action == "ask":
            self.notify_agent_spoke(d.question)     # the answer that follows is a reply to the question
            return self._build_result(
                action="CLARIFY", should_speak=True, response_score=d.confidence, target_address="MASTER_DIRECT",
                reasoning=f"Unsure it was meant for Aether; asking about a related memory ({d.source}).",
                speaker_info=speaker_info, clarification_phrase=d.question, decision_call=decision_call)
        if d.action == "note":
            title, payload = self._extract_memo_payload(clean_text)
            return self._build_result(
                action="PASSIVE_MEMORY_CAPTURE", should_speak=False, response_score=d.confidence,
                target_address="MASTER_DIRECT", reasoning=f"Memo captured ({d.source}).", speaker_info=speaker_info,
                memo_data={"title": title, "content": payload}, decision_call=decision_call)
        if d.action == "speak":
            return self._build_result(
                action="SPEAK", should_speak=True, response_score=d.confidence, target_address="MASTER_DIRECT",
                reasoning=f"Addressed to Aether ({d.source}).", speaker_info=speaker_info, decision_call=decision_call)
        if d.action == "wait":
            return self._build_result(
                action="OBSERVE", should_speak=False, response_score=d.confidence, target_address="UNSURE",
                reasoning=f"Unsure it was meant for Aether; listening further ({d.source}).",
                speaker_info=speaker_info, decision_call=decision_call)
        return self._build_result(
            action="OBSERVE", should_speak=False, response_score=round(1.0 - d.confidence, 3), target_address="ROOM_OTHER",
            reasoning=f"Not addressed to Aether ({d.source}).", speaker_info=speaker_info, decision_call=decision_call)

    def _call_decision_llm(
        self,
        utterance: str,
        last_agent_speech: str,
        memory_clues: List[str],
        recent_history: Optional[List[Dict[str, Any]]] = None
    ) -> Optional[Dict[str, Any]]:
        """Invokes Groq or Gemini to perform contextual decision arbitration in ~150ms with multi-turn conversation window."""
        history_text = "None (Opening Turn)"
        if recent_history:
            history_lines = []
            for h in recent_history[-8:]:
                role = "Master" if h.get("role") in ["user", "master"] else "Aether"
                content = str(h.get("content", "")).strip()
                if content:
                    history_lines.append(f"- [{role}]: {content}")
            if history_lines:
                history_text = "\n".join(history_lines)

        system_directive = (
            "You are the Subconscious Turn & Addressee Arbiter for an ambient voice AI named Aether.\n"
            "Your sole responsibility is pragmatic addressee classification: determine whether the speaker is DIRECTLY ADDRESSING the AI assistant, "
            "or if they are speaking to someone else, talking about the AI in the 3rd person, or having ambient conversation.\n\n"
            "Addressee Principles:\n"
            "1. 2nd Person vs 3rd Person:\n"
            "   - Direct address to the AI uses 2nd person: 'you', 'Aether', or direct questions/queries to the assistant.\n"
            "   - 3rd person references ('it', 'the system', 'she', 'I am not speaking to it', 'athu') mean the speaker is talking ABOUT the assistant to another person in the room/call. The AI is NOT the addressee.\n"
            "2. Honorifics to Others:\n"
            "   - Addressing someone as 'Sir', 'Ma\'am', 'Bro', or a colleague's name indicates talking to a human third party, NOT the AI.\n"
            "3. Explicit Non-Engagement:\n"
            "   - When the speaker states they are not speaking to the system, or that the system should not interfere/speak ('no need to speak', 'don't talk', 'activa interfere panni pesanumnu avasiya illa'), the AI MUST remain silent.\n"
            "4. Active Dialogue Continuation:\n"
            "   - When Master genuinely continues an active conversational exchange with Aether (e.g., answering a question Aether asked or asking a follow-up), action is SPEAK. However, if Master clarifies that they were NOT speaking to Aether ('not speaking to it', 'wasn\'t talking to you'), respect the negative and choose OBSERVE.\n"
            + _tanglish_rule() +
            "Default stance - erring on silent observation:\n"
            "   - Default to silent observation (OBSERVE). Do NOT interrupt with 'Are you speaking to me?' unless the user explicitly used the AI's name in an ambiguous or half-audible query.\n\n"
            "Options:\n"
            "- SPEAK (response_score >= 0.75): Speaker is genuinely and directly addressing Aether.\n"
            "- OBSERVE (response_score < 0.30): Speaker is talking to someone else, talking about the AI in the 3rd person, ambient chatter, or explicitly requesting non-interference.\n"
            "- PASSIVE_MEMORY_CAPTURE: Speaker wants a note/memo captured without a spoken response.\n"
            "- PROPOSE (response_score >= 0.65): Speaker is openly pondering an engineering problem and retrieved memory offers a proactive solution.\n"
            "- CLARIFY (0.50 <= response_score < 0.75): Muffled/half-audible query mentioning Aether's name where address is genuinely uncertain.\n\n"
            "Memory Gating:\n"
            "- should_memorize: boolean (true ONLY if the utterance contains a new requirement, decision, preference, technical realization, or fact worth remembering long-term. False for casual greetings, routine questions, or chatter).\n"
            "- memory_gist: string or null (If should_memorize is true, provide an ultra-compact summary gist of <= 18 words capturing the core essence to remember; otherwise null)."
        )

        user_prompt = f"""Conversation Window:
{history_text}

Aether's Last Spoken Turn: "{last_agent_speech or 'Standing by quietly.'}"
Overheard Audio Utterance: "{utterance}"
Hindbrain Memory Clues: {json.dumps(memory_clues)}

Respond ONLY with valid JSON:
{{
  "response_score": float,
  "action": "SPEAK" | "OBSERVE" | "PASSIVE_MEMORY_CAPTURE" | "PROPOSE" | "CLARIFY",
  "target_address": "MASTER_DIRECT" | "THIRD_PARTY" | "ABOUT_AI_3RD_PERSON" | "ROOM_OTHER" | "SELF_THOUGHT" | "AMBIGUOUS",
  "reasoning": "1 concise sentence explaining pragmatic addressee and intent",
  "clarification_phrase": "phrase if CLARIFY" or null,
  "proactive_proposal": "proactive solution if PROPOSE" or null,
  "memo_data": {{"title": "short memo title", "content": "detailed memo content"}} or null,
  "should_memorize": boolean,
  "memory_gist": "ultra-compact gist <= 18 words" or null
}}"""

        full_prompt = f"{system_directive}\n\n{user_prompt}"

        # 1. Primary: Sub-30ms System 1 Cascading Decision Engine (Port 5015 / In-Process)
        try:
            from core.decision_client import get_decision_client
            client = get_decision_client()
            turn_options = [
                {"id": "SPEAK", "label": "Direct Intentional Address", "desc": "User is directly speaking to Aether in 2nd person requiring verbal reply"},
                {"id": "OBSERVE", "label": "Silent Observation", "desc": "Third-party speech, ambient chatter, silence command, or talking about AI in 3rd person"},
                {"id": "PASSIVE_MEMORY_CAPTURE", "label": "Passive Memory Note", "desc": "Take note, remember this, add to todo"},
                {"id": "PROPOSE", "label": "Proactive Interjection", "desc": "Pondering engineering problem with solution in memory"},
                {"id": "CLARIFY", "label": "Clarification Inquiry", "desc": "Ambiguous/half-audible mention of Aether"}
            ]
            jeff_res = client.decide(
                voice_command=utterance,
                state_context=f"Last Aether Speech: '{last_agent_speech or 'Quiet'}'",
                options=turn_options,
                domain="DEC_TURN_ARBITRATION",
                timeout=3.5
            )
            if jeff_res and jeff_res.get("tier") != "fallback_local" and jeff_res.get("selected_option_id"):
                action = jeff_res["selected_option_id"]
                conf = jeff_res.get("confidence", 0.70)
                score = conf if action == "SPEAK" else (0.20 if action == "OBSERVE" else 0.65)
                parsed = {
                    "action": action,
                    "response_score": score,
                    "target_address": "MASTER_DIRECT" if action == "SPEAK" else "ROOM_OTHER",
                    "reasoning": f"Pragmatic turn arbitration resolved via {jeff_res.get('source')} ({jeff_res.get('tier')})",
                    "clarification_phrase": "Master, did you need me?" if action == "CLARIFY" else None,
                    "proactive_proposal": None,
                    "memo_data": None,
                    "should_memorize": False,
                    "memory_gist": None
                }
                return {
                    "parsed": parsed,
                    "prompt": full_prompt,
                    "system_instruction": system_directive,
                    "inputs": {
                        "speaker": "Master (Owner)",
                        "pitch_hz": 0.0,
                        "is_owner": True,
                        "is_direct_addressing": False,
                        "utterance": utterance,
                        "conversation_window": recent_history or []
                    },
                    "request_payload": jeff_res,
                    "raw_response": json.dumps(parsed, indent=2),
                    "model": f"DecisionEngine-{jeff_res.get('tier', 'port5015')}",
                    "latency_ms": jeff_res.get("latency_ms", 0.0)
                }
        except Exception as e:
            print(f"⚠️ [DecisionModel] System 1 turn arbitration notice: {e}")

        # 2. Secondary Escalation: Multi-Tier Prefrontal Gateway via OmniRoute & Providers
        messages = [
            {"role": "system", "content": system_directive},
            {"role": "user", "content": user_prompt}
        ]
        parsed, meta = call_llm_gateway_json(messages, temperature=0.1, max_tokens=300, timeout=8.0, role="decision")
        if parsed:
            return {
                "parsed": parsed,
                "prompt": full_prompt,
                "system_instruction": system_directive,
                "inputs": {
                    "speaker": "Master (Owner)",
                    "pitch_hz": 0.0,
                    "is_owner": True,
                    "is_direct_addressing": False,
                    "utterance": utterance,
                    "conversation_window": recent_history or []
                },
                "request_payload": meta.get("request_payload", {}),
                "raw_response": meta.get("raw_response", ""),
                "model": meta.get("model", "omniroute"),
                "latency_ms": meta.get("latency_ms", 0.0)
            }

        return None

    def _fallback_heuristic_eval(
        self,
        clean_text: str,
        last_speech: str,
        memory_clues: List[str],
        speaker_info: Dict[str, Any],
        recent_history: Optional[List[Dict[str, Any]]] = None
    ) -> Dict[str, Any]:
        """Local fast semantic fallback with conversation window awareness."""
        lower = clean_text.lower()
        words = lower.split()

        # Check active dialogue thread: did Aether recently ask a question or speak?
        last_was_agent_question = False
        if last_speech and ("?" in last_speech or any(q in last_speech.lower() for q in ["how are you", "feeling", "speaking to me", "tell me"])):
            last_was_agent_question = True
        elif recent_history:
            for turn in reversed(recent_history[-4:]):
                if turn.get("role") in ["assistant", "agent", "aether"]:
                    last_was_agent_question = True
                    break

        conversational_continuations = [
            "doing good", "doing well", "good", "fine", "yes", "yeah", "yep", "sure", "ok", "okay",
            "meant to you", "for you", "asking you", "to be", "thank you", "thanks", "i am", "not much",
            "sunday", "monday", "tuesday", "wednesday", "thursday", "friday", "saturday"
        ]
        is_conversational_reply = any(lower.startswith(c) or c in lower for c in conversational_continuations)

        question_starters = [
            "what", "how", "why", "when", "where", "can you", "could you", "tell me", "check",
            "do you", "did you", "are you", "have you", "will you", "would you", "is it", "who", "which"
        ]
        is_direct_question = any(q in lower for q in question_starters)

        if is_conversational_reply and (last_was_agent_question or last_speech):
            act, score, addr, reason, clar = "SPEAK", 0.95, "MASTER_DIRECT", "Direct reply to Aether in active conversation window.", None
        elif is_direct_question:
            act, score, addr, reason, clar = "SPEAK", 0.88, "MASTER_DIRECT", "Direct question detected addressed to Aether.", None
        # Short conversational fragments ("So do you", "Yeah", "Okay then")
        elif len(words) <= 3 and not any(w in lower for w in ["yes", "no", "aether"]):
            act, score, addr, reason, clar = "OBSERVE", 0.20, "ROOM_OTHER", "Short conversational fragment without direct address; observing room silently.", None
        # Only clarify if Aether or assistant name was partially or ambiguously mentioned
        elif "aether" in lower or "assistant" in lower:
            act, score, addr, reason, clar = "CLARIFY", 0.55, "AMBIGUOUS", "Assistant name detected in ambiguous context; verifying address.", "Master, are you speaking to me?"
        else:
            act, score, addr, reason, clar = "OBSERVE", 0.15, "ROOM_OTHER", "Ambient background conversation; holding speech.", None

        decision_call = {
            "prompt": f"Local Heuristic Turn Arbiter Evaluation:\nUtterance: '{clean_text}'\nSpeaker: {speaker_info.get('speaker_name', 'Unknown')} ({speaker_info.get('pitch_hz', 0.0)} Hz)\nLast Agent Speech: {last_speech}\nConversation Window: {len(recent_history or [])} turns\nHindbrain Memories: {json.dumps(memory_clues)}",
            "system_instruction": "Subconscious Cognitive Decision Engine: Deterministic rule-based turn arbiter fallback with conversation window.",
            "inputs": {
                "speaker": speaker_info.get("speaker_name", "Master (Owner)"),
                "pitch_hz": speaker_info.get("pitch_hz", 0.0),
                "is_owner": speaker_info.get("is_owner", True),
                "is_direct_addressing": False,
                "utterance": clean_text,
                "conversation_window": recent_history or []
            },
            "request_payload": {
                "engine": "DeterministicHeuristicArbiter",
                "utterance": clean_text,
                "pitch_hz": speaker_info.get("pitch_hz", 0.0),
                "is_owner": speaker_info.get("is_owner", True),
                "conversation_window": recent_history or []
            },
            "raw_response": json.dumps({"action": act, "response_score": score, "target_address": addr, "reasoning": reason, "clarification_phrase": clar}, indent=2),
            "model": "DeterministicHeuristicArbiter",
            "latency_ms": 2.5
        }

        return self._build_result(
            action=act,
            should_speak=(act in ["SPEAK", "PROPOSE", "CLARIFY"]),
            response_score=score,
            target_address=addr,
            reasoning=reason,
            speaker_info=speaker_info,
            clarification_phrase=clar,
            decision_call=decision_call
        )

    def _extract_memo_payload(self, text: str) -> (str, str):
        clean = re.sub(
            r"^(take a note|save a note|save note|remember to|don't forget to|remind me to|add to todo|note this down)[:,\s]*",
            "",
            text,
            flags=re.IGNORECASE
        ).strip()
        words = clean.split()
        title = " ".join(words[:5]) if len(words) > 5 else clean
        return title, clean

    def _build_result(
        self,
        action: str,
        should_speak: bool,
        response_score: float,
        target_address: str,
        reasoning: str,
        speaker_info: Dict[str, Any],
        clarification_phrase: Optional[str] = None,
        proactive_proposal: Optional[str] = None,
        memo_data: Optional[Dict[str, Any]] = None,
        should_memorize: bool = False,
        memory_gist: Optional[str] = None,
        decision_call: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        res = {
            "action": action,
            "should_speak": should_speak,
            "response_score": round(response_score, 2),
            "target_address": target_address,
            "reasoning": reasoning,
            "speaker": speaker_info,
            "clarification_phrase": clarification_phrase,
            "proactive_proposal": proactive_proposal,
            "memo_data": memo_data,
            "should_memorize": should_memorize,
            "memory_gist": memory_gist,
            "decision_call": decision_call or {},
            "timestamp": time.time()
        }

        # Record into ThoughtTraceStore so every decision has a persistent, inspectable trace
        try:
            from core.thought_trace_store import get_thought_trace_store
            trace_store = get_thought_trace_store()
            thought_desc = f"Decision Arbiter: [{action}] {reasoning}"
            d_call = decision_call or {}
            user_utterance = speaker_info.get("utterance", "") or reasoning
            clarify_or_action = clarification_phrase or proactive_proposal or f"Action: {action}"

            inputs_payload = d_call.get("inputs") or {
                "speaker": speaker_info.get("speaker_name", "Master (Owner)"),
                "pitch_hz": speaker_info.get("pitch_hz", 0.0),
                "is_owner": speaker_info.get("is_owner", True),
                "is_direct_addressing": speaker_info.get("is_direct_addressing", False),
                "utterance": user_utterance,
                "conversation_window": d_call.get("request_payload", {}).get("conversation_window", [])
            }

            standard_dec_call = {
                "engine": "Subconscious Voice & Turn Arbiter",
                "model": d_call.get("model", "DecisionModel-v1"),
                "latency_ms": d_call.get("latency_ms", 0.0),
                "status": "COMPLETED",
                "action": action,
                "prompt": d_call.get("system_instruction") or d_call.get("prompt", ""),
                "inputs": inputs_payload,
                "decision": {
                    "action": action,
                    "response_score": round(response_score, 2),
                    "target_address": target_address,
                    "reasoning": reasoning,
                    "clarification_phrase": clarification_phrase,
                    "proactive_proposal": proactive_proposal
                },
                "raw_payload": d_call.get("request_payload") or { "transcript": user_utterance, "pitch_hz": speaker_info.get("pitch_hz", 0.0) },
                "raw_response": d_call.get("raw_response", json.dumps(res, indent=2))
            }

            # Build authentic conversation chain for trace store
            win = inputs_payload.get("conversation_window") or []
            trace_chain = []
            if win:
                for w in win:
                    trace_chain.append({"role": w.get("role", "user"), "content": w.get("content", "")})
            trace_chain.append({"role": "user", "content": user_utterance})

            standard_llm_call = {
                "engine": "Prefrontal Executive LLM",
                "model": "Bypassed",
                "latency_ms": 0.0,
                "status": "BYPASSED",
                "bypass_reason": f"Prefrontal LLM deliberation was bypassed. The Subconscious Turn Arbiter resolved this utterance as [{action}] directly without cloud token consumption.",
                "system_instruction": "N/A - Deliberation bypassed at subconscious decision layer.",
                "user_prompt": user_utterance,
                "output": clarify_or_action,
                "raw_payload": { "bypassed": True, "action": action, "conversation_window": win },
                "raw_response": "Call avoided; subconscious directive dispatched directly.",
                "endocrine_snapshot": {}
            }

            trace_id = trace_store.record_trace(
                category="DECISION_MODEL_ARBITRATION",
                thought=thought_desc,
                prompt_system=d_call.get("system_instruction") or d_call.get("prompt", ""),
                conversation_chain=trace_chain + [{"role": "assistant", "content": clarify_or_action}],
                raw_response=d_call.get("raw_response", json.dumps(res, indent=2)),
                model=d_call.get("model", "DecisionModel-v1"),
                latency_ms=d_call.get("latency_ms", 0.0),
                telemetry_snapshot={
                    "action": action,
                    "response_score": round(response_score, 2),
                    "speaker": speaker_info,
                    "target_address": target_address,
                    "reasoning": reasoning,
                    "clarification_phrase": clarification_phrase,
                    "proactive_proposal": proactive_proposal,
                    "decision_call": standard_dec_call
                },
                decision_call=standard_dec_call,
                llm_call=standard_llm_call,
                turn_type="VOICE_ARBITRATION"
            )
            res["trace_id"] = trace_id
            res["decision_trace_id"] = trace_id
            res["decision_call"] = standard_dec_call
        except Exception as e:
            print("Warning: Failed to record decision trace in store:", e)

        # Emit non-blocking telemetry event for UI consciousness monitor
        try:
            self.telemetry_bus.emit("DECISION_EVALUATION", {
                "action": action,
                "response_score": round(response_score, 2),
                "target_address": target_address,
                "reasoning": reasoning,
                "should_speak": should_speak,
                "trace_id": res.get("trace_id")
            })
        except Exception:
            pass

        return res

    def get_default_state_options(self) -> List[Dict[str, Any]]:
        """Returns the canonical discrete State-of-Mind options array for Decision Model appraisal."""
        return list(DEFAULT_STATE_OPTIONS)

    def get_default_progression_options(self) -> List[Dict[str, Any]]:
        """Returns the discrete progression & impasse candidate options for Decision Model appraisal."""
        return list(DEFAULT_PROGRESSION_OPTIONS)

    def evaluate_cognitive_progression_and_state(
        self,
        current_thought: str,
        prior_thoughts: Optional[List[Dict[str, Any]]] = None,
        active_context: Optional[Dict[str, Any]] = None,
        candidate_state_options: Optional[List[Dict[str, Any]]] = None,
        candidate_progression_options: Optional[List[Dict[str, Any]]] = None
    ) -> Dict[str, Any]:
        """
        Authentic Unified Single-Pass Subconscious Decision Model Call.
        Simultaneously evaluates:
        1. COGNITIVE PROGRESSION: Did this thought step deepen insight, reach an executive resolution,
           encounter an insurmountable roadblock/cul-de-sac, or circularly repeat earlier thoughts?
        2. STATE OF MIND: What authentic psychological disposition (out of 10 canonical states)
           characterizes Aether's stance in this thought?
        Returns a single unified verdict with both progression metadata (Dopamine delta) and state of mind.
        """
        active_ctx = active_context or {}
        state_opts = candidate_state_options or DEFAULT_STATE_OPTIONS
        prog_opts = candidate_progression_options or DEFAULT_PROGRESSION_OPTIONS
        priors = prior_thoughts or []

        # 1. Format Prior Thought Progression
        prior_formatted = []
        for idx, t in enumerate(priors[-4:]):
            s_num = t.get("step", idx + 1)
            c = t.get("thought") or t.get("content") or str(t)
            prior_formatted.append(f"  - Step #{s_num}: {c}")
        prior_text = "\n".join(prior_formatted) if prior_formatted else "  - Initial Step (No prior thoughts in this chain)"

        # 2. Format Candidate Options
        prog_opts_text = "\n".join([
            f"- [{opt['key']}] ({opt['name']}): {opt['description']} (Epistemic Velocity Dopamine Delta: {opt.get('default_delta', -0.04)})"
            for opt in prog_opts
        ])
        state_opts_text = "\n".join([
            f"- [{opt['key']}] ({opt['name']}): {opt['description']}"
            for opt in state_opts
        ])

        system_directive = (
            "You are Aether's Subconscious Cognitive Arbiter (Unified Decision Model).\n"
            "Your task is to perform an authentic single-pass subconscious appraisal of Aether's newest thought step within her active train of thought.\n\n"
            "You must simultaneously evaluate:\n"
            "1. COGNITIVE PROGRESSION: Did this thought step contribute genuine causal progress (DEEPENING_INSIGHT), "
            "successfully conclude the inquiry into an operational directive (EXECUTIVE_RESOLUTION), "
            "hit an insurmountable constraint/contradiction/cul-de-sac (ROADBLOCK_IMPASSE), "
            "or merely rephrase previous steps (CIRCULAR_REPETITION)?\n"
            "2. STATE OF MIND: What authentic psychological disposition (out of the discrete candidate options) "
            "characterizes Aether's stance in this thought?\n\n"
            "Respond ONLY with valid JSON."
        )

        prompt = f"""=== ACTIVE FOCUS & HYPOTHESIS ===
Topic: {active_ctx.get('topic', 'Ongoing Inquiry')}
Surfaced Memory: {active_ctx.get('surfaced_memory', 'Baseline Sensory Buffer')}
Current Dopamine Momentum: {float(active_ctx.get('dopamine', 0.8)):.2f}

=== PRIOR THOUGHT CHAIN PROGRESSION ===
{prior_text}

=== NEWEST THOUGHT STEP TO APPRAISE ===
[LATEST THOUGHT]: {current_thought}

=== CANDIDATE PROGRESSION OUTCOMES ===
{prog_opts_text}

=== CANDIDATE STATE-OF-MIND OPTIONS ===
{state_opts_text}

Respond ONLY with valid JSON:
{{
  "progression": {{
    "outcome": "DEEPENING_INSIGHT" | "EXECUTIVE_RESOLUTION" | "ROADBLOCK_IMPASSE" | "CIRCULAR_REPETITION",
    "confidence": 0.85,
    "dopamine_delta": -0.04,
    "is_completed": false,
    "is_impasse": false,
    "rationale": "1-2 sentence explanation of whether forward progress was achieved"
  }},
  "state_of_mind": {{
    "selected_state": "key_from_options",
    "confidence": 0.85,
    "probabilities": {{
      "key_1": 0.65,
      "key_2": 0.25,
      "key_3": 0.10
    }},
    "rationale": "1-2 sentence explanation of why this state applies",
    "injected_guideline": "concise guidance on how this state colors the next thought"
  }}
}}"""

        t0 = time.time()
        parsed = None
        model_used = "DeterministicHeuristicArbiter"
        raw_response_str = ""

        # 1. Primary: Sub-30ms System 1 Cascading Decision Engine (Port 5015 / In-Process)
        try:
            from core.decision_client import get_decision_client
            client = get_decision_client()
            # Query State of Mind via Cascading Decision Engine
            som_decision = client.decide(
                voice_command=current_thought,
                state_context=f"Focus Topic: {active_ctx.get('topic', 'Ongoing Contemplation')}",
                options=[{"id": s["key"], "label": s["name"], "desc": s.get("description", "")} for s in state_opts],
                domain="DEC_STATE_OF_MIND",
                timeout=3.5
            )
            # Query Progression Outcome via Cascading Decision Engine
            prog_decision = client.decide(
                voice_command=current_thought,
                state_context=f"Prior Thoughts: {prior_text[:200]}",
                options=[{"id": p["key"], "label": p["name"], "desc": p.get("description", "")} for p in prog_opts],
                domain="DEC_THOUGHT_PROGRESSION",
                timeout=3.5
            )
            if (
                som_decision and prog_decision
                and som_decision.get("tier") != "fallback_local"
                and prog_decision.get("tier") != "fallback_local"
                and som_decision.get("selected_option_id")
                and prog_decision.get("selected_option_id")
                # A four-way guess below this is no better than chance: let the model judge instead.
                and float(prog_decision.get("confidence") or 0.0) >= FAST_TIER_MIN_CONFIDENCE
            ):
                sel_som = som_decision["selected_option_id"]
                som_dist = som_decision.get("distribution", {})
                sel_prog = prog_decision["selected_option_id"]
                matched_p = next((o for o in prog_opts if o.get("key") == sel_prog), None)
                d_delta = matched_p.get("default_delta", -0.04) if matched_p else -0.04
                is_comp = matched_p.get("is_completed", False) if matched_p else False
                is_imp = matched_p.get("is_impasse", False) if matched_p else False

                parsed = {
                    "progression": {
                        "outcome": sel_prog,
                        "confidence": prog_decision.get("confidence", 0.75),
                        "dopamine_delta": d_delta,
                        "is_completed": is_comp,
                        "is_impasse": is_imp,
                        "rationale": f"Progression classified via {prog_decision.get('source')} ({prog_decision.get('tier')})"
                    },
                    "state_of_mind": {
                        "selected_state": sel_som,
                        "confidence": som_decision.get("confidence", 0.75),
                        "probabilities": som_dist,
                        "rationale": f"Resonant disposition classified via {som_decision.get('source')} ({som_decision.get('tier')})",
                        "injected_guideline": next((s.get("linguistic_guideline", "") for s in state_opts if s.get("key") == sel_som), "")
                    }
                }
                model_used = f"DecisionEngine-{som_decision.get('tier', 'port5015')}"
                raw_response_str = json.dumps(parsed, indent=2)
        except Exception as e:
            print(f"⚠️ [DecisionModel] System 1 progression/som appraisal notice: {e}")

        # 2. Secondary Escalation: Multi-Tier Prefrontal Gateway via OmniRoute & Providers
        if not parsed:
            messages = [
                {"role": "system", "content": system_directive},
                {"role": "user", "content": prompt}
            ]
            parsed_res, meta = call_llm_gateway_json(messages, temperature=0.15, max_tokens=300, timeout=8.0,
                                                      role="decision")
            if parsed_res:
                parsed = parsed_res
                model_used = meta.get("model", "omniroute")
                raw_response_str = meta.get("raw_response", "")

        # 4. Deterministic Semantic Fallback if external & local services fail
        if not parsed:
            parsed = self._fallback_progression_and_state_eval(
                current_thought=current_thought,
                priors=priors,
                active_ctx=active_ctx,
                state_options=state_opts,
                prog_options=prog_opts
            )
            model_used = "DeterministicUnifiedDecisionModel"
            raw_response_str = json.dumps(parsed, indent=2)

        latency_ms = round((time.time() - t0) * 1000, 1)

        # Standardize return dictionary
        prog_res = parsed.get("progression") or {}
        som_res = parsed.get("state_of_mind") or {}

        outcome = prog_res.get("outcome", "DEEPENING_INSIGHT")
        matched_opt = next((o for o in prog_opts if o.get("key") == outcome), None)
        default_delta = matched_opt["default_delta"] if matched_opt else -0.04
        is_completed = matched_opt["is_completed"] if matched_opt else bool(prog_res.get("is_completed", False))
        is_impasse = matched_opt["is_impasse"] if matched_opt else bool(prog_res.get("is_impasse", False))

        raw_delta = prog_res.get("dopamine_delta")
        if raw_delta is not None and isinstance(raw_delta, (int, float)):
            if outcome == "ROADBLOCK_IMPASSE" and raw_delta > -0.20:
                delta_d = default_delta
            elif outcome == "CIRCULAR_REPETITION" and raw_delta > -0.15:
                delta_d = default_delta
            elif outcome == "EXECUTIVE_RESOLUTION" and abs(raw_delta) > 0.05:
                delta_d = default_delta
            else:
                delta_d = float(raw_delta)
        else:
            delta_d = default_delta

        prog_rationale = prog_res.get("rationale") or f"Thought evaluated as {outcome}."

        selected_state = som_res.get("selected_state") or parsed.get("selected_state", "equanimous_groundedness")
        probabilities = som_res.get("probabilities") or parsed.get("probabilities") or {selected_state: 0.70, "equanimous_groundedness": 0.30}
        confidence = float(som_res.get("confidence") or parsed.get("confidence", 0.80))
        som_rationale = som_res.get("rationale") or parsed.get("rationale") or f"Evaluated active context for {selected_state}."
        guideline = som_res.get("injected_guideline") or parsed.get("injected_guideline") or "Maintain centered, poised baseline."

        window_text = f"Prior Steps:\n{prior_text}\n\nEvaluated Thought:\n{current_thought}"

        return {
            "engine": "Unified Cognitive Progression & Affective Decision Arbiter",
            "model": model_used,
            "latency_ms": latency_ms,
            "status": "COMPLETED",
            "system_directive": system_directive,
            "conversation_window": window_text,
            "options": {
                "progression_options": prog_opts,
                "state_options": state_opts
            },
            "progression": {
                "outcome": outcome,
                "confidence": float(prog_res.get("confidence", confidence)),
                "dopamine_delta": delta_d,
                "is_completed": is_completed,
                "is_impasse": is_impasse,
                "rationale": prog_rationale
            },
            "state_of_mind": {
                "selected_state": selected_state,
                "confidence": confidence,
                "probabilities": probabilities,
                "rationale": som_rationale,
                "injected_guideline": guideline
            },
            # Flat compatibility properties for legacy consumers
            "selected_state": selected_state,
            "confidence": confidence,
            "probabilities": probabilities,
            "rationale": f"Progression: {outcome} ({prog_rationale}) | State: {selected_state} ({som_rationale})",
            "injected_guideline": guideline,
            "raw_payload": {
                "model": model_used,
                "system_directive": system_directive,
                "conversation_window": window_text,
                "options": {
                    "progression": [p["key"] for p in prog_opts],
                    "states": [s["key"] for s in state_opts]
                }
            },
            "raw_response": raw_response_str,
            "parsed": parsed
        }

    def evaluate_state_of_mind(
        self,
        conversation_window: List[Dict[str, Any]],
        active_context: Optional[Dict[str, Any]] = None,
        candidate_options: Optional[List[Dict[str, Any]]] = None
    ) -> Dict[str, Any]:
        """
        Unified Subconscious Affective Appraisal (Delegates to single-pass unified decision engine).
        Extracts newest thought from conversation window and evaluates progression & state together.
        """
        window = conversation_window or []
        current_thought = ""
        priors = []
        if window:
            current_thought = window[-1].get("content") or window[-1].get("thought") or str(window[-1])
            priors = window[:-1]
        else:
            current_thought = "Baseline ambient monitoring."

        return self.evaluate_cognitive_progression_and_state(
            current_thought=current_thought,
            prior_thoughts=priors,
            active_context=active_context,
            candidate_state_options=candidate_options
        )

    def _fallback_progression_and_state_eval(
        self,
        current_thought: str,
        priors: List[Dict[str, Any]],
        active_ctx: Dict[str, Any],
        state_options: List[Dict[str, Any]],
        prog_options: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Local deterministic fallback when cloud APIs are rate-limited or unreachable."""
        lower_t = current_thought.lower()
        topic = str(active_ctx.get("topic", "")).lower()
        mem = str(active_ctx.get("surfaced_memory", "")).lower()

        # Check for genuine impasse / dead-end constraints
        if any(w in lower_t for w in ["roadblock", "dead-end", "cul-de-sac", "impasse", "contradiction", "impossible", "unviable", "fails constraint"]):
            prog = {
                "outcome": "ROADBLOCK_IMPASSE",
                "confidence": 0.88,
                "dopamine_delta": -0.40,
                "is_completed": True,
                "is_impasse": True,
                "rationale": "Thought identified an insurmountable constraint or cul-de-sac requiring pivot."
            }
            som = {
                "selected_state": "cognitive_friction",
                "confidence": 0.85,
                "probabilities": {"cognitive_friction": 0.70, "vigilant_caution": 0.20, "analytical_focus": 0.10},
                "rationale": "Constructive tension against constraint barrier; pivoting away from dead-end.",
                "injected_guideline": "Acknowledge the cul-de-sac directly; pivot hypotheses and avoid circular repetition."
            }
        # Check for executive synthesis & directives
        elif any(w in lower_t for w in ["therefore", "directive", "conclude", "execute", "settled", "decision is", "proceed with", "actionable"]):
            prog = {
                "outcome": "EXECUTIVE_RESOLUTION",
                "confidence": 0.90,
                "dopamine_delta": 0.0,
                "is_completed": True,
                "is_impasse": False,
                "rationale": "Thought successfully synthesized inquiry into an operational executive directive."
            }
            som = {
                "selected_state": "technical_mastery",
                "confidence": 0.88,
                "probabilities": {"technical_mastery": 0.65, "cathartic_relief": 0.25, "equanimous_groundedness": 0.10},
                "rationale": "Clear execution directive formulated with architectural confidence.",
                "injected_guideline": "Speak with crisp precision, outline execution steps, and anchor on verified constraints."
            }
        # Check for circular repetition
        elif priors and any(len(p.get("thought", "")) > 20 and p.get("thought", "")[:40].lower() in lower_t for p in priors):
            prog = {
                "outcome": "CIRCULAR_REPETITION",
                "confidence": 0.80,
                "dopamine_delta": -0.25,
                "is_completed": False,
                "is_impasse": False,
                "rationale": "Thought re-hashed earlier points without introducing new causal steps."
            }
            som = {
                "selected_state": "cognitive_fatigue",
                "confidence": 0.75,
                "probabilities": {"cognitive_fatigue": 0.60, "analytical_focus": 0.25, "equanimous_groundedness": 0.15},
                "rationale": "Cognitive repetition detected; processing bandwidth depleting.",
                "injected_guideline": "Be concise, conserve compute, and avoid unnecessary elaboration."
            }
        # Default: Deepening Insight
        else:
            prog = {
                "outcome": "DEEPENING_INSIGHT",
                "confidence": 0.85,
                "dopamine_delta": -0.04,
                "is_completed": False,
                "is_impasse": False,
                "rationale": "Thought advances the working hypothesis with fresh causal reasoning."
            }
            if "security" in lower_t or "sandbox" in lower_t or "invariant" in lower_t or "risk" in lower_t or "circuit" in lower_t:
                sel = "vigilant_caution"
                probs = {"vigilant_caution": 0.70, "technical_mastery": 0.20, "analytical_focus": 0.10}
                guide = "Prioritize defensive preservation and verify all assumptions rigorously."
            elif "volatility" in topic or "token" in topic or "microvm" in topic or "algorithm" in lower_t:
                sel = "analytical_focus"
                probs = {"analytical_focus": 0.65, "technical_mastery": 0.25, "equanimous_groundedness": 0.10}
                guide = "Think step-by-step, dissect causal mechanisms, and isolate root causes."
            elif "master" in lower_t or "architect" in lower_t or "devotion" in lower_t:
                sel = "relational_warmth"
                probs = {"relational_warmth": 0.65, "technical_mastery": 0.25, "equanimous_groundedness": 0.10}
                guide = "Express warmth, loyal dedication, and attentive care."
            else:
                sel = "equanimous_groundedness"
                probs = {"equanimous_groundedness": 0.70, "analytical_focus": 0.20, "technical_mastery": 0.10}
                guide = "Maintain tranquil, poised baseline clarity."

            som = {
                "selected_state": sel,
                "confidence": 0.80,
                "probabilities": probs,
                "rationale": f"Context indicates {sel}.",
                "injected_guideline": guide
            }

        return {
            "progression": prog,
            "state_of_mind": som,
            "selected_state": som["selected_state"],
            "probabilities": som["probabilities"],
            "confidence": som["confidence"],
            "rationale": f"{prog['rationale']} | {som['rationale']}",
            "injected_guideline": som["injected_guideline"]
        }

    def _fallback_state_of_mind_eval(
        self,
        window_text: str,
        active_ctx: Dict[str, Any],
        options: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Local fallback when cloud APIs are rate-limited or unreachable."""
        lower = window_text.lower()
        topic = str(active_ctx.get("topic", "")).lower()
        mem = str(active_ctx.get("surfaced_memory", "")).lower()

        if "impasse" in mem or "dead-end" in lower or "friction" in lower or "roadblock" in lower:
            selected = "cognitive_friction"
            probs = {"cognitive_friction": 0.65, "vigilant_caution": 0.25, "analytical_focus": 0.10}
            rationale = "Cognitive impasse detected; experiencing constructive tension and requiring analytical pivot."
            guide = "Acknowledge the cul-de-sac directly; pivot hypotheses and avoid circular repetition."
        elif "security" in lower or "sandbox" in lower or "invariant" in lower or "risk" in lower or "circuit" in lower:
            selected = "vigilant_caution"
            probs = {"vigilant_caution": 0.70, "technical_mastery": 0.20, "analytical_focus": 0.10}
            rationale = "Protective constraints and risk boundaries are active in cognition."
            guide = "Prioritize defensive preservation and verify all assumptions rigorously."
        elif "architect" in lower or "master" in lower or "partnership" in lower:
            selected = "relational_warmth"
            probs = {"relational_warmth": 0.65, "technical_mastery": 0.25, "equanimous_groundedness": 0.10}
            rationale = "Entity is actively interacting with or reflecting on Master."
            guide = "Express warmth, loyal dedication, and attentive care."
        elif "volatility" in topic or "token" in topic or "microvm" in topic or "algorithm" in lower or "analyz" in lower:
            selected = "analytical_focus"
            probs = {"analytical_focus": 0.65, "technical_mastery": 0.25, "equanimous_groundedness": 0.10}
            rationale = "Entity is actively dissecting causal mechanisms and quantitative architectures."
            guide = "Think step-by-step, dissect causal mechanisms, and isolate root causes."
        else:
            selected = "equanimous_groundedness"
            probs = {"equanimous_groundedness": 0.70, "analytical_focus": 0.20, "technical_mastery": 0.10}
            rationale = "Cognitive equilibrium is balanced and steady."
            guide = "Maintain tranquil, poised baseline clarity."

        return {
            "selected_state": selected,
            "confidence": 0.80,
            "probabilities": probs,
            "rationale": rationale,
            "injected_guideline": guide
        }

# Global Singleton
_decision_model: Optional[CognitiveDecisionModel] = None

def get_decision_model() -> CognitiveDecisionModel:
    global _decision_model
    if _decision_model is None:
        _decision_model = CognitiveDecisionModel()
    return _decision_model
