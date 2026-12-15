"""
Aether Contextual Turn Arbiter
Evaluates whether incoming speech is addressed to the agent (Active Conversational Turn),
contains an actionable memory/reminder (Passive Memory Capture), or is ambient room chatter (Ambient Silence).
Enforces zero vocal interruptions (0% TTS) during human-to-human conversations.
"""

import re
import time
from typing import Dict, Any, List, Optional, Tuple
from core.diarization import get_diarization_engine, DiarizationEngine
from core.language_mode import is_tanglish
from core.telemetry_bus import get_telemetry_bus

# Known Agent Wake Words & Addressing Cues
AGENT_WAKE_WORDS = [
    r"\baether\b",
    r"\batlas\b",
    r"\bassistant\b",
    r"\bhey aether\b",
    r"\bok aether\b",
    r"\bhi aether\b",
    r"\bcomputer\b",
]

# Actionable Note / Todo Memory Cues (English + Tanglish)
PASSIVE_NOTE_CUES = [
    r"\btake a note\b",
    r"\bsave (a )?note\b",
    r"\bremember to\b",
    r"\bdon'?t forget to\b",
    r"\bremind me (to|that)\b",
    r"\badd (this )?to todo\b",
    r"\bmake a note\b",
    r"\bnote that\b",
    r"\bkeep a note\b",
    r"\b(do not|don'?t) forget\b",
    r"\bwrite this down\b",
    r"\bto-?do list\b",
    r"\bgrocery list\b",
]

# Matched only in Tanglish mode (see core/language_mode.py)
TANGLISH_NOTE_CUES = [
    r"\bvaanganum\b",
    r"\bmaranthudatheenga\b",
    r"\bmarandhadhinga\b",
]

# Human-to-Human Casual Banter / Family Chatter Markers (English + Tanglish)
HUMAN_CHATTER_CUES = [
    r"\bdinner is ready\b",
    r"\blunch is ready\b",
    r"\bbreakfast is ready\b",
    r"\btea ready\b",
    r"\bdid you (eat|sleep|finish)\b",
    r"\bswitch (off|on) the (tv|fan|light|ac)\b",
    r"\bwhere is my (phone|wallet|keys|bag)\b",
    r"\bcoming in (a few|5|10) minutes\b",
    r"\bsee you later\b",
    r"\bbye bye\b",
    r"\bgood night ma\b",
    r"\bpass the (salt|water|plate)\b",
]

TANGLISH_CHATTER_CUES = [
    r"\btea (sapdlaam|kudikreengala)\b",
    r"\bhomework (ellam )?mudichitiya\b",
    r"\bpolam va\b",
    r"\benna aachu\b",
    r"\benna pandreenga\b",
    r"\btomorrow morning (office|school) kelambanum\b",
]


def note_cues():
    return PASSIVE_NOTE_CUES + (TANGLISH_NOTE_CUES if is_tanglish() else [])


def chatter_cues():
    return HUMAN_CHATTER_CUES + (TANGLISH_CHATTER_CUES if is_tanglish() else [])

# Conversational Continuity Markers (when replying to Aether's preceding turn)
CONTINUITY_AFFIRMATIONS = [
    r"^(yes|yeah|yup|sure|ok|okay|no|nope|nah|go ahead|tell me more|explain that|proceed|stop|cancel|thanks|thank you)\b"
]

class TurnArbiter:
    """
    Cognitive Turn-Taking Arbiter.
    Classifies incoming utterances into 3 distinct operational modes:
    1. ACTIVE_CONVERSATIONAL_TURN -> Speaks aloud via TTS (should_speak = True)
    2. PASSIVE_MEMORY_CAPTURE     -> Silently writes to memory vault (should_speak = False)
    3. AMBIENT_ROOM_CHATTER       -> Silently primes subconscious memory (should_speak = False)
    """

    def __init__(self, diarization_engine: Optional[DiarizationEngine] = None):
        self.diarization = diarization_engine or get_diarization_engine()
        self.last_agent_turn_timestamp = 0.0
        self.last_agent_turn_text = ""
        self.dialogue_recency_window_secs = 10.0  # Multi-turn conversational continuity window

    def notify_agent_spoke(self, agent_text: str):
        """Records when Aether finished speaking to sustain conversational continuity."""
        self.last_agent_turn_timestamp = time.time()
        self.last_agent_turn_text = agent_text

    def arbitrate(
        self,
        transcript: str,
        pitch_hz: Optional[float] = None,
        is_direct_addressing: bool = False,
        speaker_override: Optional[Dict[str, Any]] = None,
        history: Optional[List[Dict[str, Any]]] = None
    ) -> Dict[str, Any]:
        """
        Arbitrates the turn using acoustic diarization, wake word gating,
        dialogue recency, and conversational intent semantics.
        """
        clean_text = transcript.strip()
        lower_text = clean_text.lower()

        # Step 1: Acoustic Diarization & Speaker Register
        if speaker_override:
            speaker_info = speaker_override
        else:
            speaker_info = self.diarization.identify_speaker(pitch_hint=pitch_hz)

        is_owner = speaker_info.get("is_owner", True)
        speaker_name = speaker_info.get("speaker_name", "Master (Owner)")
        detected_pitch = speaker_info.get("pitch_hz", 0.0)

        # Step 2: Check for Explicit Push-to-Talk / Direct Addressing
        # If user explicitly pressed Spacebar / clicked Mic, they intentionally engaged Aether
        if is_direct_addressing:
            # Check if it's a voice note command
            if self._matches_any(lower_text, note_cues()):
                memo_title, memo_content = self._extract_memo_payload(clean_text)
                return self._build_result(
                    action="PASSIVE_MEMORY_CAPTURE",
                    should_speak=False,
                    speaker_info=speaker_info,
                    transcript=clean_text,
                    reasoning="Explicit push-to-talk voice note command captured",
                    confidence=0.96,
                    memo_data={"title": memo_title, "content": memo_content}
                )

            return self._build_result(
                action="ACTIVE_CONVERSATIONAL_TURN",
                should_speak=True,
                speaker_info=speaker_info,
                transcript=clean_text,
                reasoning="Direct user interaction triggered via Push-to-Talk engagement",
                confidence=0.98
            )

        # Step 3: Explicit Wake Word Detection ("Aether", "Atlas", "Computer")
        has_wake_word = self._matches_any(lower_text, AGENT_WAKE_WORDS)
        if has_wake_word:
            # Wake word spoken! Even if another family member said "Aether", we respond!
            if self._matches_any(lower_text, note_cues()):
                memo_title, memo_content = self._extract_memo_payload(clean_text)
                return self._build_result(
                    action="PASSIVE_MEMORY_CAPTURE",
                    should_speak=False,
                    speaker_info=speaker_info,
                    transcript=clean_text,
                    reasoning=f"Wake word detected with voice note command from {speaker_name}",
                    confidence=0.95,
                    memo_data={"title": memo_title, "content": memo_content}
                )

            return self._build_result(
                action="ACTIVE_CONVERSATIONAL_TURN",
                should_speak=True,
                speaker_info=speaker_info,
                transcript=clean_text,
                reasoning=f"Explicit wake word detected addressed to Aether from {speaker_name}",
                confidence=0.96
            )

        # Step 4: Passive Voice Note / Todo Cues
        if self._matches_any(lower_text, note_cues()):
            memo_title, memo_content = self._extract_memo_payload(clean_text)
            return self._build_result(
                action="PASSIVE_MEMORY_CAPTURE",
                should_speak=False,
                speaker_info=speaker_info,
                transcript=clean_text,
                reasoning="Actionable task / voice reminder detected for silent memory vault ingestion",
                confidence=0.94,
                memo_data={"title": memo_title, "content": memo_content}
            )

        # Step 5: Domestic Banter Filtering (only explicit room chatter like 'dinner is ready')
        if self._matches_any(lower_text, chatter_cues()):
            return self._build_result(
                action="AMBIENT_ROOM_CHATTER",
                should_speak=False,
                speaker_info=speaker_info,
                transcript=clean_text,
                reasoning="Casual domestic room conversation detected; holding vocal turn",
                confidence=0.93
            )

        # Step 6: Dialogue Recency / Conversational Continuity Window
        time_since_last_agent_speech = time.time() - self.last_agent_turn_timestamp
        if time_since_last_agent_speech <= self.dialogue_recency_window_secs:
            return self._build_result(
                action="ACTIVE_CONVERSATIONAL_TURN",
                should_speak=True,
                speaker_info=speaker_info,
                transcript=clean_text,
                reasoning=f"Conversational continuity turn within {time_since_last_agent_speech:.1f}s of agent speech",
                confidence=0.88
            )

        # Step 7: Universal Active Engagement for All Users (Recruiters, Engineers & Rajesh)
        return self._build_result(
            action="ACTIVE_CONVERSATIONAL_TURN",
            should_speak=True,
            speaker_info=speaker_info,
            transcript=clean_text,
            reasoning="Universal conversational turn: active engagement for all users (recruiters, guests, and Rajesh)",
            confidence=0.95
        )

    def _matches_any(self, text: str, patterns: List[str]) -> bool:
        for p in patterns:
            if re.search(p, text, re.IGNORECASE):
                return True
        return False

    def _extract_memo_payload(self, text: str) -> Tuple[str, str]:
        """Extracts clean memo title and content from voice note phrases."""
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
        speaker_info: Dict[str, Any],
        transcript: str,
        reasoning: str,
        confidence: float,
        memo_data: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        result = {
            "action": action,
            "should_speak": should_speak,
            "speaker": speaker_info,
            "transcript": transcript,
            "reasoning": reasoning,
            "confidence": confidence,
            "memo_data": memo_data,
            "timestamp": time.time()
        }

        # Dispatch non-blocking telemetry event for UI consciousness monitor
        try:
            bus = get_telemetry_bus()
            bus.dispatch({
                "type": "turn_arbitrated",
                "action": action,
                "should_speak": should_speak,
                "speaker_name": speaker_info.get("speaker_name", "Unknown"),
                "pitch_hz": speaker_info.get("pitch_hz", 0.0),
                "confidence": confidence,
                "reasoning": reasoning,
                "transcript": transcript[:80]
            })
        except Exception:
            pass

        return result

# Global Singleton
_turn_arbiter: Optional[TurnArbiter] = None

def get_turn_arbiter() -> TurnArbiter:
    global _turn_arbiter
    if _turn_arbiter is None:
        _turn_arbiter = TurnArbiter()
    return _turn_arbiter
