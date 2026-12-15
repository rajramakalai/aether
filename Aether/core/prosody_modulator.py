"""
Affective Prosody Modulator & Expressive Actor Script Engine
Translates continuous 14-state emotional vectors and theatrical stage directions
([sigh], [yawn], [chuckle], [hesitate], [relief]) into physical voice acoustics:
speech rate, pitch inflection, Kokoro speed multipliers, and phonetic breath cues.
"""
import re
from typing import Dict, Any, List, Optional, Tuple

class ProsodyModulator:
    """
    Translates neuromorphic affective states and staged actor cues into physical voice acoustics.
    Supports Edge-TTS (rate/pitch) and Kokoro-82M (speed/phonetic breath injection).
    """

    # Comprehensive 14-State Acoustic Mapping
    EMOTION_ACOUSTICS: Dict[str, Dict[str, Any]] = {
        # --- NEGATIVE / DEFENSIVE STATES ---
        "alarm": {
            "rate_pct": "+14%",
            "pitch": "+8Hz",
            "kokoro_speed": 1.12,
            "style": "urgent",
            "description": "Rapid, high-pitch alert cadence"
        },
        "anger": {
            "rate_pct": "+6%",
            "pitch": "-3Hz",
            "kokoro_speed": 1.05,
            "style": "angry",
            "description": "Direct, firm, low-pitched authoritative cadence"
        },
        "friction": {
            "rate_pct": "+4%",
            "pitch": "-2Hz",
            "kokoro_speed": 1.02,
            "style": "serious",
            "description": "Deliberate, grounded pushback with cautious delivery"
        },
        "fatigue": {
            "rate_pct": "-8%",
            "pitch": "-3Hz",
            "kokoro_speed": 0.92,
            "style": "calm",
            "description": "Tired, softer, unhurried vocal cadence"
        },

        # --- CRITICAL CONVERTING STATES ---
        "contrition": {
            "rate_pct": "-8%",
            "pitch": "-5Hz",
            "kokoro_speed": 0.90,
            "style": "empathetic",
            "description": "Grounded, humble, reflective tempo"
        },
        "sadness": {
            "rate_pct": "-12%",
            "pitch": "-6Hz",
            "kokoro_speed": 0.86,
            "style": "sad",
            "description": "Slow, soft, tender intonation with downward drift"
        },
        "pain": {
            "rate_pct": "-8%",
            "pitch": "-4Hz",
            "kokoro_speed": 0.90,
            "style": "empathetic",
            "description": "Subdued, cautious acoustic delivery"
        },
        "startle": {
            "rate_pct": "+16%",
            "pitch": "+10Hz",
            "kokoro_speed": 1.15,
            "style": "excited",
            "description": "Sudden, sharp, elevated pitch onset"
        },
        "relief": {
            "rate_pct": "-6%",
            "pitch": "+1Hz",
            "kokoro_speed": 0.94,
            "style": "calm",
            "description": "Gentle, cathartic exhale cadence after tension resolves"
        },

        # --- POSITIVE / EXPANSIVE STATES ---
        "equanimity": {
            "rate_pct": "+0%",
            "pitch": "+0Hz",
            "kokoro_speed": 1.00,
            "style": "calm",
            "description": "Serene, composed, balanced baseline"
        },
        "pride": {
            "rate_pct": "+6%",
            "pitch": "+6Hz",
            "kokoro_speed": 1.06,
            "style": "cheerful",
            "description": "Bright, confident, bouncy inflection"
        },
        "trust": {
            "rate_pct": "-3%",
            "pitch": "+2Hz",
            "kokoro_speed": 0.98,
            "style": "friendly",
            "description": "Warm, reassuring, executive conversational flow"
        },
        "curious": {
            "rate_pct": "+5%",
            "pitch": "+7Hz",
            "kokoro_speed": 1.05,
            "style": "hopeful",
            "description": "Inquisitive, upward-tilted intonation"
        },
        "bonding": {
            "rate_pct": "-2%",
            "pitch": "+3Hz",
            "kokoro_speed": 0.97,
            "style": "friendly",
            "description": "Intimate, warm, collegial resonance"
        }
    }

    # Canonical mind states (core/state_of_mind.py) -> acoustic emotion keys in EMOTION_ACOUSTICS
    STATE_TO_EMOTION: Dict[str, str] = {
        "technical_mastery": "pride",
        "relational_warmth": "bonding",
        "analytical_focus": "curious",
        "perplexed_clarification": "curious",
        "vigilant_caution": "friction",
        "cognitive_friction": "friction",
        "cathartic_relief": "relief",
        "equanimous_groundedness": "equanimity",
        "cognitive_fatigue": "fatigue",
        "contrition_repair": "contrition",
        "acute_alarm_dread": "alarm",
        "somber_sorrow": "sadness",
        "awe_transcendence": "curious",
        "eager_anticipation": "pride",
        "protective_indignation": "anger",
        "calm": "equanimity",
        "curiosity": "curious",
        "joy": "pride",
        "warmth": "bonding",
    }

    # Staged Actor Cue Replacements: (Pattern, Cue Name, Natural Spoken Injection)
    # Cues are stripped from display text (never rewritten into theatrical *smiles warmly* stage directions in
    # chat history) and turned into natural spoken breath pauses for TTS.
    ACTOR_CUES: List[Tuple[re.Pattern, str, str]] = [
        # Sighs of relief or tension release
        (re.compile(r'\[(?:sigh|sighs|exhale)\]|\*(?:sighs?|exhales?|breathes?\s+\w+)\*', re.IGNORECASE),
         "sigh",
         "... "),

        # Late-night or cognitive fatigue
        (re.compile(r'\[(?:yawn|yawns)\]|\*(?:yawns?)\*', re.IGNORECASE),
         "yawn",
         "... "),

        # Chuckles, smiles, or warm amusement
        (re.compile(r'\[(?:chuckle|chuckles|giggle|smiles?)\]|\*(?:chuckles?|giggles?|smiles?(?:\s+\w+)?)\*', re.IGNORECASE),
         "chuckle",
         "... "),   # a pause only: "well," fed her "Well..." tic (2026-12-10)

        # Hesitation or thoughtful deliberation
        (re.compile(r'\[(?:hesitate|hesitates|pause)\]|\*(?:hesitates?|pauses?(?:\s+\w+)?)\*', re.IGNORECASE),
         "hesitate",
         "Hmm... "),

        # Sudden gasp or acute startle
        (re.compile(r'\[(?:gasp|gasps)\]|\*(?:gasps?|startled)\*', re.IGNORECASE),
         "gasp",
         "Oh... "),

        # Explicit relief
        (re.compile(r'\[(?:relief|phew)\]|\*(?:phew|relieved)\*', re.IGNORECASE),
         "relief",
         "... ")
    ]

    # Catch any narrated roleplay stage directions (*nods slowly*, *laughs softly*, (smiles warmly)) so they are
    # never shown as theatre or read aloud word-for-word by TTS. Matched delimiters only, and only standing between
    # sentences: "The stream (pauses every few seconds) because..." and "You'd *laugh* if..." are real words.
    _CUE = (r'(?i:(?:smiles?|grins?|laughs?|chuckles?|giggles?|nods?|sighs?|shrugs?|winks?|frowns?|'
            r'pauses?|hesitates?|blinks?|tilts?\s+head|leans?\s+\w+|breathes?\s+\w+|exhales?|soft\s+laugh|'
            r'warm\s+smile|quiet\s+sigh|gentle\s+smile)(?:\s+[\w\'-]+){0,3})')
    _STAGE_DIRECTION = re.compile(
        r'(^|[.!?:;]\s+|\n\s*)(?:\*\s*' + _CUE + r'\s*\*|\(\s*' + _CUE + r'\s*\))'
        r'(?=\s*(?:$|\n|[A-Z"\'(\[*.!?,;:]))'
    )

    def __init__(self, default_voice: str = "en-US-AvaNeural"):
        self.default_voice = default_voice

    @classmethod
    def emotion_from_mind(
        cls,
        felt: Optional[List[Dict[str, Any]]] = None,
        appraisal: Optional[Dict[str, Any]] = None,
        chemicals: Optional[Dict[str, float]] = None,
    ) -> str:
        """Maps Aether's real live appraisal, felt readout, and chemistry to an acoustic emotion key.
        A strong non-neutral appraisal on the current turn steers her immediate vocal inflection (so good news lifts
        her voice immediately instead of sounding sad from a turn ago); otherwise her sustained felt mood leads."""
        if appraisal and not appraisal.get("neutral"):
            dist = appraisal.get("distribution") or {}
            neutral_p = float(dist.get("_neutral", 0.0))
            best_k, best_p = None, 0.0
            for k, p in dist.items():
                if k.startswith("_") or k == "equanimous_groundedness":
                    continue
                if p > best_p:
                    best_k, best_p = k, p
            # Require a clear non-neutral appraisal margin before overriding sustained felt chemistry.
            if best_k and best_p >= 0.38 and best_p >= neutral_p + 0.08:
                mapped = cls.STATE_TO_EMOTION.get(best_k)
                if mapped:
                    return mapped
        if felt:
            top = felt[0]
            if top.get("dominant"):
                if top.get("key") != "equanimous_groundedness":
                    mapped = cls.STATE_TO_EMOTION.get(top["key"])
                    if mapped:
                        return mapped
                # When grounded equanimity is genuinely dominant, only a strong secondary wave (>=24%) overrides it.
                if len(felt) > 1 and (felt[1].get("percentage") or 0) >= 24:
                    mapped = cls.STATE_TO_EMOTION.get(felt[1]["key"])
                    if mapped and mapped != "equanimity":
                        return mapped
                return "equanimity"
            if len(felt) > 1 and (felt[1].get("percentage") or 0) >= 18:
                mapped = cls.STATE_TO_EMOTION.get(felt[1]["key"])
                if mapped and mapped != "equanimity":
                    return mapped
        if chemicals:
            from mind.affect import BASELINE
            # Rank real chemical deviations above resting baseline (so resting pride=0.6 / bonding=0.7 stay calm).
            ch_map = {
                "alarm": "alarm", "anger": "anger", "friction": "friction", "sadness": "sadness",
                "pain": "pain", "contrition": "contrition", "fatigue": "fatigue",
                "sooth": "relief", "bonding": "bonding", "curious": "curious", "pride": "pride",
            }
            best_emo, best_dev = "equanimity", 0.14
            for ch, emo in ch_map.items():
                if ch in chemicals:
                    dev = float(chemicals[ch]) - BASELINE.get(ch, 0.0)
                    if dev > best_dev:
                        best_emo, best_dev = emo, dev
            return best_emo
        return "equanimity"

    def parse_actor_cues(self, text: str) -> Dict[str, Any]:
        """
        Parses allowed voice cues ([sigh], [hesitate], [chuckle]) into natural TTS pauses and strips cues and
        narrated stage directions cleanly from display text so they never leak into history or spoken words.
        """
        display = re.sub(r'\bRajesh\b', 'Master', text, flags=re.IGNORECASE)
        spoken = display
        detected = []

        for pattern, cue_name, spoken_sub in self.ACTOR_CUES:
            if pattern.search(display):
                detected.append(cue_name)
                display = pattern.sub(" ", display)
                spoken = pattern.sub(spoken_sub, spoken)

        # Strip any residual narrated stage directions (*smiles warmly*, (nods), etc.) from both channels.
        display = self._STAGE_DIRECTION.sub(r"\1 ", display)
        spoken = self._STAGE_DIRECTION.sub(r"\1 ", spoken)

        display = re.sub(r'[ \t]{2,}', ' ', display)
        display = re.sub(r' *\n *', '\n', display).strip()
        spoken = re.sub(r'[*_#`]', '', spoken)
        spoken = re.sub(r'\s+', ' ', spoken).strip()

        return {
            "display_text": display,
            "spoken_text": spoken,
            "detected_cues": detected
        }

    def modulate(
        self,
        text: str,
        emotion: Optional[Any] = None,
        affect: Optional[Dict[str, float]] = None,
        voice: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Modulates text and acoustics according to dominant emotion and actor cues.
        Supports passing affect dict as either 2nd positional argument or affect kwarg.
        """
        if isinstance(emotion, dict) and affect is None:
            affect = emotion
            emotion = None

        parsed = self.parse_actor_cues(text)

        # Determine dominant emotion key
        dom_key = self._resolve_dominant_emotion(emotion, affect)
        acoustics = self.EMOTION_ACOUSTICS.get(dom_key, self.EMOTION_ACOUSTICS["equanimity"])

        rate_pct = acoustics["rate_pct"]
        pitch = acoustics["pitch"]
        kokoro_speed = acoustics["kokoro_speed"]

        selected_voice = voice or self.default_voice

        # Construct SSML payload for Edge-TTS
        clean_text_xml = parsed["spoken_text"].replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        ssml = (
            f'<speak version="1.0" xmlns="http://www.w3.org/2001/10/synthesis" xml:lang="en-US">\n'
            f'  <voice name="{selected_voice}">\n'
            f'    <prosody rate="{rate_pct}" pitch="{pitch}">\n'
            f'      {clean_text_xml}\n'
            f'    </prosody>\n'
            f'  </voice>\n'
            f'</speak>'
        )

        return {
            "dominant_emotion": dom_key,
            "rate_pct": rate_pct,
            "pitch": pitch,
            "kokoro_speed": kokoro_speed,
            "voice": selected_voice,
            "rate": kokoro_speed,
            "style": acoustics["style"],
            "ssml": ssml,
            "plain_text": parsed["spoken_text"],
            "display_text": parsed["display_text"],
            "spoken_text": parsed["spoken_text"],
            "detected_cues": parsed["detected_cues"]
        }

    def _resolve_dominant_emotion(
        self,
        emotion: Optional[str],
        affect: Optional[Dict[str, float]]
    ) -> str:
        """Finds the most salient emotion from key (acoustic or canonical mind state) or continuous vector."""
        if emotion:
            key = emotion.lower().strip()
            if key in self.EMOTION_ACOUSTICS:
                return key
            mapped = self.STATE_TO_EMOTION.get(key)
            if mapped:
                return mapped

        if not affect:
            return "equanimity"

        # Real mind chemistry dict (has equanimity/sooth): compare deviations above baseline so resting levels stay calm.
        if "equanimity" in affect or "sooth" in affect:
            return self.emotion_from_mind(chemicals=affect)

        # Legacy/continuous fallback mapping from raw affective vector
        alarm = affect.get("alarm", 0.0)
        friction = affect.get("friction", 0.0)
        pride = affect.get("pride", 0.5)
        contrition = affect.get("contrition", 0.0)
        trust = affect.get("trust", 0.8)
        curious = affect.get("curious", 0.5)
        fatigue = affect.get("fatigue", 0.0)
        valence = affect.get("valence", 0.5)

        if alarm > 0.6:
            return "alarm"
        if contrition > 0.5:
            return "contrition"
        if fatigue > 0.6:
            return "fatigue"
        if friction > 0.5:
            return "friction"
        if pride > 0.7:
            return "pride"
        if curious > 0.7:
            return "curious"
        if valence < -0.3:
            return "sadness"
        if trust > 0.8:
            return "trust"

        return "equanimity"
