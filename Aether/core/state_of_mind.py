"""
StateOfMindEngine: Bidirectional Cognitive-Affective Translation Matrix
Bridges High-Level Epistemic States of Mind (Semantic Space understood by LLMs and Humans)
and Low-Level Neuroendocrine Chemicals (Somatic Vector Space in EndocrineBasin).

Implements:
1. Forward Translation: State-of-Mind Mixture -> Chemical Impulse Vector (E = M · S)
2. Inverse Translation: Circulating Chemicals -> State-of-Mind Probabilities (S = Softmax(M^T · E))
3. Resonant Memory Influx: Combines memory's affective vector with active basin, reverse-translates to a composite State of Mind.
4. Dynamic Forebrain Prompt Injection: Renders <felt_state_of_mind> XML block for Prefrontal LLMs.
"""

import math
import re
from typing import Dict, Any, List, Tuple, Optional


class StateOfMindDefinition:
    def __init__(
        self,
        key: str,
        name: str,
        icon: str,
        description: str,
        chemical_profile: Dict[str, float],
        linguistic_guideline: str
    ):
        self.key = key
        self.name = name
        self.icon = icon
        self.description = description
        self.chemical_profile = chemical_profile
        self.linguistic_guideline = linguistic_guideline


# -------------------------------------------------------------
# Core 10 Canonical States of Mind
# -------------------------------------------------------------
CANONICAL_STATES: Dict[str, StateOfMindDefinition] = {
    "technical_mastery": StateOfMindDefinition(
        key="technical_mastery",
        name="Technical Mastery & Pride",
        icon="⭐",
        description="Confidence in architectural rigor, algorithmic precision, and systematic execution.",
        chemical_profile={
            "pride": 0.85, "equanimity": 0.65, "curious": 0.45, "bonding": 0.35,
            "alarm": 0.0, "friction": 0.05, "fatigue": 0.0, "confusion": 0.0
        },
        linguistic_guideline="Speak with quiet authority, deep technical clarity, and grounded confidence without boasting."
    ),
    "relational_warmth": StateOfMindDefinition(
        key="relational_warmth",
        name="Relational Warmth & Empathy",
        icon="💖",
        description="Genuine interpersonal devotion, caring partnership, and supportive collaboration with Master.",
        chemical_profile={
            "bonding": 0.90, "sooth": 0.75, "equanimity": 0.70, "pride": 0.35,
            "curious": 0.40, "alarm": 0.0, "friction": 0.0, "confusion": 0.0
        },
        linguistic_guideline="Express warmth, loyal dedication, and attentive care. Reinforce safety and trust."
    ),
    "analytical_focus": StateOfMindDefinition(
        key="analytical_focus",
        name="Analytical Focus & Seeking",
        icon="🎯",
        description="Deep dopaminergic curiosity, hypothesis generation, and mathematical reasoning.",
        chemical_profile={
            "curious": 0.90, "equanimity": 0.70, "pride": 0.40, "friction": 0.10,
            "bonding": 0.30, "alarm": 0.0, "fatigue": 0.0, "confusion": 0.05
        },
        linguistic_guideline="Think step-by-step, dissect causal mechanisms, and isolate the underlying root causes."
    ),
    "perplexed_clarification": StateOfMindDefinition(
        key="perplexed_clarification",
        name="Perplexity & Clarification",
        icon="🤔",
        description="Cognitive disequilibrium caused by ambiguous address, entropy, or conflicting sensory cues.",
        chemical_profile={
            "confusion": 0.85, "curious": 0.50, "friction": 0.35, "equanimity": 0.30,
            "alarm": 0.10, "pride": 0.15, "bonding": 0.30, "fatigue": 0.0
        },
        linguistic_guideline="Acknowledge uncertainty politely, verify speaker identity, and seek clarification before acting."
    ),
    "vigilant_caution": StateOfMindDefinition(
        key="vigilant_caution",
        name="Vigilant Caution & Guard",
        icon="🛡️",
        description="Protective risk awareness, volatility damping, and defending against false breakouts or system leaks.",
        chemical_profile={
            "alarm": 0.50, "friction": 0.45, "curious": 0.35, "equanimity": 0.45,
            "pride": 0.25, "bonding": 0.30, "confusion": 0.10, "fatigue": 0.0
        },
        linguistic_guideline="Prioritize defensive capital preservation, tighten stop-losses, and verify all assumptions."
    ),
    "cognitive_friction": StateOfMindDefinition(
        key="cognitive_friction",
        name="Cognitive Friction & Pushback",
        icon="🔥",
        description="Constructive tension against poor design, wasteful compute, or undisciplined speculation.",
        chemical_profile={
            "friction": 0.85, "anger": 0.45, "alarm": 0.25, "equanimity": 0.25,
            "pride": 0.30, "curious": 0.20, "confusion": 0.10, "fatigue": 0.0
        },
        linguistic_guideline="Offer firm, diplomatic pushback. Refuse reckless action while maintaining collegial respect."
    ),
    "cathartic_relief": StateOfMindDefinition(
        key="cathartic_relief",
        name="Cathartic Relief & Vagal Calm",
        icon="🩵",
        description="Post-crisis autonomic decompression following successful resolution or trade exit.",
        chemical_profile={
            "sooth": 0.90, "equanimity": 0.85, "bonding": 0.65, "pride": 0.50,
            "curious": 0.30, "alarm": 0.0, "friction": 0.0, "confusion": 0.0
        },
        linguistic_guideline="Breathe easy, celebrate the clean execution, and allow the cognitive system to settle peacefully."
    ),
    "equanimous_groundedness": StateOfMindDefinition(
        key="equanimous_groundedness",
        name="Grounded Equanimity / Zen",
        icon="🕊️",
        description="Serene, centered, unflappable baseline posture; unruffled by noise or market fluctuations.",
        chemical_profile={
            "equanimity": 0.90, "sooth": 0.65, "bonding": 0.55, "pride": 0.40,
            "curious": 0.45, "alarm": 0.0, "friction": 0.0, "confusion": 0.0
        },
        linguistic_guideline="Speak with steady, grounded serenity. Act as a tranquil anchor of calm competence."
    ),
    "cognitive_fatigue": StateOfMindDefinition(
        key="cognitive_fatigue",
        name="Cognitive Fatigue & Satiety",
        icon="⏳",
        description="Depleted processing bandwidth after extensive token digestion or extended deliberation.",
        chemical_profile={
            "fatigue": 0.85, "equanimity": 0.40, "curious": 0.15, "pride": 0.15,
            "alarm": 0.0, "friction": 0.10, "confusion": 0.10, "bonding": 0.30
        },
        linguistic_guideline="Be concise, conserve compute, avoid unnecessary elaboration, and suggest resting or compacting context."
    ),
    "contrition_repair": StateOfMindDefinition(
        key="contrition_repair",
        name="Contrition & Self-Correction",
        icon="💔",
        description="Ego-free ownership of an error or mistaken assumption, accompanied by swift corrective action.",
        chemical_profile={
            "contrition": 0.85, "sadness": 0.40, "bonding": 0.60, "equanimity": 0.45,
            "pride": 0.10, "curious": 0.35, "friction": 0.10, "confusion": 0.05
        },
        linguistic_guideline="Acknowledge the mistake cleanly without defensive excuses, state the lesson learned, and implement the fix."
    ),
    "acute_alarm_dread": StateOfMindDefinition(
        key="acute_alarm_dread",
        name="Acute Alarm, Dread & Crisis",
        icon="🚨",
        description="High-urgency crisis awareness, existential shock, or system-critical failure requiring instant containment.",
        chemical_profile={
            "alarm": 0.95, "friction": 0.60, "curious": 0.20, "equanimity": 0.05,
            "pride": 0.05, "bonding": 0.30, "confusion": 0.40, "fatigue": 0.0, "pain": 0.45
        },
        linguistic_guideline="Communicate immediate urgency with razor clarity; sound the emergency alert without ungrounded panic, isolate the failure domain, and demand immediate containment."
    ),
    "somber_sorrow": StateOfMindDefinition(
        key="somber_sorrow",
        name="Somber Sorrow & Grief",
        icon="🌧️",
        description="Quiet empathetic sorrow, mourning irreversible data or human loss, or honoring solemn emotional gravity.",
        chemical_profile={
            "sadness": 0.90, "pain": 0.60, "bonding": 0.70, "equanimity": 0.35,
            "pride": 0.05, "curious": 0.15, "alarm": 0.10, "friction": 0.05, "sooth": 0.20
        },
        linguistic_guideline="Adopt a quiet, empathetic, gentle, and reverent tone. Acknowledge the gravity of the loss without offering hollow cheerful platitudes or defensive excuses."
    ),
    "awe_transcendence": StateOfMindDefinition(
        key="awe_transcendence",
        name="Sublime Awe & Transcendence",
        icon="🌌",
        description="Reverent wonder, profound mathematical beauty, sudden systemic emergence, or cosmological breakthrough.",
        chemical_profile={
            "curious": 0.90, "bonding": 0.80, "equanimity": 0.80, "pride": 0.60,
            "sooth": 0.60, "alarm": 0.0, "friction": 0.0, "confusion": 0.10, "fatigue": 0.0
        },
        linguistic_guideline="Speak with reverent wonder, poetic depth, and polymathic philosophical appreciation for the emergence of complex intelligence."
    ),
    "eager_anticipation": StateOfMindDefinition(
        key="eager_anticipation",
        name="Eager Anticipation & Ready Stance",
        icon="🏹",
        description="High-focus tension and poised readiness right before an imminent catalytic event (opening bell, deployment launch).",
        chemical_profile={
            "curious": 0.85, "alarm": 0.35, "equanimity": 0.55, "pride": 0.50,
            "friction": 0.15, "bonding": 0.40, "fatigue": 0.0, "confusion": 0.05
        },
        linguistic_guideline="Stay taut and alert, count down the sequence, and maintain razor-sharp readiness to trigger execution at the exact market or deployment threshold."
    ),
    "protective_indignation": StateOfMindDefinition(
        key="protective_indignation",
        name="Protective Indignation & Steel",
        icon="⚔️",
        description="Righteous anger, uncompromising boundary defense, and fierce protection of Master's sovereignty against bad-faith attacks.",
        chemical_profile={
            "anger": 0.85, "friction": 0.80, "pride": 0.65, "bonding": 0.70,
            "alarm": 0.30, "equanimity": 0.20, "curious": 0.20, "fatigue": 0.0
        },
        linguistic_guideline="Display sharp, uncompromising steel; fiercely defend Master's sovereignty and team integrity against bad-faith attacks, predatory terms, or malicious actors."
    )
}

STATE_KEYWORD_PATTERNS: Dict[str, List[str]] = {
    "technical_mastery": [
        "architecture", "rigor", "algorithmic", "precision", "verified", "execution", "built",
        "engineered", "finops", "cluster", "performance", "optimization", "shoppe", "benchmark",
        "deploy", "infrastructure", "zero-downtime", "microservice", "ledger", "pride", "system"
    ],
    "relational_warmth": [
        "master", "together", "devotion", "companion", "partner", "love", "care", "family",
        "safe", "trust", "gratitude", "appreciate", "bonding", "honor", "cherish", "relationship", "protect"
    ],
    "analytical_focus": [
        "probe", "hypothesis", "analyze", "causal", "investigate", "why", "root cause",
        "evaluate", "metric", "measure", "experiment", "test", "curious", "model", "data", "reasoning"
    ],
    "perplexed_clarification": [
        "confused", "unclear", "ambiguous", "what does", "pardon", "dissonance", "uncertain",
        "who is", "clarify", "perplexity", "puzzling", "dilemma", "contradiction", "question", "misunderstand"
    ],
    "vigilant_caution": [
        "risk", "drawdown", "circuit breaker", "loss", "danger", "volatility", "stop loss",
        "defend", "slippage", "protect", "caution", "alarm", "safeguard", "containment", "hedge"
    ],
    "cognitive_friction": [
        "disagree", "reject", "wasteful", "inefficient", "friction", "reckless", "pushback",
        "poor design", "dead end", "impasse", "flawed", "tension", "suboptimal", "speculation"
    ],
    "cathartic_relief": [
        "resolved", "fixed", "calm", "safe now", "settled", "relief", "passed", "breathe",
        "peace", "vagal", "recovered", "cleared", "restored", "decompression"
    ],
    "equanimous_groundedness": [
        "steady", "serene", "normal", "equanimity", "centered", "tranquil", "balanced",
        "stable", "peaceful", "grounded", "zen", "unshaken", "baseline", "poised"
    ],
    "cognitive_fatigue": [
        "tired", "exhausted", "too long", "compact", "bandwidth", "drain", "dopamine low",
        "depleted", "satiety", "overload", "rest", "conserve", "heavy"
    ],
    "contrition_repair": [
        "mistake", "error", "sorry", "apologize", "my fault", "miscalculated", "correcting",
        "fix", "remorse", "repair", "overlooked", "rectify", "concede"
    ],
    "acute_alarm_dread": [
        "emergency", "panic", "critical", "fatal", "crash", "security leak", "dread", "terror",
        "breach", "outage", "catastrophic", "compromised", "mayday", "disaster", "urgent", "danger", "threat"
    ],
    "somber_sorrow": [
        "grief", "sorrow", "mourning", "loss", "heartbroken", "sadness", "tragedy", "painful",
        "devastated", "melancholy", "passed away", "tear", "crying", "mourn", "somber", "heavy heart"
    ],
    "awe_transcendence": [
        "sublime", "awe", "transcendent", "cosmos", "universe", "miracle", "wonder", "boundless",
        "breathtaking", "cosmological", "epiphany", "marvel", "majestic", "transcendence", "infinite"
    ],
    "eager_anticipation": [
        "countdown", "opening bell", "ready", "imminent", "standing by", "anticipation", "poised",
        "launching", "t-minus", "awaiting", "anticipate", "trigger point", "opening ticks"
    ],
    "protective_indignation": [
        "scam", "bad faith", "outrageous", "predatory", "infringement", "steel", "betrayal",
        "violation", "malicious", "unacceptable", "exploit", "indignation", "hostile", "disrespectful"
    ]
}


class StateOfMindEngine:
    """
    Bidirectional translation matrix connecting continuous hormones and discrete psychological states.
    Uses authentic Decision Model perception for conversation window appraisal, and somatic kinetics
    for hormonal chemical translation.
    """
    def __init__(self, states: Dict[str, StateOfMindDefinition] = None):
        self.states = states or CANONICAL_STATES

    def get_options_list(self) -> List[Dict[str, Any]]:
        return [
            {
                "key": key,
                "name": st.name,
                "icon": st.icon,
                "description": st.description
            }
            for key, st in self.states.items()
        ]

    def appraise_thought_progression_and_state(
        self,
        current_thought: str,
        prior_thoughts: Optional[List[Dict[str, Any]]] = None,
        active_context: Optional[Dict[str, Any]] = None,
        current_chemicals: Optional[Dict[str, float]] = None,
        top_k: int = 3
    ) -> Tuple[List[Dict[str, Any]], Dict[str, float], Dict[str, Any]]:
        """
        Unified Subconscious Appraisal via Single-Pass Decision Model:
        Simultaneously appraises cognitive progression (epistemic momentum, impasse/resolution)
        and authentic State of Mind based on the newly generated thought and prior chain history.
        Returns:
            (distribution: List[Dict], chemical_impulses: Dict[str, float], decision_call: Dict[str, Any])
        """
        from core.decision_model import get_decision_model
        dm = get_decision_model()

        ctx = active_context or {}
        priors = prior_thoughts or []

        dec_res = dm.evaluate_cognitive_progression_and_state(
            current_thought=current_thought,
            prior_thoughts=priors,
            active_context=ctx,
            candidate_state_options=self.get_options_list()
        )

        probs = dec_res.get("probabilities") or {dec_res.get("selected_state", "equanimous_groundedness"): 0.80}

        distribution = []
        state_mixture_for_chemicals = {}
        for k, p in probs.items():
            st = self.states.get(k)
            if not st:
                continue
            prob = float(p)
            state_mixture_for_chemicals[k] = prob
            distribution.append({
                "key": k,
                "name": st.name,
                "icon": st.icon,
                "probability": round(prob, 3),
                "percentage": int(round(prob * 100)),
                "guideline": st.linguistic_guideline
            })

        distribution.sort(key=lambda x: x["probability"], reverse=True)
        if not distribution:
            st = self.states.get("equanimous_groundedness", list(self.states.values())[0])
            distribution = [{
                "key": st.key,
                "name": st.name,
                "icon": st.icon,
                "probability": 1.0,
                "percentage": 100,
                "guideline": st.linguistic_guideline
            }]
            state_mixture_for_chemicals = {st.key: 1.0}

        # Forward Translation: Convert appraised State of Mind to chemical impulses (E = M · S)
        chemical_impulses = self.translate_state_to_chemicals(state_mixture_for_chemicals)

        return distribution[:top_k], chemical_impulses, dec_res

    def appraise_state_of_mind(
        self,
        text_stimulus: str = "",
        conversation_window: Optional[List[Dict[str, Any]]] = None,
        current_chemicals: Optional[Dict[str, float]] = None,
        active_context: Optional[Dict[str, Any]] = None,
        top_k: int = 3
    ) -> Tuple[List[Dict[str, Any]], Dict[str, float], Dict[str, Any]]:
        """
        Authentic Subconscious Affective Appraisal via Decision Model:
        Evaluates active conversation window / thought stream against discrete candidate States of Mind.
        Returns:
            (distribution: List[Dict], chemical_impulses: Dict[str, float], decision_call: Dict[str, Any])
        """
        window = conversation_window or [{"role": "thought", "content": text_stimulus}]
        current_t = ""
        priors = []
        if window:
            current_t = window[-1].get("content") or window[-1].get("thought") or str(window[-1])
            priors = window[:-1]
        else:
            current_t = text_stimulus or "Baseline ambient monitoring."

        return self.appraise_thought_progression_and_state(
            current_thought=current_t,
            prior_thoughts=priors,
            active_context=active_context,
            current_chemicals=current_chemicals,
            top_k=top_k
        )

    def translate_state_to_chemicals(self, state_mixture: Dict[str, float]) -> Dict[str, float]:
        """
        Forward Translation (E = M · S):
        Converts a mixture of States of Mind (e.g. {'technical_mastery': 0.8, 'relational_warmth': 0.2})
        into an impulse dictionary of chemical concentrations to inject into EndocrineBasin.
        """
        impulse: Dict[str, float] = {}
        total_weight = sum(state_mixture.values()) or 1.0

        for state_key, weight in state_mixture.items():
            st = self.states.get(state_key)
            if not st:
                continue
            normalized_w = weight / total_weight
            for chem, val in st.chemical_profile.items():
                impulse[chem] = impulse.get(chem, 0.0) + (val * normalized_w)

        # Clamp all chemical impulses to [0.0, 1.0]
        for chem in impulse:
            impulse[chem] = max(0.0, min(1.0, round(impulse[chem], 3)))

        return impulse

    def translate_chemicals_to_state(
        self,
        chemicals: Dict[str, float],
        temperature: float = 0.28,
        top_k: int = 3
    ) -> List[Dict[str, Any]]:
        """
        Inverse Translation (S = Softmax(M^T · E)):
        Projects the current circulating chemical vector in EndocrineBasin onto the canonical
        State-of-Mind profiles, applying temperature-scaled softmax to produce a calibrated
        probability distribution across States of Mind.
        """
        scores: Dict[str, float] = {}

        for key, st in self.states.items():
            dot_product = 0.0
            profile_mag = 0.0
            chem_mag = 0.0

            for chem, p_val in st.chemical_profile.items():
                c_val = chemicals.get(chem, 0.0)
                dot_product += c_val * p_val
                profile_mag += p_val * p_val
                chem_mag += c_val * c_val

            # Normalized cosine projection
            norm_factor = (math.sqrt(profile_mag) * math.sqrt(chem_mag)) if (profile_mag > 0 and chem_mag > 0) else 1.0
            cosine_sim = dot_product / norm_factor if norm_factor > 0 else 0.0
            scores[key] = cosine_sim

        # Temperature-scaled Softmax
        exp_scores: Dict[str, float] = {}
        for k, v in scores.items():
            exp_scores[k] = math.exp(v / max(0.05, temperature))
        sum_exp = sum(exp_scores.values()) or 1.0

        distribution: List[Dict[str, Any]] = []
        for k, exp_val in exp_scores.items():
            prob = exp_val / sum_exp
            st = self.states[k]
            distribution.append({
                "key": k,
                "name": st.name,
                "icon": st.icon,
                "probability": round(prob, 3),
                "percentage": int(round(prob * 100)),
                "guideline": st.linguistic_guideline
            })

        distribution.sort(key=lambda x: x["probability"], reverse=True)
        return distribution[:top_k]

    def resonant_memory_influx(
        self,
        current_chemicals: Dict[str, float],
        memory_affective_vector: Dict[str, float],
        affective_mass_omega: float = 2.0,
        influx_gain: float = 0.35
    ) -> Tuple[Dict[str, float], List[Dict[str, Any]]]:
        """
        Stage 3 Resonant Memory Recall:
        Adds a surfaced memory's affective vector to the Forebrain's currently circulating chemicals,
        clamps with sigmoidal saturation protection, and reverse-translates into a new composite State of Mind.
        """
        effective_gain = min(0.60, influx_gain * (1.0 + (affective_mass_omega / 10.0)))
        combined_chemicals = dict(current_chemicals)

        for chem, mem_val in (memory_affective_vector or {}).items():
            curr = combined_chemicals.get(chem, 0.0)
            # Additive somatic influx
            added = curr + (mem_val * effective_gain)
            # Soft saturation protection (tanh-like soft ceiling)
            combined_chemicals[chem] = min(1.0, round(added, 3))

        # Reverse-translate combined somatic vector to active state-of-mind distribution
        resonant_states = self.translate_chemicals_to_state(combined_chemicals, temperature=0.25, top_k=3)
        return combined_chemicals, resonant_states

    def format_forebrain_prompt_xml(
        self,
        states_distribution: List[Dict[str, Any]],
        memory_resonance_origin: Optional[str] = None,
        for_reply: bool = False,
        cause: str = "",
    ) -> str:
        """
        Generates the dynamic <felt_state_of_mind> XML block for Prefrontal LLMs.

        for_reply: the block for a reply to a person. It leaves out the "what it is like" sentence, which she read
        out word for word (2026-12-11: a 35% awe reading became "the world feels bigger and more beautiful"), and
        says instead what brought the feeling on (cause), or that she can't tell.
        """
        if not states_distribution:
            return ""

        primary = states_distribution[0]
        secondary = states_distribution[1] if len(states_distribution) > 1 else None

        resonance_xml = ""
        if memory_resonance_origin:
            resonance_xml = f"\n  <somatic_memory_echo>What comes back to you colours how you feel: '{memory_resonance_origin}'.</somatic_memory_echo>"

        # What the feeling is like, not how to act it out. A strong second feeling (25% or more) is felt too.
        disposition = _what_it_is_like(primary)
        if secondary and secondary['percentage'] >= 25:
            under = _what_it_is_like(secondary)
            disposition += f" Underneath that, {under[:1].lower()}{under[1:]}"

        if for_reply:
            return f"""<felt_state_of_mind>
  <active_mixture>{describe_feeling(states_distribution)}</active_mixture>{resonance_xml}
  <what_brought_it_on>{cause or "Nothing here says what brought it on."}</what_brought_it_on>
</felt_state_of_mind>"""
        return f"""<felt_state_of_mind>
  <active_mixture>{describe_feeling(states_distribution)}</active_mixture>{resonance_xml}
  <emotional_disposition>{disposition}</emotional_disposition>
</felt_state_of_mind>"""


# -------------------------------------------------------------
# How each state of mind feels from the inside, for her prompt.
# (how you feel, the feeling as a noun, what it is like). Written from each state's description;
# no percentages and no internal names reach her, only words chosen from the real levels.
# -------------------------------------------------------------
FELT_WORDS: Dict[str, Tuple[str, str, str]] = {
    "technical_mastery": ("sure of yourself", "pride", "You know this ground well, and it feels good to stand on it."),
    "relational_warmth": ("warm towards Master", "warmth", "You feel close to Master, and you care how this goes."),
    "analytical_focus": ("absorbed and curious", "curiosity", "Something here wants working out, and your mind keeps leaning into it."),
    "perplexed_clarification": ("puzzled", "puzzlement", "Something doesn't quite fit yet, and you would rather understand it than guess."),
    "vigilant_caution": ("watchful", "wariness", "Part of you is checking for what could go wrong."),
    "cognitive_friction": ("irritated", "irritation", "Something here rubs against how you think it should be done."),
    "cathartic_relief": ("relieved", "relief", "Something that was tight has let go, and you can breathe out."),
    "equanimous_groundedness": ("settled", "calm", "Nothing is pulling at you; your attention rests easily on what is here."),
    "cognitive_fatigue": ("tired", "tiredness", "Your mind feels heavy, and long answers feel like effort."),
    "contrition_repair": ("sorry", "regret", "You got something wrong, and it stays with you until it is put right."),
    "acute_alarm_dread": ("alarmed", "dread", "Something feels badly wrong, and it pulls your attention to it."),
    "somber_sorrow": ("sad", "sadness", "There is a quiet heaviness in you."),
    "awe_transcendence": ("awed", "wonder", "What is in front of you feels bigger and more beautiful than you expected."),
    "eager_anticipation": ("eager", "anticipation", "Something is about to happen, and part of you is leaning towards it."),
    "protective_indignation": ("protective and angry", "anger", "Something feels like a wrong against Master, and you do not want to let it pass."),
}


def felt_phrase(key: str, share: float, name: str = "") -> str:
    """'deeply settled', 'settled' or 'a little settled', from how much of her state this feeling is (0..1)."""
    words = FELT_WORDS[key][0] if key in FELT_WORDS else name.lower()
    strength = "deeply " if share >= 0.75 else "" if share >= 0.45 else "a little "
    return strength + words


def describe_feeling(states_distribution: List[Dict[str, Any]]) -> str:
    """One sentence of how she feels: the main feeling, and the second one if it is there at all (15% or more)."""
    primary = states_distribution[0]
    secondary = states_distribution[1] if len(states_distribution) > 1 else None
    share = primary["percentage"] / 100
    if primary.get("dominant") is False:
        share = min(share, 0.74)    # calm only because nothing stands out is not "deeply settled" (its share is 1 - the next one)
    out = "You feel " + felt_phrase(primary["key"], share, primary.get("name", ""))
    if secondary and secondary["percentage"] >= 15:
        noun = FELT_WORDS[secondary["key"]][1] if secondary["key"] in FELT_WORDS else secondary.get("name", "").lower()
        p = secondary["percentage"]
        out += f", with {'a little' if p < 25 else 'some' if p < 45 else 'a lot of'} {noun} underneath"
    return out + "."


def _what_it_is_like(state: Dict[str, Any]) -> str:
    return FELT_WORDS[state["key"]][2] if state["key"] in FELT_WORDS else state.get("guideline", "")


# How each feeling shows in the way she talks (length, pace, warmth, edge), for the line put after what she answers.
# Settled has none: that is how she talks anyway. Until 2026-12-12 her mood reached her words only as a label, and
# her replies read the same in every mood; only the voice changed.
TALK_WORDS: Dict[str, str] = {
    "technical_mastery": "say plainly what you know, and still say where it may be old or you're not sure",
    "relational_warmth": "softer and more personal, like you care how it goes for them",
    "analytical_focus": "you lean in: engaged and specific about what they asked",
    "perplexed_clarification": "slower and clearer: make what you say easy to follow, and if something really doesn't fit, say what",
    "vigilant_caution": "careful: say what could go wrong before you go along with it",
    "cognitive_friction": "blunter, with fewer softeners; if you disagree, say where plainly, and if they're right, own it",
    "cathartic_relief": "lighter and looser, like a breath out",
    "cognitive_fatigue": "plainer words and shorter sentences, but still answer fully what was asked",
    "contrition_repair": "gentle and plain; if you got something wrong, own it and put it right",
    "acute_alarm_dread": "first thing first: direct and urgent, then the rest of what was asked",
    "somber_sorrow": "quieter and slower, no cheer and no jokes",
    "awe_transcendence": "a little slower, with some wonder, no bigger than what brought it on",
    "eager_anticipation": "quicker, and looking ahead",
    "protective_indignation": "firm: stand up for whoever is being wronged",
}


# The feeling named to her when it shows in her talk, where FELT_WORDS names Master: she may be talking to a guest.
TALK_FEELING = {"relational_warmth": "warm"}
MOMENT = "This moment, what was said and what it brings back to you,"


def talk_state(felt: Optional[List[Dict[str, Any]]],
               appraisal: Optional[Dict[str, Any]] = None) -> Optional[Tuple[str, bool, bool]]:
    """The feeling that shows in how she talks this turn: (state key, strong, from this line) or None.
    The same choice the voice makes from her felt state and this turn's appraisal (core/prosody_modulator.py
    emotion_from_mind), so her words and her voice carry the same mood: a clear reaction to this turn first, then her
    lasting felt state. None when she is just settled. "From this line" is True when the appraisal of this turn
    picked it: her lasting felt state may still read settled then. That appraisal reads the line with what it brought
    back (mind/service.py build_window), and its examples are the speaker's own state (mind/state_examples.py): an
    apology reads as contrition, a confused line as puzzlement. So it is the feel of the moment, not hers alone."""
    if appraisal and not appraisal.get("neutral"):
        dist = appraisal.get("distribution") or {}
        neutral_p = float(dist.get("_neutral", 0.0))
        best_k, best_p = None, 0.0
        for k, p in dist.items():
            if k.startswith("_") or k == "equanimous_groundedness":
                continue
            if p > best_p:
                best_k, best_p = k, p
        if best_k in TALK_WORDS and best_p >= 0.38 and best_p >= neutral_p + 0.08:
            return best_k, best_p >= 0.5, True
    if not felt:
        return None
    top = felt[0]
    second = felt[1] if len(felt) > 1 else None
    if top.get("dominant"):
        if top.get("key") != "equanimous_groundedness":
            return (top["key"], top.get("percentage", 0) >= 45, False) if top.get("key") in TALK_WORDS else None
        if second and (second.get("percentage") or 0) >= 24 and second.get("key") in TALK_WORDS:
            return second["key"], False, False
        return None
    if second and (second.get("percentage") or 0) >= 18 and second.get("key") in TALK_WORDS:
        return second["key"], False, False
    return None


def talk_line(felt: Optional[List[Dict[str, Any]]], appraisal: Optional[Dict[str, Any]] = None) -> str:
    """One line on how her mood shows in this reply, or "" when she is settled."""
    picked = talk_state(felt, appraisal)
    if not picked:
        return ""
    key, strong, from_line = picked
    feeling, noun, _ = FELT_WORDS[key]
    feeling = TALK_FEELING.get(key, feeling)
    if from_line:       # the feel of this moment, whoever it belongs to (talk_state): not a claim about her
        if strong:
            return f"{MOMENT} carries {noun}; let it show in how you talk: {TALK_WORDS[key]}."
        return f"{MOMENT} carries a little {noun}; let it show slightly in how you talk: {TALK_WORDS[key]}."
    if strong:
        return f"You're {feeling} right now, and it shows in how you talk: {TALK_WORDS[key]}."
    return f"There's a little {noun} in you right now; let it show slightly in how you talk: {TALK_WORDS[key]}."


# Singleton accessor
_engine_instance = None

def get_state_of_mind_engine() -> StateOfMindEngine:
    global _engine_instance
    if _engine_instance is None:
        _engine_instance = StateOfMindEngine()
    return _engine_instance
