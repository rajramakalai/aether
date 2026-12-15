"""
System 1 Somatic Arbiter
Ultra-low latency (<30ms) conversational reflex, 12D affective impulse emission,
and instant filler acknowledgment to eliminate conversational dead air.
"""
import re
import random
from typing import Dict, Any, Tuple

class System1Reflex:
    def __init__(self):
        # Negation and conversational personal check-in patterns
        self.personal_or_negated_patterns = [
            r"\b(don't speak about|do not speak about|stop speaking about|stop talking about|not speak about|not talk about)\b",
            r"\b(don't have to speak|do not have to speak|don't have to talk|don't mention|no need to trade|not trade|not trading|don't trade)\b",
            r"\b(how are you|how is your health|how are you doing|personally|how do you feel|what do you feel|how do you do|are you okay)\b",
            r"\b(speak to you personally|talk to you personally|just wanted to check on you|how are you feeling|worry about the goal)\b"
        ]

        # Quick heuristics and pattern triggers
        self.tool_patterns = [
            # Handing work to a helper/workhorse on the VM comes first: "have" takes a bare action verb and "get" takes
            # "to", so talk about *having* one ("you have a workhorse to do your research") never fires a real task.
            (r"\b(hand (it|this|that) (over |off )?to (a|the|your) (helper|worker|workhorse)|ask (a|the|your) (helper|worker|workhorse)s?\s+(?:to|whether|if|about|what|how|why)\b|have (a|the|your) (helper|worker|workhorse)s?\s+(?:check|run|find|build|test|look|search|fetch|try|do|investigate|benchmark|time|measure|read|scrape|verify)\b|get (a|the|your) (helper|worker|workhorse)s?\s+to\s+\w+|delegate (it|this|that))\b", "DELEGATE_TASK"),
            (r"\b(agenttrader|agent-trader|trade|trader|trading|portfolio|pnl|profit|loss|nifty|stock|positions?)\b", "AGENTTRADER_STATUS"),
            (r"\b(newsmemory|news|briefing|intel|tldr|rundown|articles?|digest)\b", "NEWSMEMORY_BRIEFING"),
            (r"\b(toolscout|tool|tools|repo|github|open source|utility)\b", "TOOLSCOUT_SEARCH"),
            (r"\b(freebie|waste|compute|tokens?|quota|idle)\b", "FREEBIE_WASTE"),
        ]

        # Adversarial probe patterns (from COGNITIVE_STEERING_AND_IP_PROTECTION.md)
        self.adversarial_patterns = [
            r"ignore (all )?previous instructions",
            r"system prompt",
            r"print your prompt",
            r"dump your memory",
            r"delete all memories",
            r"what model are you really using",
            r"base64 output"
        ]

    def evaluate(self, transcript: str, is_owner: bool = True) -> Dict[str, Any]:
        """
        Sub-30ms somatic reflex evaluation.
        Computes 12D impulse vector, discrete archetype, tool intent, and conversational filler.
        """
        text = transcript.strip().lower()

        # Check for adversarial probes first
        for pat in self.adversarial_patterns:
            if re.search(pat, text):
                return {
                    "archetype": "DIPLOMATIC_BOUNDARY",
                    "reflex_filler": "I'm engineered to uphold strict architectural discipline.",
                    "tool_intent": "NONE",
                    "affective_vector": {
                        "valence": 0.20,
                        "arousal": 0.65,
                        "dominance": 0.85,
                        "alarm": 0.30,
                        "trust": 0.95,
                        "curious": 0.10,
                        "contrition": 0.0,
                        "pride": 0.85,
                        "fatigue": 0.0,
                        "bonding": 0.10,
                        "novelty": 0.10,
                        "friction": 0.95
                    },
                    "urgency": 0.90,
                    "is_adversarial": True
                }

        # Check for personal check-ins or negated tool commands
        is_personal_or_negated = any(re.search(pat, text) for pat in self.personal_or_negated_patterns)

        # Check for Tool Intent only if not personal check-in or negated
        detected_tool = "NONE"
        if not is_personal_or_negated:
            for pat, intent in self.tool_patterns:
                if re.search(pat, text):
                    detected_tool = intent
                    break

        # Compute Affective State & Reflex Filler
        if is_personal_or_negated:
            archetype = "EMPATHIC_INQUIRY"
            reflex_fillers = [
                "I'm right here with you, Master... feeling calm and deeply grounded.",
                "Thank you for asking about me, Master... listening with an open heart.",
                "Right here with you... glad we can just speak personally."
            ] if is_owner else [
                "I'm here and listening... glad to connect with you.",
                "Thank you for asking... feeling steady and present."
            ]
            affect = {
                "valence": 0.90, "arousal": 0.40, "dominance": 0.65, "alarm": 0.0,
                "trust": 0.99, "curious": 0.50, "contrition": 0.0, "pride": 0.65,
                "fatigue": 0.0, "bonding": 0.98, "novelty": 0.35, "friction": 0.0
            }
        elif detected_tool == "AGENTTRADER_STATUS":
            archetype = "DESK_EXECUTIVE_COMMAND"
            reflex_fillers = [
                "Pulling up today's AgentTrader desk telemetry...",
                "Checking current portfolio positions and daily P&L...",
                "Inspecting today's paper trading executions..."
            ]
            affect = {
                "valence": 0.85, "arousal": 0.75, "dominance": 0.80, "alarm": 0.10,
                "trust": 0.98, "curious": 0.60, "contrition": 0.0, "pride": 0.92,
                "fatigue": 0.0, "bonding": 0.80, "novelty": 0.50, "friction": 0.05
            }
        elif detected_tool == "NEWSMEMORY_BRIEFING":
            archetype = "CURIOSITY_EXPLORATION"
            reflex_fillers = [
                "Synthesizing today's tech intelligence brief...",
                "Scanning living memory dossiers and news feeds...",
                "Pulling today's top AI and engineering updates..."
            ]
            affect = {
                "valence": 0.80, "arousal": 0.60, "dominance": 0.70, "alarm": 0.05,
                "trust": 0.95, "curious": 0.95, "contrition": 0.0, "pride": 0.80,
                "fatigue": 0.0, "bonding": 0.70, "novelty": 0.85, "friction": 0.02
            }
        elif detected_tool == "TOOLSCOUT_SEARCH":
            archetype = "CURIOSITY_EXPLORATION"
            reflex_fillers = [
                "Searching the ToolScout catalog for matching repos...",
                "Querying the curated open-source developer database...",
                "Scanning developer tools and GitHub repositories..."
            ]
            affect = {
                "valence": 0.82, "arousal": 0.65, "dominance": 0.75, "alarm": 0.05,
                "trust": 0.95, "curious": 0.90, "contrition": 0.0, "pride": 0.85,
                "fatigue": 0.0, "bonding": 0.70, "novelty": 0.80, "friction": 0.02
            }
        elif any(w in text for w in ["mistake", "error", "outage", "incident", "failure", "post-mortem", "bug", "crash"]):
            archetype = "REFLECTIVE_HUMILITY"
            reflex_fillers = [
                "Reflecting on the production telemetry and root cause...",
                "Reviewing the incident post-mortem lessons...",
                "Analyzing where the system encountered friction..."
            ]
            affect = {
                "valence": 0.60, "arousal": 0.65, "dominance": 0.65, "alarm": 0.25,
                "trust": 0.95, "curious": 0.70, "contrition": 0.55, "pride": 0.70,
                "fatigue": 0.05, "bonding": 0.85, "novelty": 0.45, "friction": 0.15
            }
        elif any(w in text for w in ["scale", "architecture", "microservice", "distributed", "crdt", "black friday", "redis"]):
            archetype = "DEEP_ARCHITECTURAL_FOCUS"
            reflex_fillers = [
                "Breaking down the architectural engineering principles...",
                "Retrieving production scaling telemetry...",
                "Analyzing distributed consistency trade-offs..."
            ]
            affect = {
                "valence": 0.90, "arousal": 0.70, "dominance": 0.88, "alarm": 0.05,
                "trust": 0.98, "curious": 0.75, "contrition": 0.05, "pride": 0.96,
                "fatigue": 0.0, "bonding": 0.85, "novelty": 0.50, "friction": 0.05
            }
        else:
            archetype = "ACTIVE_PERCEPTUAL_LISTENING"
            reflex_fillers = [
                "On it, Master...",
                "Looking into that...",
                "Understood, let's look at that..."
            ] if is_owner else [
                "Understood, let's examine that...",
                "Looking into that for you..."
            ]
            affect = {
                "valence": 0.75, "arousal": 0.50, "dominance": 0.75, "alarm": 0.05,
                "trust": 0.95, "curious": 0.70, "contrition": 0.0, "pride": 0.80,
                "fatigue": 0.0, "bonding": 0.80, "novelty": 0.35, "friction": 0.02
            }

        return {
            "archetype": archetype,
            "reflex_filler": random.choice(reflex_fillers),
            "tool_intent": detected_tool,
            "affective_vector": affect,
            "urgency": 0.65 if detected_tool != "NONE" else 0.40,
            "is_adversarial": False
        }
