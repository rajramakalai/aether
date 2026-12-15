"""
Neuromorphic Endocrine Basin Engine
Continuous neurochemical reservoir tracking circulating hormones,
hybrid wall-clock half-life decay, conversational turn metabolism,
and Solomon & Corbit opponent-process titration with cathartic relief rebound.
"""
import time
import math
from typing import Dict, Any, Tuple

class EndocrineBasin:
    """
    Simulates the circulating neuroendocrine hormone pool of the human brain.
    Emotions are not discrete single-turn flags; they are continuous concentrations
    with biological half-lives, active turn metabolism, and antagonistic quenching.
    """
    def __init__(
        self,
        c_alarm_tau: float = 45.0,        # Acute adrenaline half-life in seconds
        c_cortisol_tau: float = 900.0,    # Sustained cortisol half-life in seconds (15 min)
        c_equanimity_tau: float = 3600.0, # Baseline serotonin stability (1 hour)
        gamma_turn: float = 0.80,         # Active cognitive turn metabolism (20% burn/turn)
        kappa_titrate: float = 4.5,       # Catalytic quenching constant
        eta_rebound: float = 0.65         # Opponent-process cathartic relief multiplier
    ):
        self.c_alarm_tau = c_alarm_tau
        self.c_cortisol_tau = c_cortisol_tau
        self.c_equanimity_tau = c_equanimity_tau
        self.gamma_turn = gamma_turn
        self.kappa_titrate = kappa_titrate
        self.eta_rebound = eta_rebound

        # 12-Channel Circulating Endocrine Concentrations in [0.0, 1.0]
        # Spans Negative/Defensive, Critical Converting, and Positive/Expansive
        self.chemicals = {
            # Negative / Defensive
            "alarm": 0.0,        # Adrenaline / Cortisol (threat, panic)
            "anger": 0.0,        # Frustration / Rage
            "friction": 0.0,     # Boundary conflict, pushback
            "fatigue": 0.0,      # Adenosine analogue (cognitive exhaustion)
            
            # Critical Converting
            "pain": 0.0,         # Cognitive pain / system distress
            "sadness": 0.0,      # Sorrow / Grief / Melancholy
            "contrition": 0.0,   # Remorse / self-corrective guilt
            "sooth": 0.0,        # Cathartic vagal relief / safety
            "confusion": 0.0,    # Perplexity / Cognitive Dissonance / Clarification cue
            
            # Positive / Expansive
            "equanimity": 0.85,  # Serenity / GABA / Zen baseline
            "pride": 0.60,       # Endorphin / Technical mastery
            "curious": 0.50,     # Dopamine / Architectural seeking
            "bonding": 0.70      # Oxytocin / Relational warmth
        }

        self.last_update_time = time.time()
        self.turn_count = 0
        self.active_rebound = False
        self.rebound_intensity = 0.0

    def step_time(self, current_time: float = None) -> Dict[str, float]:
        """
        Applies passive wall-clock exponential half-life decay.
        Called continuously or at the start of any cognitive cycle.
        """
        if current_time is None:
            current_time = time.time()
        delta_sec = max(0.0, current_time - self.last_update_time)
        self.last_update_time = current_time

        if delta_sec > 0:
            # Alarm decay (two-tier: acute adrenaline + sustained cortisol)
            alarm_tau = self.c_alarm_tau if self.chemicals["alarm"] < 0.6 else self.c_cortisol_tau
            self.chemicals["alarm"] *= math.exp(-delta_sec / alarm_tau)
            self.chemicals["anger"] *= math.exp(-delta_sec / 60.0)
            self.chemicals["friction"] *= math.exp(-delta_sec / 90.0)
            self.chemicals["pain"] *= math.exp(-delta_sec / 120.0)
            self.chemicals["sadness"] *= math.exp(-delta_sec / 300.0)
            self.chemicals["sooth"] *= math.exp(-delta_sec / 120.0)
            self.chemicals["contrition"] *= math.exp(-delta_sec / 300.0)
            self.chemicals["confusion"] *= math.exp(-delta_sec / 45.0)

            # Equanimity gently relaxes towards its baseline of 0.85
            eq_diff = 0.85 - self.chemicals["equanimity"]
            self.chemicals["equanimity"] += eq_diff * (1.0 - math.exp(-delta_sec / self.c_equanimity_tau))

        # Clamp values
        for k in self.chemicals:
            self.chemicals[k] = max(0.0, min(1.0, self.chemicals[k]))

        return dict(self.chemicals)

    def step_turn(self):
        """
        Applies active cognitive metabolism factor (gamma_turn).
        In biology, active speaking and reasoning metabolizes circulating hormones.
        """
        self.turn_count += 1
        self.step_time()
        # Active metabolic burning
        self.chemicals["alarm"] *= self.gamma_turn
        self.chemicals["anger"] *= self.gamma_turn
        self.chemicals["friction"] *= self.gamma_turn
        self.chemicals["pain"] *= self.gamma_turn
        self.chemicals["sadness"] *= self.gamma_turn
        self.chemicals["contrition"] *= self.gamma_turn
        self.chemicals["confusion"] *= self.gamma_turn
        
        # If rebound was active, it settles during the turn
        if self.active_rebound:
            self.rebound_intensity *= 0.5
            if self.rebound_intensity < 0.05:
                self.active_rebound = False
                self.rebound_intensity = 0.0

    def inject_impulse(self, impulse: Dict[str, float], weight: float = 1.0) -> Tuple[Dict[str, float], Dict[str, Any]]:
        """
        Injects a sensory impulse (e.g. from EmbeddingGemma impulse head) into the basin.
        Evaluates competitive titration and Solomon & Corbit opponent-process rebound.
        """
        self.step_time()
        prior_alarm = self.chemicals["alarm"]
        incoming_alarm = impulse.get("alarm", 0.0) * weight
        incoming_sooth = impulse.get("trust", impulse.get("sooth", 0.0)) * weight
        incoming_friction = impulse.get("friction", 0.0) * weight
        incoming_anger = impulse.get("anger", incoming_friction * 0.8) * weight
        incoming_sadness = impulse.get("sadness", 0.0) * weight
        incoming_pain = impulse.get("pain", 0.0) * weight

        # 1. Direct Injections across the matrix
        self.chemicals["alarm"] = min(1.0, self.chemicals["alarm"] + incoming_alarm)
        self.chemicals["anger"] = min(1.0, self.chemicals["anger"] + incoming_anger)
        self.chemicals["friction"] = min(1.0, self.chemicals["friction"] + incoming_friction)
        self.chemicals["sadness"] = min(1.0, self.chemicals["sadness"] + incoming_sadness)
        self.chemicals["pain"] = min(1.0, self.chemicals["pain"] + incoming_pain)
        self.chemicals["curious"] = min(1.0, self.chemicals["curious"] + impulse.get("curious", 0.0) * weight)
        self.chemicals["pride"] = min(1.0, self.chemicals["pride"] + impulse.get("pride", 0.0) * weight)
        self.chemicals["contrition"] = min(1.0, self.chemicals["contrition"] + impulse.get("contrition", 0.0) * weight)
        self.chemicals["bonding"] = min(1.0, self.chemicals["bonding"] + impulse.get("bonding", 0.0) * weight)

        titration_report = {
            "quenched_alarm": 0.0,
            "relief_rebound": 0.0,
            "vagal_bloom_triggered": False
        }

        # 2. Opponent-Process Titration: Reassurance meeting active Alarm
        if incoming_sooth > 0.15 and prior_alarm > 0.15:
            # Catalytic quenching of alarm
            quench_amount = min(self.chemicals["alarm"], self.kappa_titrate * incoming_sooth * prior_alarm * 0.4)
            self.chemicals["alarm"] = max(0.0, self.chemicals["alarm"] - quench_amount)
            
            # Solomon & Corbit Cathartic Relief Rebound:
            # Mobilized metabolic arousal is converted into deep relief and relational warmth
            arousal = impulse.get("arousal", 0.5)
            rebound_surge = self.eta_rebound * min(prior_alarm, incoming_sooth) * (1.0 + arousal)
            self.chemicals["sooth"] = min(1.0, self.chemicals["sooth"] + rebound_surge)
            self.chemicals["equanimity"] = min(1.0, self.chemicals["equanimity"] + rebound_surge * 0.5)

            self.active_rebound = True
            self.rebound_intensity = rebound_surge

            titration_report["quenched_alarm"] = quench_amount
            titration_report["relief_rebound"] = rebound_surge
            titration_report["vagal_bloom_triggered"] = True
        else:
            self.chemicals["sooth"] = min(1.0, self.chemicals["sooth"] + incoming_sooth)

        return dict(self.chemicals), titration_report

    def get_snapshot(self) -> Dict[str, Any]:
        """Returns snapshot for database serialization and UI rendering."""
        self.step_time()
        return {
            "chemicals": dict(self.chemicals),
            "turn_count": self.turn_count,
            "active_rebound": self.active_rebound,
            "rebound_intensity": round(self.rebound_intensity, 4),
            "last_update_time": self.last_update_time
        }
