#!/usr/bin/env python3
"""
Aether Unified Multi-Tier Decision Client
Cascades between:
1. Local Port 5015 System 1 Decision Microservice (instant zero-cost resident on Oracle VM)
2. In-process AetherDecisionRouter (direct non-autoregressive cascade)
3. Modal Labs Serverless (if configured and safe)
4. Deterministic Local Heuristics
"""

import os
import sys
import time
import json
import requests
from typing import Dict, Any, List, Optional
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from core.modal_usage_monitor import get_modal_usage_monitor
from core.decision_router import get_decision_router

MODAL_DECIDE_URL = os.environ.get("MODAL_JEFF_URL", "")
LOCAL_DECIDE_URL = os.environ.get("LOCAL_JEFF_URL", "http://127.0.0.1:5015/decide")


class DecisionClient:
    def __init__(self):
        self.modal_url = MODAL_DECIDE_URL
        self.local_url = LOCAL_DECIDE_URL
        self.monitor = get_modal_usage_monitor()
        self.router = get_decision_router()

    def decide(
        self,
        voice_command: str,
        options: List[Dict[str, Any]],
        state_context: str = "Desktop Environment",
        prior_boosts: Optional[Dict[str, float]] = None,
        domain: str = "DEC_TURN_ARBITRATION",
        timeout: float = 3.5
    ) -> Dict[str, Any]:
        """
        Executes a discrete decision query across the zero-cost cascading failover:
        1. Local Port 5015 on Oracle VM (sub-millisecond local loopback)
        2. Direct in-process AetherDecisionRouter (Python in-memory cascade)
        3. Modal Serverless (if circuit breaker is SAFE and configured)
        4. Deterministic Heuristic fallback
        """
        t0 = time.perf_counter()
        payload = {
            "voice_command": voice_command,
            "state_context": state_context,
            "options": options,
            "prior_boosts": prior_boosts or {},
            "domain": domain
        }

        # -------------------------------------------------------------
        # Tier 1: Local Oracle Cloud ARM VM Microservice (Port 5015)
        # -------------------------------------------------------------
        if self.local_url:
            try:
                l_t0 = time.perf_counter()
                resp = requests.post(self.local_url, json=payload, timeout=timeout)
                duration_ms = (time.perf_counter() - l_t0) * 1000.0

                if resp.status_code == 200:
                    data = resp.json()
                    data["tier_latency_ms"] = round(duration_ms, 1)
                    return data
            except Exception:
                # Port 5015 might be starting up or in standalone test
                pass

        # -------------------------------------------------------------
        # Tier 2: Direct In-Process AetherDecisionRouter
        # -------------------------------------------------------------
        try:
            r_t0 = time.perf_counter()
            opt_dict = {}
            for idx, opt in enumerate(options):
                oid = str(opt.get("id", opt.get("key", str(idx))))
                label = opt.get("label", opt.get("name", oid))
                desc = opt.get("desc", opt.get("description", ""))
                opt_dict[oid] = f"{label} — {desc}".strip() if desc else label

            r_res = self.router.decide(
                state=f"State: {state_context}. Command/Thought: {voice_command}",
                question=f"Evaluate addressee intent or cognitive state for: '{voice_command}'",
                options=opt_dict,
                domain=domain
            )
            probs = dict(r_res.get("probabilities", {}))
            if prior_boosts and probs:
                for oid, boost in prior_boosts.items():
                    if oid in probs:
                        probs[oid] += float(boost)
                total_p = sum(probs.values()) or 1.0
                probs = {k: round(v / total_p, 4) for k, v in probs.items()}
                winner_id = max(probs.items(), key=lambda x: x[1])[0]
                r_res["selected_option_id"] = winner_id

            duration_ms = (time.perf_counter() - r_t0) * 1000.0
            return {
                "selected_option_id": r_res.get("selected_option_id", r_res.get("choice")),
                "choice": r_res.get("choice"),
                "confidence": r_res.get("confidence", 0.70),
                "latency_ms": round(duration_ms, 1),
                "source": r_res.get("source", "in_process_router"),
                "device": "cpu_in_process",
                "tier": r_res.get("tier", "tier0"),
                "distribution": probs,
                "raw_scores": r_res.get("raw_scores", {})
            }
        except Exception as e:
            print(f"⚠️ [DecisionClient] In-process router exception: {e}")

        # -------------------------------------------------------------
        # Tier 3: Deterministic Fallback based on boosts or first option
        # -------------------------------------------------------------
        best_id = options[0].get("id", "default") if options else "unknown"
        if prior_boosts:
            best_id = max(prior_boosts.items(), key=lambda x: x[1])[0]

        return {
            "selected_option_id": best_id,
            "choice": best_id,
            "confidence": 0.50,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            "source": "deterministic_fallback",
            "tier": "fallback_local",
            "distribution": {opt.get("id", str(i)): 1.0 / len(options) for i, opt in enumerate(options)}
        }


_decision_client_instance = None

def get_decision_client() -> DecisionClient:
    global _decision_client_instance
    if _decision_client_instance is None:
        _decision_client_instance = DecisionClient()
    return _decision_client_instance
