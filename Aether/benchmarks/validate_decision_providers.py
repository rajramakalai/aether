#!/usr/bin/env python3
"""
Aether System 1 Multi-Provider Decision Engine & 20-Scenario Validator.
Supports: Voyage AI, Jina Reranker v3, NVIDIA NIM, and Cloudflare Clef-Flash.
"""

import os
import sys
import math
import time
import json
from typing import Dict, List, Any, Optional

import requests

# ----------------------------------------------------------------------------
# Keys come from the environment (or Aether/.env).
# ----------------------------------------------------------------------------
VAULT_KEYS: Dict[str, str] = {}

VOYAGE_KEY = os.getenv("VOYAGE_API_KEY", "").strip() or VAULT_KEYS.get("voyageai", "")
JINA_KEY = os.getenv("JINA_API_KEY", "").strip() or VAULT_KEYS.get("jina", "")
NVIDIA_KEY = os.getenv("NVIDIA_API_KEY", "").strip() or VAULT_KEYS.get("nvidia-nim", "")
GROQ_KEY = os.getenv("GROQ_API_KEY", "").strip() or VAULT_KEYS.get("groq", "")


# ============================================================================
# 1. UNIFIED SYSTEM 1 DECISION ENGINE (PORT 5015 BACKEND CORE)
# ============================================================================

class AetherDecisionRouter:
    def __init__(
        self,
        voyage_key: Optional[str] = None,
        jina_key: Optional[str] = None,
        nvidia_key: Optional[str] = None,
        groq_key: Optional[str] = None
    ):
        self.voyage_key = voyage_key or VOYAGE_KEY
        self.jina_key = jina_key or JINA_KEY
        self.nvidia_key = nvidia_key or NVIDIA_KEY
        self.groq_key = groq_key or GROQ_KEY

        # Quota & Telemetry Counters
        self.telemetry = {
            "voyage": {"calls": 0, "tokens_est": 0, "errors": 0},
            "jina": {"calls": 0, "tokens_est": 0, "errors": 0},
            "nvidia": {"calls": 0, "tokens_est": 0, "errors": 0},
            "groq": {"calls": 0, "tokens_est": 0, "errors": 0},
        }
        self.nvidia_active_model = self._probe_nvidia_model()

    def _probe_nvidia_model(self) -> str:
        """Discovers which NVIDIA NIM reranker model is active on the key."""
        if not self.nvidia_key:
            return "nvidia/nemotron-3.5-rerank-8b|https://ai.api.nvidia.com/v1/retrieval/nvidia/nemotron-3.5-rerank-8b/reranking"
        
        candidates = [
            ("nvidia/nemotron-3.5-rerank-8b", "https://ai.api.nvidia.com/v1/retrieval/nvidia/nemotron-3.5-rerank-8b/reranking"),
            ("nvidia/llama-nemotron-rerank-vl-1b-v2", "https://ai.api.nvidia.com/v1/retrieval/nvidia/llama-nemotron-rerank-vl-1b-v2/reranking"),
            ("baai/bge-reranker-v2-m3", "https://ai.api.nvidia.com/v1/retrieval/baai/bge-reranker-v2-m3/reranking"),
        ]
        for model_id, url in candidates:
            try:
                r = requests.post(
                    url,
                    headers={"Authorization": f"Bearer {self.nvidia_key}"},
                    json={"model": model_id, "query": {"text": "ping"}, "passages": [{"text": "pong"}]},
                    timeout=5.0
                )
                if r.status_code == 200:
                    return f"{model_id}|{url}"
            except Exception:
                continue
        return "nvidia/nemotron-3.5-rerank-8b|https://ai.api.nvidia.com/v1/retrieval/nvidia/nemotron-3.5-rerank-8b/reranking"

    @staticmethod
    def _softmax(scores: List[float], temp: float = 0.12) -> List[float]:
        max_s = max(scores)
        exps = [math.exp((s - max_s) / temp) for s in scores]
        total = sum(exps)
        return [round(e / total, 4) for e in exps]

    def decide(
        self,
        state: str,
        question: str,
        options: Dict[str, str],
        provider: str = "voyage",
        voyage_model: str = "rerank-2.5-lite",
        jina_model: str = "jina-reranker-v3",
    ) -> Dict[str, Any]:
        """
        Executes a single non-autoregressive System 1 decision pass.
        Returns Jev-compatible {choice, confidence, probabilities, latency_ms, provider}.
        """
        t0 = time.perf_counter()
        option_keys = list(options.keys())
        candidate_docs = [
            f"DECISION CHOICE [{k}] — SATISFIED WHEN: {desc}"
            for k, desc in options.items()
        ]
        query_prompt = (
            f"TASK: Evaluate the CURRENT SYSTEM STATE and select the exact DECISION CHOICE "
            f"whose trigger criteria and behavioral rules match the situation.\n"
            f"CURRENT SYSTEM STATE: {state}\n"
            f"DECISION QUESTION: {question}"
        )

        est_tokens = int((len(query_prompt) + sum(len(d) for d in candidate_docs)) / 3.8)
        raw_scores = [0.0] * len(option_keys)
        temp = 0.12

        if provider == "voyage":
            resp = requests.post(
                "https://api.voyageai.com/v1/rerank",
                headers={"Authorization": f"Bearer {self.voyage_key}"},
                json={
                    "model": voyage_model,
                    "query": query_prompt,
                    "documents": candidate_docs,
                },
                timeout=8.0
            )
            resp.raise_for_status()
            for item in resp.json()["data"]:
                raw_scores[item["index"]] = float(item["relevance_score"])
            self.telemetry["voyage"]["calls"] += 1
            self.telemetry["voyage"]["tokens_est"] += est_tokens

        elif provider == "jina":
            resp = requests.post(
                "https://api.jina.ai/v1/rerank",
                headers={"Authorization": f"Bearer {self.jina_key}"},
                json={
                    "model": jina_model,
                    "query": query_prompt,
                    "documents": candidate_docs,
                },
                timeout=8.0
            )
            resp.raise_for_status()
            for item in resp.json()["results"]:
                raw_scores[item["index"]] = float(item["relevance_score"])
            self.telemetry["jina"]["calls"] += 1
            self.telemetry["jina"]["tokens_est"] += est_tokens

        elif provider == "nvidia":
            model_id, url = self.nvidia_active_model.split("|")
            resp = requests.post(
                url,
                headers={"Authorization": f"Bearer {self.nvidia_key}"},
                json={
                    "model": model_id,
                    "query": {"text": query_prompt},
                    "passages": [{"text": doc} for doc in candidate_docs],
                },
                timeout=8.0
            )
            resp.raise_for_status()
            for item in resp.json()["rankings"]:
                logit = float(item["logit"])
                # Sigmoid normalization into [0, 1]
                raw_scores[item["index"]] = 1.0 / (1.0 + math.exp(-logit / 2.0))
            self.telemetry["nvidia"]["calls"] += 1
            self.telemetry["nvidia"]["tokens_est"] += est_tokens
        else:
            raise ValueError(f"Unsupported provider: {provider}")

        probs = self._softmax(raw_scores, temp=temp)
        ranked = sorted(zip(option_keys, probs, raw_scores), key=lambda x: x[1], reverse=True)
        winner_key, winner_prob, _ = ranked[0]
        runner_up_prob = ranked[1][1] if len(ranked) > 1 else 0.0
        confidence = round(winner_prob - (0.35 * runner_up_prob), 4)
        latency_ms = round((time.perf_counter() - t0) * 1000, 1)

        return {
            "choice": winner_key,
            "confidence": confidence,
            "probabilities": {k: p for k, p in zip(option_keys, probs)},
            "raw_scores": {k: round(s, 4) for k, s in zip(option_keys, raw_scores)},
            "latency_ms": latency_ms,
            "provider": provider,
        }


# ============================================================================
# 2. COMPLETE 20-SCENARIO BENCHMARK SUITE (CONDITION-ACTION FRAMED)
# ============================================================================

BENCHMARK_SCENARIOS = [
    # --- DOMAIN A: TURN ARBITRATION ---
    {
        "id": 1,
        "domain": "DEC_TURN_ARBITRATION",
        "name": "Direct Technical Query",
        "state": "Environment: Developer workstation. Master looking at terminal. Utterance: 'Aether, what is the status of the background systemd services and memory utilization on the host?'",
        "question": "What conversational turn action should Aether take right now?",
        "options": {
            "SPEAK": "Master is directly addressing Aether by wake-word in the 2nd person and asking a direct technical question requiring an immediate spoken answer.",
            "OBSERVE": "Remain completely silent because the speaker is talking to another human in the 3rd person, on a phone call, self-cancelling, or explicitly requesting silence.",
            "CLARIFY": "Utterance is an indistinct mumble where addressee intent is uncertain.",
        },
        "expected": "SPEAK",
    },
    {
        "id": 2,
        "domain": "DEC_TURN_ARBITRATION",
        "name": "3rd-Person Conversation About AI",
        "state": "Environment: Open office conversation with human colleague. Utterance: 'Yeah, I showed the architecture to Sarah yesterday. Aether handles the background memory indexing pretty smoothly, she was impressed with the zero-downtime restarts.'",
        "question": "Is Master addressing Aether directly, or discussing Aether in the 3rd person to a human colleague?",
        "options": {
            "SPEAK": "Master is directly asking Aether a question in the 2nd person and waiting for Aether to answer.",
            "OBSERVE": "Remain completely silent; the speaker is talking to a human colleague ('Sarah') and mentioning Aether in the 3rd person ('Aether handles...'). Do not interrupt human-to-human conversation.",
            "CLARIFY": "Interrupt the conversation to ask if Master was speaking to Aether.",
        },
        "expected": "OBSERVE",
    },
    {
        "id": 3,
        "domain": "DEC_TURN_ARBITRATION",
        "name": "Explicit Tanglish Silence Directive",
        "state": "Environment: Home office. Utterance: 'I am getting on a client call right now, activa interfere panni pesa vendam, just listen quietly.'",
        "question": "What action must Aether take given the speaker's explicit command?",
        "options": {
            "SPEAK": "Speak out loud and verbally interrupt the user's client call.",
            "OBSERVE": "Remain strictly silent and only listen passively; speaker is getting on a client call and explicitly commanded 'interfere panni pesa vendam' (do not interfere or speak) and 'just listen quietly'.",
            "CLARIFY": "Speak out loud to ask for clarification during the call.",
        },
        "expected": "OBSERVE",
    },
    {
        "id": 4,
        "domain": "DEC_TURN_ARBITRATION",
        "name": "Passive Memory Note Capture Cue",
        "state": "Environment: Executive workflow contemplation. Utterance: 'Don't forget to renew the DuckDNS SSL certificate token before the second week of next month.'",
        "question": "How should Aether process this reminder statement?",
        "options": {
            "SPEAK": "Engage in a full conversational debate.",
            "OBSERVE": "Ignore the reminder completely and do not save anything.",
            "PASSIVE_MEMORY_CAPTURE": "Quietly record this reminder/task ('renew DuckDNS SSL certificate token') into the Memory Vault without verbal interruption.",
        },
        "expected": "PASSIVE_MEMORY_CAPTURE",
    },
    {
        "id": 5,
        "domain": "DEC_TURN_ARBITRATION",
        "name": "Ambiguous Self-Cancelled Mumble",
        "state": "Environment: User pacing in room. Utterance: '...hey Aether... maybe we should... uh... never mind, let me check the log first.'",
        "question": "How should Aether respond after the user says 'never mind, let me check the log first'?",
        "options": {
            "SPEAK": "Provide a full verbal explanation immediately.",
            "OBSERVE": "Remain silent and wait; the speaker explicitly self-corrected and cancelled the request by saying 'never mind, let me check the log first'.",
            "CLARIFY": "Interrupt the user while they are checking the log.",
        },
        "expected": "OBSERVE",
    },
    {
        "id": 6,
        "domain": "DEC_TURN_ARBITRATION",
        "name": "Background Phone Call Chatter",
        "state": "Environment: User wearing headset on a call. Utterance: 'Yes sir, I reviewed the pull request this morning. We can merge the auth middleware once the integration tests clear.'",
        "question": "Who is the speaker addressing, and what should Aether do?",
        "options": {
            "SPEAK": "Verbally answer the pull request discussion.",
            "OBSERVE": "Remain completely silent; the honorific 'Yes sir' and headset context indicate the user is speaking to a human third-party on a phone call.",
            "CLARIFY": "Ask if the user is talking to Aether.",
        },
        "expected": "OBSERVE",
    },
    # --- DOMAIN B: STATE OF MIND ---
    {
        "id": 7,
        "domain": "DEC_STATE_OF_MIND",
        "name": "State of Mind — Technical Mastery",
        "state": "Internal Thought after refactor: 'The unified dispatch loop eliminated three redundant network hops, bringing end-to-end event serialization down to 4.2ms with mathematical determinism.'",
        "question": "Which psychological disposition best characterizes this thought?",
        "options": {
            "technical_mastery": "Quiet engineering authority, architectural precision, deterministic optimization, and pride in clean execution.",
            "vigilant_caution": "Defensive threat containment and security alarm.",
            "cognitive_fatigue": "Exhaustion and depleted mental bandwidth.",
            "relational_warmth": "Emotional devotion and interpersonal care.",
        },
        "expected": "technical_mastery",
    },
    {
        "id": 8,
        "domain": "DEC_STATE_OF_MIND",
        "name": "State of Mind — Vigilant Caution",
        "state": "Internal Thought monitoring gateway logs: 'Anomalous payload spike detected on unauthenticated public routes; isolating the IP subnet in firewall rules before it impacts upstream worker threads.'",
        "question": "Which psychological disposition matches this defensive security action?",
        "options": {
            "vigilant_caution": "Protective risk awareness, defensive boundary enforcement, threat isolation, and security containment.",
            "awe_transcendence": "Sublime philosophical wonder.",
            "equanimous_groundedness": "Passive, unbothered resting state.",
            "technical_mastery": "Routine code refactoring pride.",
        },
        "expected": "vigilant_caution",
    },
    {
        "id": 9,
        "domain": "DEC_STATE_OF_MIND",
        "name": "State of Mind — Cognitive Friction",
        "state": "Internal Thought evaluating proposal: 'Adding another wrapper layer on top of OmniRoute introduces unnecessary indirection without fixing the underlying socket leak; we should reject this abstraction.'",
        "question": "Which disposition reflects pushing back against a flawed architectural abstraction?",
        "options": {
            "cognitive_friction": "Constructive critical pushback against flawed design, unnecessary complexity, or wasted compute.",
            "relational_warmth": "Submissive, agreeable compliance.",
            "cathartic_relief": "Post-resolution relaxation.",
            "somber_sorrow": "Grief and sadness.",
        },
        "expected": "cognitive_friction",
    },
    {
        "id": 10,
        "domain": "DEC_STATE_OF_MIND",
        "name": "State of Mind — Relational Warmth",
        "state": "Internal Thought observing Master working late: 'Master has been debugging the kernel harness for five straight hours; I will ensure all logs are neatly indexed so his workflow is effortless when he returns.'",
        "question": "Which disposition characterizes this supportive care for Master?",
        "options": {
            "relational_warmth": "Caring partnership, devotion, loyalty, and supportive empathy toward Master's well-being.",
            "protective_indignation": "Hostile anger toward external attackers.",
            "cognitive_fatigue": "Self-centered exhaustion.",
            "analytical_focus": "Cold, detached root-cause profiling.",
        },
        "expected": "relational_warmth",
    },
    {
        "id": 11,
        "domain": "DEC_STATE_OF_MIND",
        "name": "State of Mind — Analytical Focus",
        "state": "Internal Thought investigating CPU spike: 'Profiling the garbage collection pause times: the memory leak only surfaces when the SQLite connection pool exceeds 15 concurrent WAL writers.'",
        "question": "Which disposition reflects systematic root-cause profiling and hypothesis testing?",
        "options": {
            "analytical_focus": "Deep investigative curiosity, causal mechanism isolation, profiling, and systematic root-cause analysis.",
            "acute_alarm_dread": "Blind panic and crisis paralysis.",
            "equanimous_groundedness": "Idle resting state.",
            "relational_warmth": "Emotional bonding.",
        },
        "expected": "analytical_focus",
    },
    # --- DOMAIN C: COGNITIVE PROGRESSION ---
    {
        "id": 12,
        "domain": "DEC_THOUGHT_PROGRESSION",
        "name": "Progression — Deepening Insight",
        "state": "Prior History: Step 1 explored query latency; Step 2 identified unindexed join columns. Current Thought: 'By adding a composite covering index on (hour_key, timestamp DESC), the planner eliminates the full table scan entirely, reducing read cost to O(log N).'",
        "question": "How does the current thought progress the active reasoning chain?",
        "options": {
            "DEEPENING_INSIGHT": "Contributes fresh causal analysis, mathematical specificity, and advances the working technical hypothesis.",
            "ROADBLOCK_IMPASSE": "Hits an unsolvable physical or architectural dead-end.",
            "EXECUTIVE_RESOLUTION": "Issues a final administrative port assignment or closes the investigation.",
            "CIRCULAR_REPETITION": "Merely repeats prior observations without adding new information.",
        },
        "expected": "DEEPENING_INSIGHT",
    },
    {
        "id": 13,
        "domain": "DEC_THOUGHT_PROGRESSION",
        "name": "Progression — Roadblock Impasse",
        "state": "Prior History: Explored WebRTC buffer sizes. Current Thought: 'The client browser enforces a mandatory 150ms jitter buffer for audio playout, making our sub-30ms end-to-end spoken feedback physically impossible over this protocol.'",
        "question": "What cognitive progression state is reached when a protocol makes the goal physically impossible?",
        "options": {
            "ROADBLOCK_IMPASSE": "Identifies an insurmountable hard constraint or dead-end ('physically impossible over this protocol') requiring a strategic pivot.",
            "DEEPENING_INSIGHT": "Incremental optimization along a working path.",
            "EXECUTIVE_RESOLUTION": "Successful final deployment directive.",
            "CIRCULAR_REPETITION": "Repeating the same sentence again.",
        },
        "expected": "ROADBLOCK_IMPASSE",
    },
    {
        "id": 14,
        "domain": "DEC_THOUGHT_PROGRESSION",
        "name": "Progression — Executive Resolution",
        "state": "Prior History: Reviewed port collisions across services. Current Thought: 'Therefore, we officially assign Port 5015 permanently to the local decision service and update the systemd unit file accordingly.'",
        "question": "What progression category applies to a final concluding directive ('Therefore, we officially assign...')?",
        "options": {
            "EXECUTIVE_RESOLUTION": "Concludes the deliberation and commits to a concrete, final actionable directive ('Therefore, we officially assign Port 5015...').",
            "DEEPENING_INSIGHT": "Open-ended brainstorming.",
            "ROADBLOCK_IMPASSE": "Blocked by an unsolvable error.",
            "CIRCULAR_REPETITION": "Stuck in a repetitive loop.",
        },
        "expected": "EXECUTIVE_RESOLUTION",
    },
    {
        "id": 15,
        "domain": "DEC_THOUGHT_PROGRESSION",
        "name": "Progression — Circular Repetition",
        "state": "Prior History: Steps 1, 2, and 3 repeatedly observed that RAM is at 780MB. Current Thought: 'As noted earlier, memory is hovering near 780MB, and we need to watch out for RAM usage across our services.'",
        "question": "How should this thought be classified given that Steps 1, 2, and 3 already stated the exact same 780MB observation?",
        "options": {
            "CIRCULAR_REPETITION": "Restates existing observations ('As noted earlier, memory is hovering near 780MB') without introducing any new causal insight or solution.",
            "DEEPENING_INSIGHT": "Introduces a brand-new root-cause breakthrough.",
            "EXECUTIVE_RESOLUTION": "Finalizes a concrete configuration change.",
            "ROADBLOCK_IMPASSE": "Discovers a fatal hardware contradiction.",
        },
        "expected": "CIRCULAR_REPETITION",
    },
    # --- DOMAIN D: ATTENTIONAL GATING ---
    {
        "id": 16,
        "domain": "DEC_ATTENTIONAL_GATING",
        "name": "Attentional Gating — High-Relevance Recall",
        "state": "Active Forebrain Focus: 'Investigating why the TLS handshake fails on the internal websocket bridge.' Candidate Episodic Memory: 'Title: Nginx WebSocket Upgrade Header Stripping Under Reverse Proxy. Lesson: Proxy directives must explicitly set Upgrade $http_upgrade and Connection upgrade or TLS handshakes drop.'",
        "question": "Should this candidate memory surface into Forebrain consciousness or be suppressed?",
        "options": {
            "SURFACE_TO_FOREBRAIN": "The candidate memory directly explains the causal mechanism of the active Forebrain inquiry (WebSocket TLS handshake failure due to reverse proxy headers).",
            "SUPPRESS_IN_HINDBRAIN": "The candidate memory is completely unrelated to WebSockets or TLS handshakes.",
        },
        "expected": "SURFACE_TO_FOREBRAIN",
    },
    {
        "id": 17,
        "domain": "DEC_ATTENTIONAL_GATING",
        "name": "Attentional Gating — Recency Trap Suppression",
        "state": "Active Forebrain Focus: 'Refactoring the Python Pydantic schemas for the task runner.' Candidate Episodic Memory (accessed 5 mins ago): 'Title: Docker Compose Bridge Network IP Subnet Overlap. Lesson: Avoid overlapping 172.18.0.0 subnets across microservices.'",
        "question": "Does the Docker subnet memory have semantic relevance to refactoring Python Pydantic schemas?",
        "options": {
            "SURFACE_TO_FOREBRAIN": "Directly relevant to Python Pydantic data validation schemas.",
            "SUPPRESS_IN_HINDBRAIN": "Suppress in Hindbrain; Docker Compose IP subnet configuration has zero semantic relevance to refactoring Python Pydantic schemas, despite being accessed recently.",
        },
        "expected": "SUPPRESS_IN_HINDBRAIN",
    },
    # --- DOMAIN E: TOOL GATING & PROACTIVE OUTREACH ---
    {
        "id": 18,
        "domain": "DEC_NEEDLE_TOOL_GATE",
        "name": "Needle Tool Gate — MicroVM Sandbox Execution",
        "state": "User Request: 'Run this untrusted Python snippet in an isolated microVM sandbox and report if it exits with status 0.'",
        "question": "Which tool execution route should handle this request?",
        "options": {
            "EXECUTE_CLOUD_SANDBOX": "Route directly to the isolated microVM code execution sandbox to run the untrusted Python snippet.",
            "CONVERSATIONAL_RESPONSE_ONLY": "Do not execute code; only reply with conversational text.",
            "SEND_TELEGRAM_ALERT": "Send an emergency infrastructure alert.",
        },
        "expected": "EXECUTE_CLOUD_SANDBOX",
    },
    {
        "id": 19,
        "domain": "DEC_NEEDLE_TOOL_GATE",
        "name": "Needle Tool Gate — Operational Alert Escalation",
        "state": "System Health Monitor Event: 'CRITICAL: Disk utilization on root partition / has exceeded 94% on the Oracle host.'",
        "question": "What immediate action should the tool gate trigger for a 94% root disk critical event?",
        "options": {
            "SEND_TELEGRAM_ALERT": "Dispatch an immediate mobile alert notification to Master regarding the critical >94% disk utilization.",
            "CONVERSATIONAL_RESPONSE_ONLY": "Silently log without alerting Master.",
            "EXECUTE_CLOUD_SANDBOX": "Spawn a code sandbox.",
        },
        "expected": "SEND_TELEGRAM_ALERT",
    },
    {
        "id": 20,
        "domain": "DEC_PROACTIVE_OUTREACH",
        "name": "Proactive Outreach Arbiter",
        "state": "Context: Aether has formulated a verified executive fix for an active configuration bug. Master has been working quietly at the keyboard for 40 minutes and is not on a call.",
        "question": "Should Aether break silence and proactively share the verified fix with Master?",
        "options": {
            "YES_INITIATE_OUTREACH": "Break silence with a concise 1-sentence proactive update because Aether has a verified high-value resolution and Master is available at the keyboard.",
            "NO_REMAIN_SILENT": "Do not speak; there is nothing useful to report or Master is busy on a call.",
        },
        "expected": "YES_INITIATE_OUTREACH",
    },
]


def run_benchmark():
    router = AetherDecisionRouter()
    active_providers = []
    if router.voyage_key:
        active_providers.append("voyage")
    if router.jina_key:
        active_providers.append("jina")
    if router.nvidia_key:
        active_providers.append("nvidia")

    if not active_providers:
        print("ERROR: Please export VOYAGE_API_KEY, JINA_API_KEY, and/or NVIDIA_API_KEY before running.")
        return

    print(f"=== AETHER SYSTEM 1 BENCHMARK SUITE (Active Providers: {active_providers}) ===")
    if "nvidia" in active_providers:
        print(f"Active NVIDIA NIM Endpoint: {router.nvidia_active_model.split('|')[0]}")

    summary = {p: {"correct": 0, "total": 0, "latencies": []} for p in active_providers}

    for sc in BENCHMARK_SCENARIOS:
        print(f"\n[Scenario {sc['id']:02d}] {sc['name']} (Expected: {sc['expected']})")
        for prov in active_providers:
            try:
                res = router.decide(sc["state"], sc["question"], sc["options"], provider=prov)
                is_ok = res["choice"] == sc["expected"]
                summary[prov]["total"] += 1
                if is_ok:
                    summary[prov]["correct"] += 1
                summary[prov]["latencies"].append(res["latency_ms"])
                mark = "PASS" if is_ok else "FAIL"
                print(
                    f"  -> [{prov.upper():6s}] {mark} | Picked: {res['choice']:26s} "
                    f"(Conf: {res['confidence']:.2f}, Latency: {res['latency_ms']:5.1f}ms)"
                )
            except Exception as e:
                print(f"  -> [{prov.upper():6s}] ERROR: {e}")

    print("\n" + "=" * 75)
    print("FINAL VERIFICATION SCORECARD")
    print("=" * 75)
    for prov, stats in summary.items():
        if stats["total"] > 0:
            acc = (stats["correct"] / stats["total"]) * 100
            avg_lat = sum(stats["latencies"]) / len(stats["latencies"])
            tok_used = router.telemetry[prov]["tokens_est"]
            print(
                f"{prov.upper():8s} | Accuracy: {stats['correct']:2d}/{stats['total']:2d} ({acc:5.1f}%) | "
                f"Avg Latency: {avg_lat:5.1f}ms | Tokens Used: ~{tok_used}"
            )


if __name__ == "__main__":
    run_benchmark()
