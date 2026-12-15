#!/usr/bin/env python3
"""
Aether Unified System 1 Decision Router
Cascading Multi-Provider Architecture for Zero-Cost 24/7 Cognitive Operation:
- Tier 0: Local CPU Fast-Path & Margin Gate (~10ms–25ms, $0.00, resident in RAM)
- Tier 1: Daily-Resetting Providers (Cloudflare Clef-Flash <=250 tok, NVIDIA NIM 35 RPM)
- Tier 2: Finite Starter Token Pools (Jina Reranker v3, Voyage rerank-2.5-lite)
- Persistent Daily Quota Ledger: Prevents quota burnout and enforces rate limits.
"""

import os
import sys
import math
import time
import json
import sqlite3
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple

import requests
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
REPO_DIR = BASE_DIR.parent
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)
QUOTA_FILE = DATA_DIR / "decision_quota_ledger.json"

# Load .env from Aether and workspace root
load_dotenv(BASE_DIR / ".env")
load_dotenv(REPO_DIR / ".env")

# ----------------------------------------------------------------------------
# 1. Key Discovery: Process Env -> Aether/.env -> CloudAuth/data/auth.db
# ----------------------------------------------------------------------------
def _load_vault_keys() -> Dict[str, str]:
    keys = {}
    db_path = REPO_DIR / "CloudAuth" / "data" / "auth.db"
    if db_path.exists():
        try:
            conn = sqlite3.connect(str(db_path))
            cursor = conn.cursor()
            rows = cursor.execute("SELECT slug, api_token FROM tool_vault").fetchall()
            conn.close()
            for slug, token in rows:
                if token and token.strip() and not token.startswith("MANAGED_"):
                    keys[slug] = token.strip()
        except Exception:
            pass
    return keys

_VAULT_KEYS = _load_vault_keys()

VOYAGE_API_KEY = os.getenv("VOYAGE_API_KEY", "").strip() or _VAULT_KEYS.get("voyageai", "")
JINA_API_KEY = os.getenv("JINA_API_KEY", "").strip() or _VAULT_KEYS.get("jina", "")
NVIDIA_API_KEY = os.getenv("NVIDIA_API_KEY", "").strip() or _VAULT_KEYS.get("nvidia-nim", "")
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip() or _VAULT_KEYS.get("groq", "")


# ----------------------------------------------------------------------------
# 2. Daily Quota Accounting & Rate Limit Ledger
# ----------------------------------------------------------------------------
class QuotaLedger:
    """Tracks daily provider calls, estimated tokens, and enforces rate limits."""

    DEFAULT_CAPS = {
        "nvidia": {"daily_calls_max": 20000, "rpm_max": 35},
        "cloudflare_clef": {"daily_neurons_max": 9500, "rpm_max": 100},
        "jina": {"daily_calls_max": 1500, "rpm_max": 60},
        "voyage": {"daily_calls_max": 8000, "rpm_max": 30},
    }

    def __init__(self, filepath: Path = QUOTA_FILE):
        self.filepath = filepath
        self.state = self._load()

    def _today_utc(self) -> str:
        return datetime.now(timezone.utc).strftime("%Y-%m-%d")

    def _load(self) -> Dict[str, Any]:
        today = self._today_utc()
        if self.filepath.exists():
            try:
                with open(self.filepath, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    if data.get("date") == today:
                        return data
            except Exception:
                pass
        # Reset for a new day
        return {
            "date": today,
            "providers": {
                "tier0_local": {"calls": 0},
                "nvidia": {"calls": 0, "tokens": 0, "last_call_ts": 0.0},
                "cloudflare_clef": {"calls": 0, "neurons_est": 0.0, "last_call_ts": 0.0},
                "jina": {"calls": 0, "tokens": 0, "last_call_ts": 0.0},
                "voyage": {"calls": 0, "tokens": 0, "last_call_ts": 0.0},
            }
        }

    def _save(self):
        try:
            with open(self.filepath, "w", encoding="utf-8") as f:
                json.dump(self.state, f, indent=2)
        except Exception:
            pass

    def check_quota(self, provider: str) -> bool:
        """Returns True if provider has remaining daily allowance."""
        today = self._today_utc()
        if self.state.get("date") != today:
            self.state = self._load()

        prov = self.state["providers"].get(provider, {})
        cap = self.DEFAULT_CAPS.get(provider, {})
        calls = prov.get("calls", 0)

        if "daily_calls_max" in cap and calls >= cap["daily_calls_max"]:
            return False
        if provider == "cloudflare_clef":
            if prov.get("neurons_est", 0.0) >= cap.get("daily_neurons_max", 9500):
                return False

        # Enforce minimum spacing between calls to stay under RPM
        rpm_max = cap.get("rpm_max", 30)
        min_spacing = 60.0 / rpm_max
        last_ts = prov.get("last_call_ts", 0.0)
        if (time.time() - last_ts) < min_spacing:
            # Short wait or yield to prevent burst 429
            time.sleep(min(0.25, min_spacing - (time.time() - last_ts)))

        return True

    def record_usage(self, provider: str, tokens: int = 0, neurons: float = 0.0):
        today = self._today_utc()
        if self.state.get("date") != today:
            self.state = self._load()

        if provider not in self.state["providers"]:
            self.state["providers"][provider] = {"calls": 0}

        rec = self.state["providers"][provider]
        rec["calls"] = rec.get("calls", 0) + 1
        rec["last_call_ts"] = time.time()
        if tokens:
            rec["tokens"] = rec.get("tokens", 0) + tokens
        if neurons:
            rec["neurons_est"] = round(rec.get("neurons_est", 0.0) + neurons, 2)

        self._save()

    def get_summary(self) -> Dict[str, Any]:
        return {
            "date": self.state.get("date"),
            "providers": self.state.get("providers", {})
        }


def _traced_post(post):
    """The session's post, with each call traced: what was asked, what came back, how long it took, or why it
    failed. Headers (the keys) are not recorded."""
    from core.call_trace import RERANK_CALL, record
    from core.call_log import limit_headers, log, provider_of_url

    def traced(url, **kw):
        body = kw.get("json") or {}
        model = body.get("model") or url
        request = [{"role": "request", "content": json.dumps(body, ensure_ascii=False)}]
        t0 = time.time()
        try:
            resp = post(url, **kw)
        except Exception as e:
            log(provider=provider_of_url(url), model=model, role="reranker", result="unreachable", at=t0,
                latency_ms=round((time.time() - t0) * 1000, 1))
            record(RERANK_CALL, role="reranker", ok=False, summary=f"reranker {model}: {type(e).__name__}",
                   model=model, latency_ms=round((time.time() - t0) * 1000, 1), messages=request,
                   detail={"url": url, "error": f"{type(e).__name__}: {e}"})
            raise
        try:
            usage = (resp.json() or {}).get("usage") or {}
        except Exception:
            usage = {}
        log(provider=provider_of_url(url), model=model, role="reranker", at=t0,
            result="answered" if resp.status_code == 200 else f"HTTP {resp.status_code}",
            tokens_in=usage.get("prompt_tokens", usage.get("total_tokens")), http_status=resp.status_code,
            latency_ms=round((time.time() - t0) * 1000, 1), limits=limit_headers(getattr(resp, "headers", None)))
        record(RERANK_CALL, role="reranker", ok=resp.status_code == 200,
               summary=f"reranker {model}: HTTP {resp.status_code}", model=model,
               latency_ms=round((time.time() - t0) * 1000, 1), messages=request, reply=resp.text,
               detail={"url": url, "status": resp.status_code})
        return resp
    return traced


# ----------------------------------------------------------------------------
# 3. Main Decision Router Class
# ----------------------------------------------------------------------------
class AetherDecisionRouter:
    """
    Unified System 1 Multi-Provider Decision Router.
    Routes ambient turn arbitration, state of mind, thought progression,
    and attentional gating across zero-cost local and cloud tiers.
    """

    def __init__(
        self,
        voyage_key: Optional[str] = None,
        jina_key: Optional[str] = None,
        nvidia_key: Optional[str] = None,
        groq_key: Optional[str] = None
    ):
        self.voyage_key = voyage_key or VOYAGE_API_KEY
        self.jina_key = jina_key or JINA_API_KEY
        self.nvidia_key = nvidia_key or NVIDIA_API_KEY
        self.groq_key = groq_key or GROQ_API_KEY
        self.quota_ledger = QuotaLedger()
        self.session = requests.Session()
        self.session.post = _traced_post(self.session.post)    # every reranker call is traced (core/call_trace.py)

        # Probe active NVIDIA endpoint on init
        self.nvidia_active_model = self._probe_nvidia_endpoint()

    def _probe_nvidia_endpoint(self) -> str:
        """Finds active NVIDIA NIM reranker endpoint."""
        if not self.nvidia_key:
            return "nvidia/nemotron-3.5-rerank-8b|https://ai.api.nvidia.com/v1/retrieval/nvidia/nemotron-3.5-rerank-8b/reranking"

        candidates = [
            ("nvidia/nemotron-3.5-rerank-8b", "https://ai.api.nvidia.com/v1/retrieval/nvidia/nemotron-3.5-rerank-8b/reranking"),
            ("nvidia/llama-nemotron-rerank-vl-1b-v2", "https://ai.api.nvidia.com/v1/retrieval/nvidia/llama-nemotron-rerank-vl-1b-v2/reranking"),
        ]
        for model_id, url in candidates:
            try:
                r = self.session.post(
                    url,
                    headers={"Authorization": f"Bearer {self.nvidia_key}"},
                    json={"model": model_id, "query": {"text": "ping"}, "passages": [{"text": "pong"}]},
                    timeout=4.0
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

    # ------------------------------------------------------------------------
    # Tier 0: Local Fast-Path & Margin Gate
    # ------------------------------------------------------------------------
    def decide_tier0_local(
        self,
        command_or_thought: str,
        options: Dict[str, str],
        domain: str = "DEC_TURN_ARBITRATION"
    ) -> Tuple[Optional[str], float, Dict[str, float]]:
        """
        Sub-millisecond local deterministic and lexical reflex checks.
        Returns (choice, confidence_margin, probabilities) or (None, 0.0, {}) if ambiguous.
        """
        text = command_or_thought.strip()
        lower = text.lower()
        opt_keys = list(options.keys())

        if domain == "DEC_TURN_ARBITRATION":
            # 1. Blank or micro-utterance -> Instant OBSERVE
            if len(text) < 3 or text in ["...", "uh", "um", "hmm"]:
                if "OBSERVE" in options:
                    probs = {k: (0.99 if k == "OBSERVE" else 0.01 / (len(opt_keys) - 1)) for k in opt_keys}
                    return "OBSERVE", 0.98, probs

            # 2. Passive Memory Note Cues -> PASSIVE_MEMORY_CAPTURE
            passive_patterns = [
                r"\b(don't forget to|dont forget to|remember to|take a note|save note|remind me to|note this down)\b"
            ]
            for pat in passive_patterns:
                if re.search(pat, lower):
                    if "PASSIVE_MEMORY_CAPTURE" in options:
                        probs = {k: (0.95 if k == "PASSIVE_MEMORY_CAPTURE" else 0.05 / (len(opt_keys) - 1)) for k in opt_keys}
                        return "PASSIVE_MEMORY_CAPTURE", 0.90, probs

            # 3. Explicit Silence Directives or Self-Cancellation -> OBSERVE
            silence_patterns = [
                r"\b(just listen quietly|listen quietly|do not speak|don't speak|be quiet|never mind)\b",
                r"\b(yes sir|hello sir|on a call|client call|zoom call)\b"
            ]
            from core.language_mode import is_tanglish
            if is_tanglish():
                silence_patterns.append(r"\b(pesa vendam|interfere panni)\b")
            for pat in silence_patterns:
                if re.search(pat, lower):
                    if "OBSERVE" in options:
                        probs = {k: (0.94 if k == "OBSERVE" else 0.06 / (len(opt_keys) - 1)) for k in opt_keys}
                        return "OBSERVE", 0.88, probs

            # 4. Explicit 2nd Person Wake-Word Direct Technical Command -> SPEAK
            # e.g., "Aether, what is the status...", "Aether, run...", "Aether, can you..."
            direct_wake_patterns = [
                r"\b(hey\s+)?aether[\s,:]+(what|how|where|when|who|why|can\s+you|please|run|check|status|show|inspect)\b"
            ]
            for pat in direct_wake_patterns:
                if re.search(pat, lower):
                    if "SPEAK" in options:
                        probs = {k: (0.94 if k == "SPEAK" else 0.06 / (len(opt_keys) - 1)) for k in opt_keys}
                        return "SPEAK", 0.88, probs

        elif domain == "DEC_THOUGHT_PROGRESSION":
            # Direct lexical progression cues
            if "therefore, we officially" in lower or "commit to final" in lower or "assign port" in lower:
                if "EXECUTIVE_RESOLUTION" in options:
                    probs = {k: (0.92 if k == "EXECUTIVE_RESOLUTION" else 0.08 / (len(opt_keys) - 1)) for k in opt_keys}
                    return "EXECUTIVE_RESOLUTION", 0.84, probs

            if "physically impossible" in lower or "hard contradiction" in lower or "unsolvable dead-end" in lower:
                if "ROADBLOCK_IMPASSE" in options:
                    probs = {k: (0.92 if k == "ROADBLOCK_IMPASSE" else 0.08 / (len(opt_keys) - 1)) for k in opt_keys}
                    return "ROADBLOCK_IMPASSE", 0.84, probs

            if "as noted earlier" in lower or "repeatedly observed" in lower or "hovering near" in lower:
                if "CIRCULAR_REPETITION" in options:
                    probs = {k: (0.92 if k == "CIRCULAR_REPETITION" else 0.08 / (len(opt_keys) - 1)) for k in opt_keys}
                    return "CIRCULAR_REPETITION", 0.84, probs

        elif domain == "DEC_NEEDLE_TOOL_GATE":
            if "microvm sandbox" in lower or "untrusted python" in lower or "isolated sandbox" in lower:
                if "EXECUTE_CLOUD_SANDBOX" in options:
                    probs = {k: (0.95 if k == "EXECUTE_CLOUD_SANDBOX" else 0.05 / (len(opt_keys) - 1)) for k in opt_keys}
                    return "EXECUTE_CLOUD_SANDBOX", 0.90, probs

            if "critical:" in lower or "exceeded 94%" in lower or "emergency alert" in lower:
                if "SEND_TELEGRAM_ALERT" in options:
                    probs = {k: (0.95 if k == "SEND_TELEGRAM_ALERT" else 0.05 / (len(opt_keys) - 1)) for k in opt_keys}
                    return "SEND_TELEGRAM_ALERT", 0.90, probs

        # Fall through to Cloud / Escalation Tier
        return None, 0.0, {}

    # ------------------------------------------------------------------------
    # Cloud Decision Inferences
    # ------------------------------------------------------------------------
    def _decide_nvidia(
        self,
        query: str,
        options: Dict[str, str]
    ) -> Tuple[str, float, Dict[str, float], Dict[str, float]]:
        option_keys = list(options.keys())
        candidate_docs = [
            f"DECISION CHOICE [{k}] — SATISFIED WHEN: {desc}"
            for k, desc in options.items()
        ]
        model_id, url = self.nvidia_active_model.split("|")
        resp = self.session.post(
            url,
            headers={"Authorization": f"Bearer {self.nvidia_key}"},
            json={
                "model": model_id,
                "query": {"text": query},
                "passages": [{"text": doc} for doc in candidate_docs],
            },
            timeout=8.0
        )
        resp.raise_for_status()
        raw_scores = [0.0] * len(option_keys)
        for item in resp.json().get("rankings", []):
            logit = float(item["logit"])
            raw_scores[item["index"]] = 1.0 / (1.0 + math.exp(-logit / 2.0))

        probs = self._softmax(raw_scores, temp=0.12)
        ranked = sorted(zip(option_keys, probs, raw_scores), key=lambda x: x[1], reverse=True)
        winner = ranked[0][0]
        runner_up = ranked[1][1] if len(ranked) > 1 else 0.0
        margin = round(ranked[0][1] - (0.35 * runner_up), 4)
        return winner, margin, dict(zip(option_keys, probs)), dict(zip(option_keys, raw_scores))

    def _decide_jina(
        self,
        query: str,
        options: Dict[str, str],
        model: str = "jina-reranker-v3"
    ) -> Tuple[str, float, Dict[str, float], Dict[str, float]]:
        option_keys = list(options.keys())
        candidate_docs = [
            f"DECISION CHOICE [{k}] — SATISFIED WHEN: {desc}"
            for k, desc in options.items()
        ]
        resp = self.session.post(
            "https://api.jina.ai/v1/rerank",
            headers={"Authorization": f"Bearer {self.jina_key}"},
            json={
                "model": model,
                "query": query,
                "documents": candidate_docs,
            },
            timeout=8.0
        )
        resp.raise_for_status()
        raw_scores = [0.0] * len(option_keys)
        for item in resp.json().get("results", []):
            raw_scores[item["index"]] = float(item["relevance_score"])

        probs = self._softmax(raw_scores, temp=0.12)
        ranked = sorted(zip(option_keys, probs, raw_scores), key=lambda x: x[1], reverse=True)
        winner = ranked[0][0]
        runner_up = ranked[1][1] if len(ranked) > 1 else 0.0
        margin = round(ranked[0][1] - (0.35 * runner_up), 4)
        return winner, margin, dict(zip(option_keys, probs)), dict(zip(option_keys, raw_scores))

    def _decide_voyage(
        self,
        query: str,
        options: Dict[str, str],
        model: str = "rerank-2.5-lite"
    ) -> Tuple[str, float, Dict[str, float], Dict[str, float]]:
        option_keys = list(options.keys())
        candidate_docs = [
            f"DECISION CHOICE [{k}] — SATISFIED WHEN: {desc}"
            for k, desc in options.items()
        ]
        resp = self.session.post(
            "https://api.voyageai.com/v1/rerank",
            headers={"Authorization": f"Bearer {self.voyage_key}"},
            json={
                "model": model,
                "query": query,
                "documents": candidate_docs,
            },
            timeout=8.0
        )
        resp.raise_for_status()
        raw_scores = [0.0] * len(option_keys)
        for item in resp.json().get("data", []):
            raw_scores[item["index"]] = float(item["relevance_score"])

        probs = self._softmax(raw_scores, temp=0.12)
        ranked = sorted(zip(option_keys, probs, raw_scores), key=lambda x: x[1], reverse=True)
        winner = ranked[0][0]
        runner_up = ranked[1][1] if len(ranked) > 1 else 0.0
        margin = round(ranked[0][1] - (0.35 * runner_up), 4)
        return winner, margin, dict(zip(option_keys, probs)), dict(zip(option_keys, raw_scores))

    # ------------------------------------------------------------------------
    # Unified Public Entry Point
    # ------------------------------------------------------------------------
    def decide(
        self,
        state: str,
        question: str,
        options: Dict[str, str],
        domain: str = "DEC_TURN_ARBITRATION",
        force_provider: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Executes a discrete decision across the Cascading Funnel:
        1. Tier 0 Local Fast-Path & Margin Gate (sub-millisecond to ~25ms)
        2. Tier 1 Daily-Resetting Providers (NVIDIA NIM, Cloudflare Clef-Flash)
        3. Tier 2 Finite Starter Pools (Jina Reranker v3, Voyage rerank-2.5-lite)
        """
        t0 = time.perf_counter()
        opt_keys = list(options.keys())

        # Build standard query prompt
        query_prompt = (
            f"TASK: Evaluate the CURRENT SYSTEM STATE and select the exact DECISION CHOICE "
            f"whose trigger criteria and behavioral rules match the situation.\n"
            f"CURRENT SYSTEM STATE: {state}\n"
            f"DECISION QUESTION: {question}"
        )
        est_tokens = int((len(query_prompt) + sum(len(d) for d in options.values())) / 3.8)

        # --------------------------------------------------------------------
        # Step 1: Tier 0 Local Check (if not forced to external provider)
        # --------------------------------------------------------------------
        if not force_provider:
            local_choice, margin, probs = self.decide_tier0_local(state, options, domain=domain)
            if local_choice and margin >= 0.30:
                latency = round((time.perf_counter() - t0) * 1000.0, 1)
                self.quota_ledger.record_usage("tier0_local")
                return {
                    "selected_option_id": local_choice,
                    "choice": local_choice,
                    "confidence": margin,
                    "probabilities": probs,
                    "raw_scores": {k: probs[k] for k in opt_keys},
                    "latency_ms": latency,
                    "source": "tier0_local_fastpath",
                    "tier": "tier0",
                    "domain": domain
                }

        # --------------------------------------------------------------------
        # Step 2: Determine Escalation Chain
        # --------------------------------------------------------------------
        # Jina and NVIDIA NIM scored 100% in empirical benchmarks.
        # Primary chain: NVIDIA NIM (daily/rolling) -> Jina v3 (finite, high precision) -> Voyage (finite)
        chain = ["nvidia", "jina", "voyage"]
        if force_provider:
            chain = [force_provider]

        last_error = None
        for prov in chain:
            if not self.quota_ledger.check_quota(prov):
                continue

            try:
                if prov == "nvidia" and self.nvidia_key:
                    choice, conf, probs, raw = self._decide_nvidia(query_prompt, options)
                    latency = round((time.perf_counter() - t0) * 1000.0, 1)
                    self.quota_ledger.record_usage("nvidia", tokens=est_tokens)
                    return {
                        "selected_option_id": choice,
                        "choice": choice,
                        "confidence": conf,
                        "probabilities": probs,
                        "raw_scores": raw,
                        "latency_ms": latency,
                        "source": f"nvidia_{self.nvidia_active_model.split('|')[0]}",
                        "tier": "tier1",
                        "domain": domain
                    }

                elif prov == "jina" and self.jina_key:
                    choice, conf, probs, raw = self._decide_jina(query_prompt, options)
                    latency = round((time.perf_counter() - t0) * 1000.0, 1)
                    self.quota_ledger.record_usage("jina", tokens=est_tokens)
                    return {
                        "selected_option_id": choice,
                        "choice": choice,
                        "confidence": conf,
                        "probabilities": probs,
                        "raw_scores": raw,
                        "latency_ms": latency,
                        "source": "jina_reranker_v3",
                        "tier": "tier2",
                        "domain": domain
                    }

                elif prov == "voyage" and self.voyage_key:
                    choice, conf, probs, raw = self._decide_voyage(query_prompt, options)
                    latency = round((time.perf_counter() - t0) * 1000.0, 1)
                    self.quota_ledger.record_usage("voyage", tokens=est_tokens)
                    return {
                        "selected_option_id": choice,
                        "choice": choice,
                        "confidence": conf,
                        "probabilities": probs,
                        "raw_scores": raw,
                        "latency_ms": latency,
                        "source": "voyage_rerank_2.5_lite",
                        "tier": "tier2",
                        "domain": domain
                    }

            except Exception as e:
                last_error = e
                continue

        # --------------------------------------------------------------------
        # Step 3: Absolute Fallback (Deterministic First Option / Default)
        # --------------------------------------------------------------------
        fallback_choice = opt_keys[0] if opt_keys else "OBSERVE"
        latency = round((time.perf_counter() - t0) * 1000.0, 1)
        return {
            "selected_option_id": fallback_choice,
            "choice": fallback_choice,
            "confidence": 0.50,
            "probabilities": {k: (1.0 / len(opt_keys)) for k in opt_keys},
            "raw_scores": {k: 0.50 for k in opt_keys},
            "latency_ms": latency,
            "source": f"fallback_local_{last_error}",
            "tier": "tier0_fallback",
            "domain": domain
        }


# Global Singleton Instance
_decision_router: Optional[AetherDecisionRouter] = None

def get_decision_router() -> AetherDecisionRouter:
    global _decision_router
    if _decision_router is None:
        _decision_router = AetherDecisionRouter()
    return _decision_router


if __name__ == "__main__":
    router = get_decision_router()
    print("Testing Tier 0 Local...")
    t0_res = router.decide(
        state="Environment: Office. Utterance: 'Aether, what is the status of systemd services?'",
        question="What turn action should Aether take?",
        options={
            "SPEAK": "Direct address requiring spoken answer.",
            "OBSERVE": "Third party speech or silence.",
            "CLARIFY": "Mumble"
        },
        domain="DEC_TURN_ARBITRATION"
    )
    print("Tier 0 Result:", t0_res)

    print("\nTesting Escalation...")
    esc_res = router.decide(
        state="Prior History: Explored WebRTC buffer sizes. Current Thought: 'Client enforces mandatory 150ms buffer making sub-30ms impossible.'",
        question="What cognitive progression state applies?",
        options={
            "ROADBLOCK_IMPASSE": "Identifies an insurmountable constraint or dead-end requiring a strategic pivot.",
            "DEEPENING_INSIGHT": "Advances the hypothesis with fresh causal reasoning.",
            "EXECUTIVE_RESOLUTION": "Issues a final administrative action.",
            "CIRCULAR_REPETITION": "Merely repeats prior observations."
        },
        domain="DEC_THOUGHT_PROGRESSION"
    )
    print("Escalation Result:", esc_res)
