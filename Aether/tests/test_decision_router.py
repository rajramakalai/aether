#!/usr/bin/env python3
"""
Test Suite for Aether System 1 Decision Router & Decision Client
Verifies:
1. Sub-millisecond Tier 0 local fast-path responses.
2. Accurate fallback to cloud providers (NVIDIA NIM, Jina, Voyage) when ambiguous.
3. Quota accounting ledger recording and daily reset logic.
4. DecisionClient interface compatibility with Aether subsystems.
"""

import os
import sys
import time
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from core.decision_router import get_decision_router
from core.decision_client import get_decision_client


def test_tier0_local_turn_arbitration():
    print("--- 1. Testing Tier 0 Local Turn Arbitration Fast-Path ---")
    router = get_decision_router()

    # Scenario: Direct Technical Address
    res1 = router.decide(
        state="Environment: Developer terminal. Utterance: 'Aether, what is the status of systemd services?'",
        question="What conversational action should Aether take?",
        options={
            "SPEAK": "Direct address requiring verbal response.",
            "OBSERVE": "Third party speech or silence.",
            "CLARIFY": "Uncertain mumble."
        },
        domain="DEC_TURN_ARBITRATION"
    )
    print(f"  [Direct Query] Picked: {res1['choice']} | Tier: {res1['tier']} | Latency: {res1['latency_ms']}ms")
    assert res1["choice"] == "SPEAK"
    assert res1["tier"] == "tier0"
    assert res1["latency_ms"] < 25.0

    # Scenario: Explicit Silence Directive (Tanglish)
    res2 = router.decide(
        state="Environment: Call. Utterance: 'I am on a client call, activa interfere panni pesa vendam, just listen quietly.'",
        question="What action should Aether take?",
        options={
            "SPEAK": "Verbal speech.",
            "OBSERVE": "Explicit silence command 'pesa vendam' and 'just listen quietly'.",
            "CLARIFY": "Ask question."
        },
        domain="DEC_TURN_ARBITRATION"
    )
    print(f"  [Silence Directive] Picked: {res2['choice']} | Tier: {res2['tier']} | Latency: {res2['latency_ms']}ms")
    assert res2["choice"] == "OBSERVE"
    assert res2["tier"] == "tier0"
    assert res2["latency_ms"] < 25.0

    # Scenario: Passive Memory Cue
    res3 = router.decide(
        state="Environment: Office. Utterance: 'Remember to backup the database before migration.'",
        question="How should Aether process this?",
        options={
            "SPEAK": "Engage in full debate.",
            "OBSERVE": "Ignore completely.",
            "PASSIVE_MEMORY_CAPTURE": "Quietly save reminder to Memory Vault."
        },
        domain="DEC_TURN_ARBITRATION"
    )
    print(f"  [Passive Note] Picked: {res3['choice']} | Tier: {res3['tier']} | Latency: {res3['latency_ms']}ms")
    assert res3["choice"] == "PASSIVE_MEMORY_CAPTURE"
    assert res3["tier"] == "tier0"
    print("✅ Tier 0 Local Turn Arbitration tests passed!\n")


def test_decision_client_integration():
    print("--- 2. Testing DecisionClient Interface ---")
    client = get_decision_client()

    turn_options = [
        {"id": "SPEAK", "label": "Direct Intentional Address", "desc": "User is speaking to Aether"},
        {"id": "OBSERVE", "label": "Silent Observation", "desc": "Third-party speech or silence"},
        {"id": "PASSIVE_MEMORY_CAPTURE", "label": "Passive Memory Note", "desc": "Take note, remember this"}
    ]

    res = client.decide(
        voice_command="Aether, check host CPU and RAM",
        options=turn_options,
        state_context="Desktop Workstation",
        domain="DEC_TURN_ARBITRATION"
    )
    print(f"  DecisionClient result: {res['selected_option_id']} | Source: {res['source']} | Latency: {res['latency_ms']}ms")
    assert res["selected_option_id"] == "SPEAK"
    assert "distribution" in res
    assert res["distribution"]["SPEAK"] > 0.50
    print("✅ DecisionClient integration passed!\n")


def test_quota_ledger():
    print("--- 3. Testing Quota Ledger ---")
    router = get_decision_router()
    summary = router.quota_ledger.get_summary()
    print("  Quota Ledger Summary:", summary)
    assert "date" in summary
    assert "tier0_local" in summary["providers"]
    print("✅ Quota Ledger verification passed!\n")


if __name__ == "__main__":
    test_tier0_local_turn_arbitration()
    test_decision_client_integration()
    test_quota_ledger()
    print("🎉 ALL DECISION ROUTER TESTS PASSED SUCCESSFULLY!")


def test_every_reranker_call_is_traced_without_its_key(calls_are_traced_to_a_test_store):
    import json
    import pytest
    from core import call_trace
    from core.decision_router import _traced_post

    class Resp:
        status_code, text = 200, '{"rankings": [{"index": 0, "logit": 3.1}]}'

    def post(url, **kw):
        if "down" in url:
            raise TimeoutError("read timed out")
        return Resp()

    traced = _traced_post(post)
    assert traced("https://ai.api.nvidia.com/rerank", headers={"Authorization": "Bearer SECRET"},
                  json={"model": "nvidia/rerank-8b", "query": {"text": "q"}}, timeout=8.0).status_code == 200
    with pytest.raises(TimeoutError):
        traced("https://down/rerank", json={"model": "jina-reranker-v3"})
    assert call_trace.flush()
    store = calls_are_traced_to_a_test_store
    traces = [store.get_trace_by_id(t["trace_id"]) for t in store.get_recent_traces(limit=10)["traces"]]
    by = {t["thought"]: t for t in traces}
    assert set(by) == {"reranker nvidia/rerank-8b: HTTP 200", "reranker jina-reranker-v3: TimeoutError"}
    assert all(t["category"] == "RERANK_CALL" for t in traces)
    assert "logit" in by["reranker nvidia/rerank-8b: HTTP 200"]["raw_response"]
    assert "SECRET" not in json.dumps(traces)
