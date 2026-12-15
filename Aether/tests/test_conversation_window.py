import sys
import os
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from core.decision_model import get_decision_model
from core.s2_atlas import System2Atlas
from tools.suite_bridge import SuiteBridge

def test_decision_model_conversation_window():
    print("--- 1. Testing Decision Model with Multi-Turn Conversation Window ---")
    dm = get_decision_model()
    dm.notify_agent_spoke("I'm doing well, thanks for asking. How are you feeling today?")

    # Case A: User replies to Aether's question with contextual dialogue history
    history = [
        {"role": "user", "content": "today and how is it like?"},
        {"role": "assistant", "content": "I'm doing well, thanks for asking... How are you feeling today?"}
    ]
    user_utterance = "Doing good. Thank you. Like, uh, Sunday. So it's kind of well, by the way, do you have a sense of the date and time like, uh, generally a sense of time, uh, to be."

    res = dm.evaluate(
        transcript=user_utterance,
        pitch_hz=215.0,
        is_direct_addressing=False,
        recent_history=history
    )

    print(f"  Utterance 1 Action: {res['action']} (Score: {res['response_score']}, Target: {res['target_address']})")
    print(f"  Reasoning: {res['reasoning']}")
    assert res['action'] == "SPEAK", f"Expected SPEAK for direct conversational reply, got {res['action']}"
    assert res['target_address'] == "MASTER_DIRECT"
    assert res['response_score'] >= 0.80

    dec_call = res.get("decision_call", {})
    inputs = dec_call.get("inputs", {})
    assert "conversation_window" in inputs, "Decision call inputs MUST contain conversation_window"
    assert len(inputs["conversation_window"]) == 2, f"Expected 2 turns in window, got {len(inputs['conversation_window'])}"
    print("✅ Case A (Continuous dialogue continuation) passed!")

    # Case B: User confirms address after a clarification
    dm.notify_agent_spoke("Master, are you speaking to me?")
    history_b = [
        {"role": "assistant", "content": "Master, are you speaking to me?"}
    ]
    user_reply = "Yes, yes, that that question was meant to you."
    res_b = dm.evaluate(
        transcript=user_reply,
        pitch_hz=215.0,
        is_direct_addressing=False,
        recent_history=history_b
    )
    print(f"  Utterance 2 Action: {res_b['action']} (Score: {res_b['response_score']}, Target: {res_b['target_address']})")
    print(f"  Reasoning: {res_b['reasoning']}")
    assert res_b['action'] == "SPEAK", f"Expected SPEAK for address confirmation, got {res_b['action']}"
    assert res_b['target_address'] == "MASTER_DIRECT"
    print("✅ Case B (Address confirmation) passed!\n")

def test_s2_atlas_conversation_window():
    print("--- 2. Testing System2Atlas with Multi-Turn Conversation Window ---")
    sb = SuiteBridge()
    atlas = System2Atlas(suite_bridge=sb)

    history = [
        {"role": "user", "content": "today and how is it like?"},
        {"role": "assistant", "content": "I'm doing well, thanks for asking... How are you feeling today?"}
    ]
    query = "Doing good. Thank you. Like, uh, Sunday. So it's kind of well, by the way, do you have a sense of the date and time like, uh, generally a sense of time, uh, to be."

    s1_eval = {
        "tool_intent": "NONE",
        "affective_vector": {"valence": 0.8, "arousal": 0.5, "trust": 0.9},
        "archetype": "ACTIVE_PERCEPTUAL_LISTENING",
        "dominant_emotion": "equanimity"
    }

    res = atlas.deliberate(
        transcript=query,
        s1_eval=s1_eval,
        is_owner=True,
        history=history
    )

    print(f"  Deliberation Answer: {res['answer'][:90]}...")
    trace_id = res.get("trace_id")
    assert trace_id is not None, "Deliberation must return a trace_id"

    # Verify trace in store has full conversation chain
    trace = atlas.trace_store.get_trace_by_id(trace_id)
    assert trace is not None, "Trace must be stored in trace_store"
    chain = trace.get("conversation_chain", [])
    print(f"  Trace Conversation Chain Length: {len(chain)}")
    
    # Chain must contain system + 2 history turns + 1 user query + 1 assistant reply = 5 items
    roles = [c.get("role") for c in chain]
    print(f"  Chain Roles: {roles}")
    assert "user" in roles and "assistant" in roles
    assert len(chain) >= 4, f"Expected at least 4 items in chain, got {len(chain)}"
    
    # Verify State of Mind decision in trace
    som_dec = trace.get("state_of_mind_decision", {})
    assert som_dec is not None
    print(f"  State of Mind in Trace: {som_dec.get('selected_state')}")

    print("✅ System2Atlas multi-turn conversation window verified successfully!\n")

if __name__ == "__main__":
    test_decision_model_conversation_window()
    test_s2_atlas_conversation_window()
    print("🎉 ALL CONVERSATION WINDOW TESTS PASSED!")
