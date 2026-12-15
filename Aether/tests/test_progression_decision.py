import sys
import os
import time

# Ensure project root is in path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from core.decision_model import get_decision_model, DEFAULT_PROGRESSION_OPTIONS
from core.state_of_mind import get_state_of_mind_engine

def test_single_pass_decision_model():
    print("--- 1. Testing Single-Pass Decision Model ---")
    dm = get_decision_model()
    
    # Test Insight Step
    current_thought = "Analyzing the SQLite connection pool contention shows that unbounded WAL writers cause a 42ms fsync bottleneck."
    priors = [{"step": 1, "thought": "Observing database write lock pauses across microservices."}]
    ctx = {"topic": "SQLite Connection Pool Optimization", "stage": "CAUSAL_ANALYSIS", "dopamine": 0.90}
    
    res = dm.evaluate_cognitive_progression_and_state(
        current_thought=current_thought,
        prior_thoughts=priors,
        active_context=ctx
    )
    
    assert res is not None, "Result should not be None"
    assert "progression" in res, "Result must contain progression"
    assert "state_of_mind" in res, "Result must contain state_of_mind"
    assert "options" in res, "Result must contain options"
    assert "progression_options" in res["options"], "Options must contain progression_options"
    assert "state_options" in res["options"], "Options must contain state_options"
    
    prog = res["progression"]
    som = res["state_of_mind"]
    print(f"  [Insight] Engine: {res['engine']} | Model: {res['model']}")
    print(f"  [Insight] Progression Outcome: {prog['outcome']} (Confidence: {prog['confidence']}, ΔD: {prog['dopamine_delta']})")
    print(f"  [Insight] Selected State: {som['selected_state']} (Confidence: {som['confidence']})")
    assert prog["outcome"] in [o["key"] for o in DEFAULT_PROGRESSION_OPTIONS]
    assert prog["outcome"] == "DEEPENING_INSIGHT" or prog["outcome"] == "EXECUTIVE_RESOLUTION"
    # Which calm, focused state a live model picks varies by model; it must be one of the real states.
    from core.state_of_mind import CANONICAL_STATES
    assert som["selected_state"] in CANONICAL_STATES

    # Test Roadblock Impasse
    impasse_thought = "This approach hits an insurmountable cul-de-sac and dead-end because the hard kernel memory boundary prevents allocating another shared buffer."
    res_imp = dm.evaluate_cognitive_progression_and_state(
        current_thought=impasse_thought,
        prior_thoughts=priors,
        active_context=ctx
    )
    prog_imp = res_imp["progression"]
    som_imp = res_imp["state_of_mind"]
    print(f"  [Impasse] Progression Outcome: {prog_imp['outcome']} (ΔD: {prog_imp['dopamine_delta']}, is_impasse: {prog_imp['is_impasse']})")
    print(f"  [Impasse] Selected State: {som_imp['selected_state']}")
    assert prog_imp["outcome"] == "ROADBLOCK_IMPASSE"
    assert prog_imp["is_impasse"] is True
    assert prog_imp["dopamine_delta"] <= -0.35

    # Test Executive Resolution
    resolution_thought = "Therefore, we conclude this analysis with an actionable executive directive: enforce dynamic entry bumping offsets and proceed with disciplined execution."
    res_res = dm.evaluate_cognitive_progression_and_state(
        current_thought=resolution_thought,
        prior_thoughts=priors,
        active_context=ctx
    )
    prog_res = res_res["progression"]
    print(f"  [Resolution] Progression Outcome: {prog_res['outcome']} (is_completed: {prog_res['is_completed']}, is_impasse: {prog_res['is_impasse']})")
    assert prog_res["outcome"] == "EXECUTIVE_RESOLUTION"
    assert prog_res["is_completed"] is True
    assert prog_res["is_impasse"] is False

    print("✅ Single-Pass Decision Model passed all evaluations successfully!\n")

def test_state_of_mind_engine_integration():
    print("--- 2. Testing StateOfMindEngine Appraise Thought Progression & State ---")
    engine = get_state_of_mind_engine()
    
    current_thought = "Dissecting the AWS and Oracle Cloud ARM token pricing models reveals zero compute cost."
    priors = []
    ctx = {"topic": "FinOps Dynamic Multi-Model Token Routing", "stage": "OBSERVATION_SPARK", "dopamine": 0.94}
    curr_chems = {"curious": 0.6, "equanimity": 0.7, "friction": 0.1}
    
    distribution, chem_impulses, dec_call = engine.appraise_thought_progression_and_state(
        current_thought=current_thought,
        prior_thoughts=priors,
        active_context=ctx,
        current_chemicals=curr_chems
    )
    
    assert len(distribution) > 0, "Distribution must not be empty"
    assert "curious" in chem_impulses or "pride" in chem_impulses or "equanimity" in chem_impulses, "Must produce biological impulses"
    assert dec_call is not None, "Decision call must not be None"
    assert "progression" in dec_call, "Decision call must contain progression"
    assert "state_of_mind" in dec_call, "Decision call must contain state_of_mind"
    
    print(f"  Top State: {distribution[0]['name']} ({distribution[0]['percentage']}%)")
    print(f"  Chemical Impulses: {chem_impulses}")
    print(f"  Progression in Decision: {dec_call['progression']['outcome']}")
    print("✅ StateOfMindEngine integration passed successfully!\n")

if __name__ == "__main__":
    test_single_pass_decision_model()
    test_state_of_mind_engine_integration()
    print("🎉 ALL TESTS PASSED SUCCESSFULLY!")
