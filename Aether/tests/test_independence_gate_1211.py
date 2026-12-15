"""Regression tests for 2026-12-11 Independence Gate (asking.py, ledger.py, explorer.py) & A1 dim=0 cache fix."""
import numpy as np
from explorer.asking import check_independence, to_raise, triage_for_master
from explorer.ledger import GoalLedger
from mind.appraiser import FastAppraiser


def test_independence_gate_classifies_own_code_sandbox_public_fetch_and_master_only(tmp_path):
    # Own code -> self_retired
    assert check_independence({
        "kind": "missing", "aspiration": "self",
        "text": "Deep semantic grep of mind/resonance.py to find _with_closest_match", "why": "understand my logic",
    })[0] == "self_retired"
    assert check_independence({
        "kind": "proposal", "aspiration": "self",
        "text": "Implement fatigue decay in _substep", "why": "recovery",
    })[0] == "self_retired"

    # Sandbox / workshop -> handled_self
    assert check_independence({
        "kind": "missing", "aspiration": "abilities",
        "text": "I need a safe, isolated code-execution ability with strict resource limits", "why": "testing",
    })[0] == "handled_self"
    assert check_independence({
        "kind": "missing", "aspiration": "family",
        "text": "Ability to execute TypeScript/Node code in a sandbox to run createUnifiedDiff", "why": "diff format",
    })[0] == "handled_self"

    # Public repo / specs -> hand_to_workhorse
    assert check_independence({
        "kind": "missing", "aspiration": "family",
        "text": "Cannot access NautilusTrader core Rust trait definitions", "why": "adapter",
    })[0] == "hand_to_workhorse"
    assert check_independence({
        "kind": "proposal", "aspiration": "family",
        "text": "Master could provide the specific NSE SPAN specification PDFs", "why": "delta field",
    })[0] == "hand_to_workhorse"

    # Genuine Master-only (money/broker, hardware/OS, credentials/accounts) -> None (keep for_master!)
    assert check_independence({
        "kind": "proposal", "aspiration": "family",
        "text": "Focus automated options execution on ExampleBroker broker with Kill Switch API", "why": "protect capital",
    }) is None
    assert check_independence({
        "kind": "proposal", "aspiration": "systems",
        "text": "Before treating survival-llm as offline fallback, confirm Linux support or budget disk for Windows/macOS host",
        "why": "OS targets",
    }) is None
    assert check_independence({
        "kind": "missing", "aspiration": "systems",
        "text": "I cannot sign up to a paid provider or create a new API key", "why": "needs account",
    }) is None


def test_triage_for_master_retires_self_handled_without_marking_master_rejected(tmp_path):
    led = GoalLedger(str(tmp_path / "exp.db"), "emb-1")
    now = 1_800_000_000.0
    plan = led.add_plan("abilities", "", "", now)
    m_code = led.add_move(plan, "self", "proposal", "Implement fatigue decay in step_time", "recovery", ["g1"], "for_master", None, now)
    m_sbx = led.add_move(plan, "abilities", "missing", "Need a Python sandbox to run untrusted snippets", "test", ["g2"], "for_master", None, now)
    m_keep = led.add_move(plan, "systems", "proposal", "Confirm hardware budget for Windows offline fallback host", "disk", ["g3"], "for_master", None, now)

    retired = triage_for_master(led, now=now)
    assert {r["move_id"] for r in retired} == {m_code, m_sbx}
    assert led.move(m_code)["status"] == "self_handled"
    assert led.move(m_sbx)["status"] == "self_handled"
    assert led.move(m_keep)["status"] == "for_master"
    # Live to_raise also never surfaces retired or self-solvable moves
    assert [m["move_id"] for m in to_raise(led, now=now, topic_text="general chat")] == [m_keep]


def test_a1_appraiser_loads_cached_npy_when_embedder_dim_starts_at_zero(tmp_path):
    class _LazyDimEmbedder:
        embedder_id = "lazy-emb-1"
        dim = 0  # mimics LocalGemmaEmbedder before SentenceTransformer loads!
        def __init__(self):
            self.calls = 0
        def embed(self, texts):
            self.calls += 1
            self.dim = 8
            out = []
            for t in texts:
                v = np.ones(8, dtype=np.float32) + (len(t) % 5)
                v /= np.linalg.norm(v)
                out.append(v)
            return np.stack(out)

    e1 = _LazyDimEmbedder()
    p1 = FastAppraiser(e1, cache_dir=tmp_path)._prototypes()
    assert e1.calls == 1

    # Fresh instance on restart: dim is 0 again before embed()! Must hit disk cache without calling embed()!
    e2 = _LazyDimEmbedder()
    assert e2.dim == 0
    p2 = FastAppraiser(e2, cache_dir=tmp_path)._prototypes()
    assert e2.calls == 0, "must load .npy cache even when embedder.dim starts at 0"
    assert np.allclose(p1, p2)
