"""Regression tests for 2026-12-11 audit fixes E3 (tools.py), E5 (ledger.py), and note containment dedup."""
import json
import numpy as np

from explorer import tools
from explorer.ledger import DORMANT, DONE, OPEN, GoalLedger
from mind.memory_tree import MemoryTree
from mind.notes import NoteBook, _near_duplicate_note


def test_e3_tool_rules_takes_persistence_and_failed_prefix_maps_to_false(tmp_path, monkeypatch):
    assert "plain-English" in tools.TOOL_RULES
    assert "FAILED:" in tools.TOOL_RULES

    # install() preserves `takes` in tool metadata JSON
    tools.install(
        {"name": "demo_quote", "what": "Fetch demo quote", "takes": "symbol like RELIANCE",
         "uses": [], "domains": ["example.com"], "runs_per_day": 10, "code": "def run(q, k): return 'ok'"},
        tools_dir=tmp_path,
    )
    meta = json.loads((tmp_path / "demo_quote.json").read_text(encoding="utf-8"))
    assert meta["takes"] == "symbol like RELIANCE"

    # sandbox_run maps stdout starting with "FAILED:" to ok=False
    class _FakeEx:
        error = None
        logs = type("L", (), {"stdout": ["FAILED: missing place name"]})()

    class _FakeSbx:
        def run_code(self, *a, **k):
            return _FakeEx()
        def kill(self):
            pass

    monkeypatch.setattr(tools, "vault_keys", lambda slugs: {"e2b": {"api_token": "tok"}})
    import sys, types
    fake_mod = types.SimpleNamespace(Sandbox=type("S", (), {"create": staticmethod(lambda **k: _FakeSbx())}))
    monkeypatch.setitem(sys.modules, "e2b_code_interpreter", fake_mod)
    ok, out = tools.sandbox_run("def run(q, k): return 'FAILED: missing place name'", "q", [])
    assert ok is False and "FAILED: missing place name" in out


def test_e5_ledger_nearest_and_add_dedup_beyond_1000_priority_window(tmp_path):
    led = GoalLedger(str(tmp_path / "exp.db"), "emb-1")
    rng = np.random.default_rng(7)
    base_v = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)

    # Create 1 low-priority dormant goal, then 1050 higher-priority filler dormant goals
    low_id, created = led.add("How does Firecrawl handle dynamic pages?", base_v, priority=0.2, status=DORMANT)
    assert created is True
    for i in range(1050):
        v = np.array([0.0, float(i % 7 + 1), float((i * 3) % 11 + 1), 1.0], dtype=np.float32)
        v /= np.linalg.norm(v)
        led.add(f"Filler goal number {i}", v, priority=2.0, status=DORMANT, dedup_cosine=0.9999)

    # Vector nearest MUST still find low_id even though >1000 higher-priority dormant goals exist
    hit = led.nearest(base_v, statuses=(OPEN, DORMANT))
    assert hit is not None and hit[0]["goal_id"] == low_id and hit[1] > 0.99

    # Adding exact duplicate or near-identical vector revives low_id instead of creating a duplicate
    dup_id, created2 = led.add("  how does firecrawl handle dynamic pages? ", np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32), priority=0.5)
    assert created2 is False and dup_id == low_id


def test_note_containment_dedup_catches_trailing_sentence_variant(tmp_path):
    assert _near_duplicate_note(
        "Does Master eat vegetarian food, or does he also eat meat?",
        "Does Master eat vegetarian food, or does he also eat meat? I'm asking so I can answer this task accurately.",
    )
    assert not _near_duplicate_note(
        "Which locality of Chennai does Master live in?",
        "Does Master eat vegetarian food, or does he also eat meat?",
    )


def test_e3_e4_e6_explorer_wait_priority_decay_url_guard_and_failure_notes(tmp_path):
    from explorer.config import ExplorerConfig
    from explorer.explorer import Explorer
    from types import SimpleNamespace

    class _Emb:
        embedder_id = "emb-1"
        dim = 4
        def embed(self, texts):
            return np.tile(np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32), (len(texts), 1))

    led = GoalLedger(str(tmp_path / "exp.db"), "emb-1")
    v = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    gid, _ = led.add("What is the latest status of X?", v, priority=2.0, now=1000.0)
    tid = led.record_try(gid, "tool:web_reader", "not a url", 1000.0)
    led.settle_try(tid, False, "Query must be a valid URL")

    captured_prompts = []
    def llm_wait(prompt):
        captured_prompts.append(prompt)
        return {"how": "wait", "with": "", "why": "not open"}

    exp = Explorer(
        cfg=ExplorerConfig(db_path=str(tmp_path / "exp.db")),
        embedder=_Emb(),
        tree=SimpleNamespace(recall=lambda *a, **k: [], similarities=lambda v: ([], np.array([], dtype=np.float32))),
        ledger=led,
        llm_json=llm_wait,
    )
    exp.tools_dir = tmp_path / "tools"
    exp.tools_dir.mkdir()

    # E6: choose_way prompt includes the previous try's failure note
    res = exp.follow_up(led.get(gid), [], now=1100.0)
    assert res["outcome"] == "left_for_later"
    assert captured_prompts and "Query must be a valid URL" in captured_prompts[0]
    # E4: priority halved on WAIT so backtrack stops looping
    g_after = led.get(gid)
    assert g_after["status"] == DORMANT and g_after["priority"] <= 1.01

    # E3: URL misuse guard catches prose & Google search URLs for web_reader without burning a try
    assert Explorer._bad_url_tool_arg("web_reader", "the URL of the original video") is True
    assert Explorer._bad_url_tool_arg("web_reader", "https://www.google.com/search?q=godot") is True
    assert Explorer._bad_url_tool_arg("web_reader", "https://docs.godotengine.org/en/stable/") is False
    assert Explorer._bad_url_tool_arg("nse_live_quote_lookup", "Nifty 50") is False
