"""Tests for s2_atlas turn-path workhorse integration: async _delegate, <workhorse> cache/timeout, and prompt rules."""
import sys
from pathlib import Path
from types import SimpleNamespace

AETHER_DIR = Path(__file__).resolve().parent.parent
if str(AETHER_DIR) not in sys.path:
    sys.path.insert(0, str(AETHER_DIR))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from core.s1_reflex import System1Reflex
from core.s2_atlas import System2Atlas, WORKHORSE_ACTIVE_TIMEOUT_S, helper_claim
from explorer import briefing
from explorer.ledger import WAITING, GoalLedger
from explorer.society import SocietyClient, SocietyError
from test_explorer import WordEmbedder


class FakeClient:
    def __init__(self, active_tasks=None, active_error=None):
        self.active_tasks = active_tasks or []
        self.active_error = active_error
        self.active_calls = []
        self.submitted = []

    def submit(self, brief, kind="find_out", context=None):
        self.submitted.append({"brief": brief, "kind": kind})
        return "wh-1234567890ab"

    def active(self, timeout=None):
        self.active_calls.append(timeout)
        if self.active_error:
            raise SocietyError(self.active_error)
        return list(self.active_tasks)


def test_workhorse_phrase_triggers_delegate_intent_and_claim():
    r = System1Reflex()
    assert r.evaluate("hand this to your workhorse: check Jina limits", is_owner=True)["tool_intent"] == "DELEGATE_TASK"
    assert r.evaluate("can you have your workhorse check PyPI?", is_owner=True)["tool_intent"] == "DELEGATE_TASK"
    assert r.evaluate("are you only defending that because you now have a workhorse?", is_owner=True)["tool_intent"] != "DELEGATE_TASK"
    assert r.evaluate("do you have a helper?", is_owner=True)["tool_intent"] != "DELEGATE_TASK"
    assert helper_claim("I'm sending my workhorse to check that now.")


def test_delegate_includes_last_two_turns_and_runs_in_background(tmp_path, monkeypatch):
    client = FakeClient()
    monkeypatch.setattr(SocietyClient, "from_env", classmethod(lambda cls: client))
    monkeypatch.setattr("mind.embedder.get_embedder", lambda: WordEmbedder())
    monkeypatch.setattr("mind.service.enabled", lambda: False)
    seen_prompts = []

    def fake_brief(prompt):
        seen_prompts.append(prompt)
        return "I need you to benchmark Kokoro streaming latency."

    she = SimpleNamespace(goal_ledger=GoalLedger(str(tmp_path / "explorer.db")))
    history = [
        {"role": "user", "content": "We are tuning voice latency."},
        {"role": "assistant", "content": "Kokoro streaming might help."},
        {"role": "user", "content": "Ask your workhorse to benchmark it."},
    ]
    out = System2Atlas._delegate(she, "Ask your workhorse to benchmark it.", history=history, brief_llm=fake_brief)
    assert out["handed_to_helper"] is True and out["pending"] is True
    assert out["note"].startswith("Handing it to my workhorse now; nothing is known yet.")
    assert "not yet confirmed" in out["note"]
    she._delegate_thread.join(timeout=5)
    assert len(client.submitted) == 1 and client.submitted[0]["kind"] == "find_out"
    assert "Kokoro streaming might help." in seen_prompts[0]
    assert she.goal_ledger.goals((WAITING,))[0]["task_id"] == "wh-1234567890ab"


def test_workhorse_block_caches_15s_uses_half_second_timeout_and_hides_on_error(monkeypatch):
    tasks = [
        {"task_id": "wh-1", "kind": "find_out", "brief": "Check Jina search limits", "status": "WORKING",
         "progress": "testing search endpoint", "waiting_question": None},
        {"task_id": "wh-2", "kind": "build_tool", "brief": "Build PyPI checker", "status": "WAITING_ON_AETHER",
         "progress": "", "waiting_question": {"id": 9, "text": "Which index URL?"}},
    ]
    client = FakeClient(active_tasks=tasks)
    monkeypatch.setattr(SocietyClient, "from_env", classmethod(lambda cls: client))
    she = SimpleNamespace(_wh_cache={"at": 0.0, "tasks": []})

    xml1 = System2Atlas._workhorse_xml(she, now=100.0)
    xml2 = System2Atlas._workhorse_xml(she, now=110.0)   # inside 15 s cache
    xml3 = System2Atlas._workhorse_xml(she, now=116.0)   # past 15 s cache

    assert xml1 == xml2 == xml3
    assert len(client.active_calls) == 2
    assert all(t == WORKHORSE_ACTIVE_TIMEOUT_S for t in client.active_calls)
    assert "Your workhorse is working on:" in xml1
    assert "testing search endpoint" in xml1
    assert "waiting on you to answer: Which index URL?" in xml1

    # When unreachable, returns empty string and never raises.
    down = FakeClient(active_error="timed out")
    monkeypatch.setattr(SocietyClient, "from_env", classmethod(lambda cls: down))
    assert System2Atlas._workhorse_xml(she, now=200.0) == ""


def test_reply_prompt_forbids_stage_directions_and_stock_openers(tmp_path, monkeypatch):
    monkeypatch.setattr(SocietyClient, "from_env", classmethod(lambda cls: None))
    she = SimpleNamespace(
        goal_ledger=GoalLedger(str(tmp_path / "explorer.db")),
        _curiosity_xml=lambda: "",
        _think_it_over_line=lambda n: "",
        _workhorse_xml=lambda: "",
    )
    sp = System2Atlas._build_scratchpad(she, "tell me a joke", {}, "ACTIVE", [], {}, True)
    assert "stage directions" in sp and "smiles warmly" in sp
    assert "No stock openers" in sp and "Honestly," in sp
