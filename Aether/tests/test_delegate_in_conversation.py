"""When Master asks her to hand something to a helper, it is really handed over, or she hears why it was not."""
import sys
from pathlib import Path
from types import SimpleNamespace

AETHER_DIR = Path(__file__).resolve().parent.parent
if str(AETHER_DIR) not in sys.path:
    sys.path.insert(0, str(AETHER_DIR))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from core.s1_reflex import System1Reflex
from core.s2_atlas import System2Atlas, helper_claim
from explorer.ledger import WAITING, GoalLedger
from explorer.society import SocietyClient, SocietyError
from test_explorer import WordEmbedder

ASK = "Can you ask a helper to time Kokoro's first audio chunk with streaming on and off?"


class FakeSociety:
    def __init__(self, error=None):
        self.briefs, self.error = [], error

    def submit(self, brief):
        if self.error:
            raise SocietyError(self.error)
        self.briefs.append(brief)
        return "worker-9"


def _she(tmp_path):
    return SimpleNamespace(goal_ledger=GoalLedger(str(tmp_path / "explorer.db")))


def test_asking_for_a_helper_is_recognised_before_tool_words():
    assert System1Reflex().evaluate(ASK, is_owner=True)["tool_intent"] == "DELEGATE_TASK"
    assert System1Reflex().evaluate("hand this to a worker: check the GitHub repo", is_owner=True)["tool_intent"] == "DELEGATE_TASK"


def test_the_task_is_really_submitted_and_waits_on_her_question_list(tmp_path, monkeypatch):
    from explorer import briefing
    society = FakeSociety()
    monkeypatch.setattr(SocietyClient, "from_env", classmethod(lambda cls: society))
    monkeypatch.setattr("mind.embedder.get_embedder", lambda: WordEmbedder())
    monkeypatch.setattr("mind.service.enabled", lambda: False)
    monkeypatch.setattr(briefing, "_default_llm", lambda p: None)
    she = _she(tmp_path)
    out = System2Atlas._delegate(she, ASK)
    assert out["handed_to_helper"] and out["pending"] is True and "Handing it to my workhorse now" in out["note"]
    she._delegate_thread.join(timeout=5)
    assert len(society.briefs) == 1 and ASK in society.briefs[0]
    waiting = she.goal_ledger.goals((WAITING,))
    assert [(g["question"], g["task_id"]) for g in waiting] == [(ASK, "worker-9")]


def test_without_helpers_or_when_refused_she_is_told_so(tmp_path, monkeypatch):
    from explorer import briefing
    monkeypatch.setattr(SocietyClient, "from_env", classmethod(lambda cls: None))
    out = System2Atlas._delegate(_she(tmp_path), ASK)
    assert not out["handed_to_helper"] and "not set" in out["reason"]
    monkeypatch.setattr(SocietyClient, "from_env", classmethod(lambda cls: FakeSociety(error="HTTP 429 daily limit of 8 tasks reached")))
    monkeypatch.setattr("mind.embedder.get_embedder", lambda: WordEmbedder())
    monkeypatch.setattr("mind.service.enabled", lambda: False)
    monkeypatch.setattr(briefing, "_default_llm", lambda p: None)
    she = _she(tmp_path)
    out = System2Atlas._delegate(she, ASK)
    assert out["handed_to_helper"] and out["pending"] is True
    she._delegate_thread.join(timeout=5)
    assert she.goal_ledger.goals((WAITING,)) == []
    tries = [t for g in she.goal_ledger.goals(("open",)) for t in she.goal_ledger.tries_of(g["goal_id"])]
    assert tries and tries[0]["answered"] == 0 and "daily limit" in tries[0]["note"]


def _she_with_promise(tmp_path, monkeypatch, society):
    from explorer import briefing
    monkeypatch.setattr(SocietyClient, "from_env", classmethod(lambda cls: society))
    monkeypatch.setattr("mind.embedder.get_embedder", lambda: WordEmbedder())
    monkeypatch.setattr("mind.service.enabled", lambda: False)
    monkeypatch.setattr(briefing, "_default_llm", lambda p: None)
    she = SimpleNamespace(goal_ledger=GoalLedger(str(tmp_path / "explorer.db")))
    she._delegate = lambda text, history=None: System2Atlas._delegate(she, text, history=history)
    return she


HISTORY = [{"role": "user", "content": "How do I install the DeepSeek Super Agent?"},
           {"role": "assistant", "content": "Shall I check the exact repository link for you?"},
           {"role": "user", "content": "yes please"}]
CLAIM = "I’m dispatching a helper worker now to find the exact repository. I’ll come back to you the moment it reports."


def test_only_a_commitment_counts_as_a_claim():
    assert helper_claim(CLAIM)
    assert helper_claim("I'll ask a helper to check that.")
    assert helper_claim("Let me send a worker on it.")
    # Her fallback model's own wordings, replaying "yes please" on 2026-11-04
    assert helper_claim("Right— I'll have a helper worker check for the specific repository link now.")
    assert helper_claim("I'm sending a helper worker for the installation guide now.")
    assert helper_claim("It'll come back once the helper worker finds it.")
    assert not helper_claim("I have a helper worker I can ask.")
    for offer in ("Should I run a helper worker to find the installation guide?", "I can hand it to a helper.",
                  "I'll ask a helper if you want.", "Shall I ask a worker?", "A helper could read that page."):
        assert not helper_claim(offer), offer


def test_saying_a_helper_is_on_it_really_submits_the_task(tmp_path, monkeypatch):
    society = FakeSociety()
    she = _she_with_promise(tmp_path, monkeypatch, society)
    reply, data, badge = System2Atlas._keep_helper_promise(she, CLAIM, "yes please", HISTORY, {}, "")
    assert reply == CLAIM and data["pending"] is True and "Handing" in badge
    she._delegate_thread.join(timeout=5)
    assert len(society.briefs) == 1
    assert "How do I install the DeepSeek Super Agent?" in society.briefs[0]    # not "yes please"
    assert [g["task_id"] for g in she.goal_ledger.goals((WAITING,))] == ["worker-9"]


def test_when_it_cannot_be_handed_over_she_says_so_instead(tmp_path, monkeypatch):
    she = _she_with_promise(tmp_path, monkeypatch, None)
    reply, data, badge = System2Atlas._keep_helper_promise(she, CLAIM, "yes please", HISTORY, {}, "")
    assert "dispatching" not in reply and "not set" in reply
    assert data["handed_to_helper"] is False and "Could not" in badge


def test_a_task_already_handed_this_turn_is_not_sent_twice(tmp_path, monkeypatch):
    society = FakeSociety()
    she = _she_with_promise(tmp_path, monkeypatch, society)
    done = {"handed_to_helper": True, "task_id": "worker-1"}
    assert System2Atlas._keep_helper_promise(she, CLAIM, "ask a helper to do it", HISTORY, done, "b") == (CLAIM, done, "b")
    assert society.briefs == []


def test_talk_of_one_really_out_is_not_a_new_task(tmp_path, monkeypatch):
    society = FakeSociety()
    she = _she_with_promise(tmp_path, monkeypatch, society)
    System2Atlas._delegate(she, "How do I install the DeepSeek Super Agent?")
    she._delegate_thread.join(timeout=5)
    said = "I asked a helper earlier and it has not come back yet."
    assert System2Atlas._keep_helper_promise(she, said, "any news?", [], {}, "")[0] == said
    assert len(society.briefs) == 1
