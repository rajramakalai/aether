"""2026-12-11, owner: "if the user speaks in between let the backend workhorse wait for her to respond". While
Master is talking with her she tells her waiting workhorse to hold on, and answers once she is free."""
import sys
from pathlib import Path

AETHER_DIR = Path(__file__).resolve().parent.parent
if str(AETHER_DIR) not in sys.path:
    sys.path.insert(0, str(AETHER_DIR))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from explorer.workhorse_talk import WorkhorseTalk
from test_explorer import NOW, world  # noqa: F401  (fixture)
from test_workhorse_explorer import FakeWorkhorseSociety, _make_explorer


class HoldingSociety(FakeWorkhorseSociety):
    def __init__(self):
        super().__init__()
        self.holds = []

    def hold(self, task_id):
        self.holds.append(task_id)
        return True


def test_she_holds_her_workhorse_while_master_talks_and_answers_once_free(world):
    cfg, emb, tree, led = world
    soc = HoldingSociety()
    tid = soc.submit("Check the air tool")
    soc.active_tasks = [{"task_id": tid, "kind": "find_out", "brief": "Check the air tool",
                         "status": "WAITING_ON_AETHER", "waiting_question": {"id": 7, "text": "Which place?", "at": NOW}}]
    busy, calls = [True], []

    def llm(prompt):
        calls.append(prompt)
        return "Springfield, Chennai."

    talk = WorkhorseTalk(soc, tree, led, llm_text=llm, clock=lambda: NOW, master_busy=lambda: busy[0])
    assert talk.poll_once() == [] and talk.poll_once() == []
    assert soc.holds == [tid, tid] and calls == [] and soc.messages == []    # with Master: no answer, no try used
    busy[0] = False
    done = talk.poll_once()
    assert len(done) == 1 and soc.messages[0]["kind"] == "answer" and soc.messages[0]["reply_to"] == 7


def test_she_counts_as_talking_with_master_only_within_her_idle_minutes(world, tmp_path, monkeypatch):
    ex = _make_explorer(world, tmp_path, monkeypatch, [], FakeWorkhorseSociety())
    monkeypatch.setattr(ex, "master_last_seen", lambda: NOW - 60)
    assert ex.master_talking()
    monkeypatch.setattr(ex, "master_last_seen", lambda: NOW - ex.cfg.idle_minutes * 60 - 1)
    assert not ex.master_talking()
    monkeypatch.setattr(ex, "master_last_seen", lambda: None)
    assert not ex.master_talking()
