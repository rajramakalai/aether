import sys
from pathlib import Path

AETHER_DIR = Path(__file__).resolve().parent.parent
if str(AETHER_DIR) not in sys.path:
    sys.path.insert(0, str(AETHER_DIR))

from mind.service import MindService
from server import _keep_note


def _capture(content, title="DuckDNS cert"):
    return {"action": "PASSIVE_MEMORY_CAPTURE", "should_speak": False,
            "memo_data": {"title": title, "content": content}}


def test_note_goes_into_memory_and_comes_back(tmp_path):
    mind = MindService(str(tmp_path / "t.db"), llm=None)
    out = _keep_note(_capture("Renew the DuckDNS SSL certificate token before Friday"), mind)
    assert out["memo_saved"] and "memo_error" not in out
    assert any("DuckDNS SSL certificate" in e["text"] for e in mind.tree.episodes())
    back = mind.surface("when does the duckdns ssl certificate need renewing?")
    assert back["memories"], "the note should come back when the subject does"


def test_other_actions_and_empty_notes_are_left_alone(tmp_path):
    mind = MindService(str(tmp_path / "t.db"), llm=None)
    speak = {"action": "SPEAK", "memo_data": None}
    assert _keep_note(dict(speak), mind) == speak
    empty = _keep_note(_capture("   "), mind)
    assert "memo_saved" not in empty and "memo_error" not in empty
    assert mind.tree.episodes() == []


def test_failure_is_reported_not_hidden():
    class Broken:
        def record_episode(self, *a, **k):
            raise RuntimeError("disk full")
    out = _keep_note(_capture("Call the plumber"), Broken())
    assert "memo_saved" not in out and "disk full" in out["memo_error"]
