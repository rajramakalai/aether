import sys
from pathlib import Path

import pytest

AETHER_DIR = Path(__file__).resolve().parent.parent
if str(AETHER_DIR) not in sys.path:
    sys.path.insert(0, str(AETHER_DIR))

from mind.service import MindService

TEXT = "my websocket handshake keeps dropping behind nginx, should I disable proxy buffering?"


@pytest.fixture(scope="module")
def svc(tmp_path_factory):
    s = MindService(str(tmp_path_factory.mktemp("d") / "t.db"), llm=None)
    s.record_episode("Nginx drops the websocket upgrade handshake behind the reverse proxy", "Turned off proxy buffering",
                     "FAILURE", "Handshake still failed", "Buffering is unrelated to the hop-by-hop upgrade headers")
    s.record_episode("Nginx drops the websocket upgrade handshake behind the reverse proxy",
                     "Set Upgrade and Connection headers in the proxy", "SUCCESS", "Handshake works",
                     "Nginx strips hop-by-hop headers unless Upgrade and Connection are set explicitly")
    return s


def test_an_action_surfacing_with_its_goal_is_not_shown_twice(svc):
    out = svc.surface(TEXT)
    kinds = [svc.tree.get(m["memory_id"])["kind"] for m in out["memories"]]
    assert "goal" in kinds
    goal_ids = {m["memory_id"] for m in out["memories"] if svc.tree.get(m["memory_id"])["kind"] == "goal"}
    assert all(svc.tree.get(m["memory_id"])["parent_id"] not in goal_ids for m in out["memories"])
    assert "dead_end" in out["story_xml"]                       # the goal carries its story


def test_a_memory_already_in_mind_is_only_a_one_line_reminder(svc):
    out = svc.surface(TEXT + " again")
    assert 'still_in_mind="true"' in out["story_xml"]
    assert "dead_end" not in out["story_xml"]                   # not retold in full
