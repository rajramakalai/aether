"""A surfaced memory carries a rough, human sense of how long ago it happened, all the way into the reply prompt."""
import sqlite3
import sys
import time
from pathlib import Path

AETHER_DIR = Path(__file__).resolve().parent.parent
if str(AETHER_DIR) not in sys.path:
    sys.path.insert(0, str(AETHER_DIR))

from mind.events import EventStream, EventType, Origin
from mind.service import MindService
from mind.stream import rough_age

DAY = 86400.0
NOW = time.mktime((2026, 10, 29, 18, 0, 0, 0, 0, -1))


def test_recent_things_are_exact_and_old_ones_vague():
    assert rough_age(NOW - 3600, NOW) == "earlier today"
    assert rough_age(NOW - 1.2 * DAY, NOW) == "yesterday"
    assert rough_age(NOW - 4 * DAY, NOW) == "a few days ago"
    assert rough_age(NOW - 8 * DAY, NOW) == "last week"
    assert rough_age(NOW - 21 * DAY, NOW) == "about 3 weeks ago"
    assert rough_age(NOW - 35 * DAY, NOW) == "about a month ago, around September"
    assert rough_age(NOW - 160 * DAY, NOW) == "about 5 months ago, around May"
    assert rough_age(NOW - 410 * DAY, NOW) == "about a year ago"
    assert rough_age(NOW - 800 * DAY, NOW) == "about 2 years ago"
    assert rough_age(None, NOW) == ""


def test_the_experience_stream_shows_when_a_memory_is_from():
    s = EventStream()
    s.add(EventType.MEMORY, Origin.HINDBRAIN, "Climb the ghats in second gear", "n1", when="about 5 months ago")
    s.add(EventType.USER_SPEECH, Origin.MASTER, "planning a hill trip")
    xml = EventStream.render(s.recent())
    assert '<surfaced_memory origin="on_its_own" ref="n1" when="about 5 months ago">' in xml
    assert "<master_said origin=\"master\">planning a hill trip</master_said>" in xml


def test_a_surfaced_memory_knows_its_age(tmp_path):
    svc = MindService(str(tmp_path / "t.db"), llm=None)
    svc.record_episode("Nginx drops the websocket upgrade handshake", "Set Upgrade and Connection headers", "SUCCESS",
                       "Handshake works", "Proxy must set Upgrade and Connection headers explicitly")
    with sqlite3.connect(svc.tree.db_path) as c:
        c.execute("UPDATE nodes SET created_at = ?", (time.time() - 21 * DAY,))
    svc.tree._reload_index()
    out = svc.surface("my websocket handshake keeps dropping behind nginx")
    assert out["memories"] and out["memories"][0]["when"] == "about 3 weeks ago"
    assert 'when="about 3 weeks ago"' in out["story_xml"]
    assert "surfaced_memory" not in out["experience_xml"]     # shown once, in her story, not again in the stream
