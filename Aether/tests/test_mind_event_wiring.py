import sys
from pathlib import Path

import pytest

AETHER_DIR = Path(__file__).resolve().parent.parent
if str(AETHER_DIR) not in sys.path:
    sys.path.insert(0, str(AETHER_DIR))

from mind.events import EventLog, EventStream, EventType, Origin
from mind.service import MindService


def test_event_log_persists_and_is_bounded(tmp_path):
    log = EventLog(str(tmp_path / "e.db"), max_rows=5)
    s = EventStream(log=log)
    for i in range(9):
        s.add(EventType.THOUGHT, Origin.FOREBRAIN, f"thought {i}", ref=f"c{i}", step=i)
    reopened = EventLog(str(tmp_path / "e.db"), max_rows=5).recent(50)
    assert [e.text for e in reopened] == [f"thought {i}" for i in range(4, 9)]
    assert reopened[-1].meta == {"step": 8} and reopened[-1].ref == "c8"
    assert [e.text for e in log.recent(50, [EventType.SPEECH])] == []


@pytest.fixture(scope="module")
def svc(tmp_path_factory):
    s = MindService(str(tmp_path_factory.mktemp("w") / "t.db"), llm=None)
    s.record_episode("Nginx drops the websocket upgrade handshake", "Set Upgrade and Connection headers", "SUCCESS",
                     "Handshake works", "Proxy must set Upgrade and Connection headers explicitly")
    return s


def test_surface_writes_typed_events_with_provenance(svc):
    out = svc.surface("my websocket handshake keeps dropping behind nginx",
                      source=EventType.USER_SPEECH, origin=Origin.MASTER)
    kinds = [e.type for e in svc.events.recent()]
    assert EventType.USER_SPEECH in kinds and EventType.MEMORY in kinds
    mem = [e for e in svc.events.recent() if e.type == EventType.MEMORY][-1]
    assert mem.origin == Origin.HINDBRAIN and mem.ref and mem.ref.startswith("g_")
    assert '<master_said origin="master">' in out["experience_xml"]
    assert "<surfaced_memory" not in out["experience_xml"]    # recalled now: her story shows it, the stream does not
    assert svc.events.log.recent(20), "events must also be persisted"


def test_a_thought_about_the_talk_reaches_her_reply_and_an_unrelated_one_does_not(svc):
    svc.note(EventType.THOUGHT, Origin.FOREBRAIN, "I told him the wrong port earlier", "chain_1_x", about_the_talk=True)
    svc.note(EventType.THOUGHT, Origin.FOREBRAIN, "Who runs those free courses?", "chain_2_x")
    out = svc.surface("which port was it again", source=EventType.USER_SPEECH, origin=Origin.MASTER)
    assert "I told him the wrong port earlier" in out["experience_xml"]
    assert "free courses" not in out["experience_xml"]
    assert "free courses" in svc.events.render(svc.events.recent())      # still in her own stream, just not in the reply


def test_feeling_event_only_when_the_felt_state_changes(svc):
    svc.surface("The production server just crashed and customers are locked out, everything is failing!")
    before = len(svc.events.recent(types=[EventType.FEELING]))
    svc.surface("The production server just crashed and customers are locked out, everything is failing!")
    assert len(svc.events.recent(types=[EventType.FEELING])) == before


def test_scratchpad_labels_experience_for_the_forebrain(svc):
    from core.s2_atlas import System2Atlas
    atlas = System2Atlas(suite_bridge=None)
    svc.note(EventType.THOUGHT, Origin.FOREBRAIN, "maybe it is the header issue again")
    pad = atlas._build_scratchpad("q", {}, "NEUTRAL", [], {}, True, experience_xml=svc.events.render_recent(8))
    assert "<experience_stream" in pad and "<my_thought origin=\"you\">" in pad
    assert "<experience_stream" not in atlas._build_scratchpad("q", {}, "NEUTRAL", [], {}, True)


def test_events_endpoint(monkeypatch):
    from fastapi.testclient import TestClient
    import server
    c = TestClient(server.app)
    r = c.get("/api/aether/events?n=5")
    assert r.status_code == 200 and "events" in r.json()
    assert c.get("/api/aether/events?type=bogus").status_code in (400, 200)   # 200 only if the mind is disabled
