import sys
from pathlib import Path

import pytest

AETHER_DIR = Path(__file__).resolve().parent.parent
if str(AETHER_DIR) not in sys.path:
    sys.path.insert(0, str(AETHER_DIR))

from mind.service import MindService


@pytest.fixture(scope="module")
def svc(tmp_path_factory):
    s = MindService(str(tmp_path_factory.mktemp("mind") / "t.db"), llm=None)
    s.record_episode("Nginx drops the websocket upgrade handshake", "Disabled proxy buffering", "FAILURE",
                     "Handshake still failed", "Buffering is unrelated to upgrade headers")
    s.record_episode("Nginx drops the websocket upgrade handshake", "Set Upgrade and Connection headers", "SUCCESS",
                     "Handshake works", "Proxy must set Upgrade and Connection headers explicitly")
    return s


def test_surface_returns_story_and_felt_state(svc):
    out = svc.surface("my websocket handshake keeps dropping behind nginx")
    assert out["memories"], "related memory should surface"
    assert "dead_end" in out["story_xml"] and "Upgrade" in out["story_xml"]
    assert out["felt"] and out["felt_xml"].startswith("<felt_state_of_mind>")


def test_unrelated_surfaces_nothing(svc):
    assert svc.surface("what time does the pharmacy close")["memories"] == []


def test_progress_flags_repetition_then_impasse(svc):
    t = "The proxy headers must be the cause."
    assert svc.progress("c1", t)["outcome"] == "DEEPENING_INSIGHT"
    assert svc.progress("c1", t)["outcome"] == "CIRCULAR_REPETITION"
    last = svc.progress("c1", t)
    assert last["outcome"] == "ROADBLOCK_IMPASSE" and last["is_impasse"]
    assert svc.progress("c2", t)["outcome"] == "DEEPENING_INSIGHT"  # separate chain unaffected


def test_snapshot_reports_chemistry_felt_state_and_iris(svc):
    snap = svc.snapshot()
    assert set(snap["chemicals"]) == set(snap["baseline"])
    assert snap["felt"] and 0.0 <= snap["iris"]["aperture"] <= 1.0
    assert snap["in_mind"] >= 0
