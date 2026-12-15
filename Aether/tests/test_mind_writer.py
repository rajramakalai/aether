"""Memory writer tests with a stub LLM (deterministic) and a tiny fake embedder."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

AETHER_DIR = Path(__file__).resolve().parent.parent
if str(AETHER_DIR) not in sys.path:
    sys.path.insert(0, str(AETHER_DIR))

from mind.events import EventLog, EventStream, EventType, Origin
from mind.memory_tree import MemoryTree
from mind.writer import MemoryWriter


class FakeEmbedder:
    """Maps text to a vector by its words so similar texts are close and different ones are not."""
    embedder_id, dim = "fake-words", 16

    def embed(self, texts):
        out = []
        for t in texts:
            v = np.zeros(16, dtype=np.float32)
            for w in t.lower().split():
                v[abs(hash(w.strip(".,:'\"!?"))) % 16] += 1.0
            v += 0.01
            out.append(v / np.linalg.norm(v))
        return np.vstack(out)


def episode(tmp_path):
    log = EventLog(str(tmp_path / "e.db"))
    s = EventStream(log=log)
    s.add(EventType.USER_SPEECH, Origin.MASTER, "The websocket handshake keeps failing behind Nginx on port 8443.")
    s.add(EventType.SPEECH, Origin.FOREBRAIN, "Do not disable buffering; set the Upgrade and Connection headers.")
    s.add(EventType.USER_SPEECH, Origin.MASTER, "That worked. Remember that the staging host is named demo-ai-stage.")
    return log, log.recent(10)


GOOD = {"worth_keeping": True, "goal": "Fix the websocket handshake behind Nginx",
        "actions": [{"action": "Set Upgrade and Connection headers", "status": "SUCCESS",
                     "outcome": "Handshake works", "lesson": "Nginx strips hop-by-hop headers unless set"}],
        "lesson": "Set Upgrade and Connection explicitly for websockets",
        "quotes": ["staging host is named demo-ai-stage", "port 9999"]}   # the second quote is invented


def test_distilled_nodes_carry_provenance_and_only_real_quotes(tmp_path):
    log, events = episode(tmp_path)
    tree = MemoryTree(str(tmp_path / "t.db"), FakeEmbedder())
    w = MemoryWriter(tree, lambda p: json.dumps(GOOD))
    res = w.write(events, charge={"pride": 0.3})
    assert res.status == "written" and res.goal_id and len(res.node_ids) == 1
    goal = tree.get(res.goal_id)
    assert goal["source_ref"] == [e.id for e in events]
    assert goal["quotes"] == ["staging host is named demo-ai-stage"]          # the invented "port 9999" was dropped
    assert goal["lesson"] == "Set Upgrade and Connection explicitly for websockets"
    act = tree.get(res.node_ids[0])
    assert act["outcome_status"] == "SUCCESS" and act["source_ref"] == goal["source_ref"] and act["charge"] == {"pride": 0.3}


def test_not_worth_keeping_writes_nothing(tmp_path):
    log, events = episode(tmp_path)
    tree = MemoryTree(str(tmp_path / "t.db"), FakeEmbedder())
    res = MemoryWriter(tree, lambda p: '{"worth_keeping": false}').write(events, {})
    assert res.status == "skipped" and tree.count() == 0


@pytest.mark.parametrize("llm", [None, lambda p: "I cannot do that", lambda p: '{"worth_keeping": "maybe", "actions": 7}'])
def test_failure_to_distil_writes_nothing_and_says_so(tmp_path, llm):
    log, events = episode(tmp_path)
    tree = MemoryTree(str(tmp_path / "t.db"), FakeEmbedder())
    res = MemoryWriter(tree, llm).write(events, {})
    assert res.status == "failed" and tree.count() == 0


def test_revisiting_a_goal_keeps_all_sources_and_quotes(tmp_path):
    log, events = episode(tmp_path)
    tree = MemoryTree(str(tmp_path / "t.db"), FakeEmbedder())
    w = MemoryWriter(tree, lambda p: json.dumps(GOOD))
    first = w.write(events, {})
    s = EventStream(log=log)
    s.add(EventType.USER_SPEECH, Origin.MASTER, "Again the handshake fails; the staging host is named demo-ai-stage still.")
    later = log.recent(1)
    second = w.write(later, {})
    assert second.goal_id == first.goal_id                                   # potentiated, not cloned
    goal = tree.get(first.goal_id)
    assert set(e.id for e in events) <= set(goal["source_ref"]) and later[0].id in goal["source_ref"]
    assert goal["recall_count"] >= 1
