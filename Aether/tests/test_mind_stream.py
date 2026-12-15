import sys
from pathlib import Path

import pytest

AETHER_DIR = Path(__file__).resolve().parent.parent
if str(AETHER_DIR) not in sys.path:
    sys.path.insert(0, str(AETHER_DIR))

from core.endocrine_basin import EndocrineBasin
from mind.embedder import get_embedder
from mind.memory_tree import MemoryTree
from mind.resonance import Resonance
from mind.stream import ThoughtStream


@pytest.fixture(scope="module")
def embedder():
    return get_embedder()


@pytest.fixture()
def stream_factory(tmp_path, embedder):
    def make(thinker):
        t = MemoryTree(str(tmp_path / "t.db"), embedder)
        g, _ = t.add_goal("WebSocket handshake drops behind the Nginx reverse proxy", charge={"friction": 0.4})
        t.add_action(g, "Set Upgrade and Connection headers in the proxy", "SUCCESS", "Handshake worked",
                     "Nginx strips hop-by-hop headers unless set", charge={"pride": 0.3})
        return ThoughtStream(Resonance(t, EndocrineBasin()), thinker)
    return make


def test_context_reaches_the_thinker_and_felt_state_shifts(stream_factory):
    seen = []
    def thinker(prompt):
        seen.append(prompt)
        return "The proxy probably strips the upgrade headers, so I should set them explicitly."
    s = stream_factory(thinker)
    step = s.step("Nginx keeps dropping my websocket handshake")
    assert '<surfaced_memory when="earlier today">' in seen[0] and "hop-by-hop" in seen[0]
    assert step.surfaced and step.progress == "DEEPENING"
    assert s.resonance.basin.chemicals["friction"] > 0.0


def test_repeating_thought_is_circular_and_stops_the_chain(stream_factory):
    s = stream_factory(lambda p: "I keep thinking the proxy headers are the problem.")
    steps = s.run("Nginx keeps dropping my websocket handshake", max_steps=6)
    assert steps[-1].progress == "CIRCULAR"
    assert len(steps) == 2
    assert steps[-1].dopamine < steps[0].dopamine


def test_varied_thoughts_deepen_until_max_steps(stream_factory):
    thoughts = iter([
        "Check whether the upstream block sets proxy_http_version 1.1.",
        "Then confirm TLS termination is not stripping the Connection header.",
        "Finally test with wscat from outside the VM to isolate the client.",
    ])
    s = stream_factory(lambda p: next(thoughts))
    steps = s.run("Nginx keeps dropping my websocket handshake", max_steps=3)
    assert [x.progress for x in steps] == ["DEEPENING"] * 3
