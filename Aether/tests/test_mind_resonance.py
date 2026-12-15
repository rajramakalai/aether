"""
Behavioural tests for the v2 hindbrain, using the real EmbeddingGemma 2 embedder.
Run with the Aether venv:  Aether/venv/Scripts/python.exe -m pytest tests/test_mind_resonance.py -q
"""
import sys
from pathlib import Path

import numpy as np
import pytest

AETHER_DIR = Path(__file__).resolve().parent.parent
if str(AETHER_DIR) not in sys.path:
    sys.path.insert(0, str(AETHER_DIR))

from core.endocrine_basin import EndocrineBasin
from mind.affect import BASELINE, charge_from
from mind.embedder import get_embedder
from mind.memory_tree import MemoryTree
from mind.resonance import Resonance


@pytest.fixture(scope="module")
def embedder():
    return get_embedder()


@pytest.fixture()
def tree(tmp_path, embedder):
    t = MemoryTree(str(tmp_path / "tree.db"), embedder)
    # Episode 1: a debugging story with a dead end, a fix, and a painful emotional tag.
    g, _ = t.add_goal("WebSocket handshake drops behind the Nginx reverse proxy",
                      charge={"friction": 0.4, "alarm": 0.2})
    t.add_action(g, "Turned off proxy buffering", "FAILURE",
                 "Handshake still failed",
                 "Buffering is unrelated to the HTTP upgrade hop-by-hop headers",
                 charge={"friction": 0.5, "contrition": 0.2})
    t.add_action(g, "Set Upgrade and Connection headers explicitly in the proxy block", "SUCCESS",
                 "Handshake succeeded", "Nginx strips hop-by-hop headers unless they are set explicitly",
                 charge={"pride": 0.3, "sooth": 0.4})
    t.resolve_goal(g, "Proxy must set Upgrade and Connection headers for websockets")
    # Unrelated episodes.
    g2, _ = t.add_goal("Kokoro voice sounds robotic at high speaking rate", charge={"curious": 0.1})
    t.add_action(g2, "Lowered speaking speed to 0.9", "SUCCESS", "Voice sounded natural", "Slow the rate")
    g3, _ = t.add_goal("Master was exhausted after a long week and wanted quiet", charge={"bonding": 0.3, "sadness": 0.1})
    return t


def make_resonance(tree):
    return Resonance(tree, EndocrineBasin())


def test_related_percept_surfaces_memory_and_unrelated_does_not(tree):
    r = make_resonance(tree)
    p = r.perceive("Nginx keeps dropping my websocket upgrade handshake")
    titles = [i.node["text"] for i in p.intrusions]
    assert any("WebSocket" in t or "Upgrade" in t or "proxy buffering" in t for t in titles), titles

    r2 = make_resonance(tree)
    quiet = r2.perceive("What is the capital of Australia?")
    assert quiet.intrusions == []


def test_surfaced_memory_colours_mood_without_any_text_analysis(tree):
    r = make_resonance(tree)
    before = dict(r.basin.chemicals)
    r.perceive("Nginx keeps dropping my websocket upgrade handshake")
    after = r.basin.chemicals
    assert after["friction"] > before["friction"]


def test_dead_end_is_recallable_under_its_goal(tree):
    r = make_resonance(tree)
    p = r.perceive("Should I disable proxy buffering to fix the websocket handshake?")
    goal = next(n for n in (i.node for i in p.intrusions) if n["kind"] == "goal" or n["parent_id"])
    root_id = goal["node_id"] if goal["kind"] == "goal" else goal["parent_id"]
    ends = tree.dead_ends_under(root_id)
    assert ends and "buffering" in ends[0]["text"].lower()


def test_recall_potentiates_instead_of_cloning(tree):
    before_count = tree.count()
    gid, created = tree.add_goal("WebSocket handshake drops behind the Nginx reverse proxy")
    assert created is False
    assert tree.count() == before_count
    assert tree.get(gid)["recall_count"] >= 1
    assert tree.get(gid)["mass"] > 1.0


def test_recall_reconsolidates_charge_toward_current_mood(tree):
    r = make_resonance(tree)
    p = r.perceive("Nginx websocket handshake problem again")
    node = p.intrusions[0].node
    fresh = tree.get(node["node_id"])
    assert fresh["recall_count"] >= 1
    assert fresh["charge"] != node["charge"] or not node["charge"]


def test_buffer_decays(tree):
    r = make_resonance(tree)
    r.perceive("Nginx keeps dropping my websocket upgrade handshake")
    assert r.active()
    for item in r._buffer.values():
        item["ts"] -= 600.0  # ten minutes later
    assert r.active() == []


def test_rejected_memories_leave_no_trace_not_even_emotion(tree):
    """The validator runs before anything is injected: a rejected memory must not colour the mood."""
    r = make_resonance(tree)
    before = dict(r.basin.chemicals)
    p = r.perceive("Nginx keeps dropping my websocket upgrade handshake", accept=lambda ints: [])
    assert p.intrusions == [] and r.active() == []
    assert r.basin.chemicals["friction"] == before["friction"]
    recalls_before = sum(n["recall_count"] for n in (tree.get(i) for i in tree._ids))
    assert recalls_before == 0

    r2 = make_resonance(tree)
    p2 = r2.perceive("Nginx keeps dropping my websocket upgrade handshake", accept=lambda ints: ints)
    assert p2.intrusions and r2.basin.chemicals["friction"] > before["friction"]


class _AxisEmbedder:
    """Vectors with chosen cosines to the query: {word: (cosine, own axis)}, so a test can set a match exactly."""
    embedder_id = "test:axes"

    def __init__(self, memories):
        self.memories = memories

    def embed(self, texts):
        out = []
        for text in texts:
            v = np.zeros(16, dtype=np.float32)
            word = next((w for w in self.memories if w in text), None)
            if word is None:
                v[0] = 1.0
            else:
                cos, axis = self.memories[word]
                v[0], v[axis] = cos, (1.0 - cos * cos) ** 0.5
            out.append(v)
        return np.vstack(out)


def _surfaced(tmp_path, memories, masses):
    t = MemoryTree(str(tmp_path / "axes.db"), _AxisEmbedder(memories))
    ids = {w: t.add_goal(w, mass=masses[w])[0] for w in memories}
    words = {v: k for k, v in ids.items()}
    return {words[i.node["node_id"]] for i in Resonance(t, EndocrineBasin()).perceive("the question").intrusions}


def test_heavy_memories_cannot_crowd_out_the_closest_match(tmp_path):
    memories = {"heavy1": (0.78, 1), "heavy2": (0.76, 2), "heavy3": (0.75, 3), "faded": (0.90, 4)}
    got = _surfaced(tmp_path, memories, {"heavy1": 3.0, "heavy2": 3.0, "heavy3": 3.0, "faded": 0.2})
    assert got == {"faded", "heavy1", "heavy2"}     # the weakest-scoring heavy one gives up its place


def test_the_reserved_place_changes_nothing_when_the_closest_match_already_ranks(tmp_path):
    memories = {"close": (0.90, 1), "next1": (0.85, 2), "next2": (0.80, 3), "far": (0.75, 4)}
    got = _surfaced(tmp_path, memories, {"close": 3.0, "next1": 1.0, "next2": 1.0, "far": 1.0})
    assert got == {"close", "next1", "next2"}
