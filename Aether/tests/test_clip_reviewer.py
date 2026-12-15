"""Read-only clip_reviewer tests: real MemoryTree surfacing, zero mutation, citation grounding."""
import hashlib
import re
import sys
from pathlib import Path

import numpy as np

AETHER_DIR = Path(__file__).resolve().parent.parent
if str(AETHER_DIR) not in sys.path:
    sys.path.insert(0, str(AETHER_DIR))

from core.clip_reviewer import review_clip
from mind.memory_tree import MemoryTree


class WordEmbedder:
    embedder_id = "test:words"
    dim = 512

    def embed(self, texts):
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for k, t in enumerate(texts):
            for w in re.findall(r"[a-z0-9]+", t.lower()):
                if len(w) > 2:
                    out[k, int(hashlib.md5(w.encode()).hexdigest(), 16) % self.dim] += 1.0
            n = np.linalg.norm(out[k])
            out[k] = out[k] / n if n else out[k]
        return out


class FakeMind:
    def __init__(self, tree, embedder):
        self.tree = tree
        self.embedder = embedder


def test_review_clip_surfaces_real_memories_is_read_only_and_grounds_citations(tmp_path):
    emb = WordEmbedder()
    tree = MemoryTree(str(tmp_path / "mind.db"), emb)
    g1, _ = tree.add_goal("Explore OpenUI Lang streaming components for Aether chat cards")
    tree.add_action(g1, "Checked OpenUI repo", "SUCCESS", "Found compact UI grammar", "OpenUI Lang streams interactive cards cleanly")
    tree.resolve_goal(g1, "OpenUI Lang streams interactive cards cleanly")

    g2, _ = tree.add_goal("Fix nginx timeout on WhatsAppBridge")
    tree.resolve_goal(g2, "Increase proxy_read_timeout")

    initial_count = tree.count()
    assert tree.get(g1)["recall_count"] == 0

    mind = FakeMind(tree, emb)
    captured = {}

    def fake_llm(messages, role="default"):
        captured["role"] = role
        captured["prompt"] = messages[1]["content"]
        return (
            {
                "aether_take": "Master, this extends our earlier OpenUI Lang exploration for Aether chat cards.",
                "connected_memories": [
                    "Explore OpenUI Lang streaming components for Aether chat cards",
                    "Fabricated memory that never existed",
                ],
                "title": "OpenUI Generative Cards",
                "category": "Generative UI",
                "priority": "HIGH",
                "concept_summary": "Streams interactive UI components directly from LLM tokens.",
                "experience_vibe": "Cards and charts appear live instead of plain markdown walls.",
                "problem_solved": "Static text bubbles.",
                "where_to_use": "Render Aether cockpit cards.",
                "target_projects": ["Aether", "Any Agent"],
                "remember_phrases": ["streaming ui cards in chat"],
                "tags": ["generative-ui", "aether"],
                "test_plan": ["Inspect OpenUI Lang", "Build Aether card", "Benchmark latency"],
            },
            {"model": "test:mock"},
        )

    res = review_clip(
        {
            "url": "https://github.com/thesysdev/openui",
            "page_title": "thesysdev/openui: OpenUI Lang streaming cards",
            "page_excerpt": "OpenUI Lang streams interactive components for Aether chat cards.",
            "categories": ["Generative UI", "Other"],
            "target_projects": ["Aether", "Any Agent", "Standalone"],
        },
        mind=mind,
        llm_json_fn=fake_llm,
    )

    assert res["ok"] is True
    assert captured["role"] == "default"
    assert "Explore OpenUI Lang streaming components for Aether chat cards" in captured["prompt"]
    # Fabricated citation must be stripped
    assert res["connected_memories"] == ["Explore OpenUI Lang streaming components for Aether chat cards"]
    assert res["draft"]["title"] == "OpenUI Generative Cards"
    # Strictly read-only on MemoryTree
    assert tree.count() == initial_count
    assert tree.get(g1)["recall_count"] == 0


def test_review_clip_reports_honest_failure_when_no_model_answers(tmp_path):
    emb = WordEmbedder()
    tree = MemoryTree(str(tmp_path / "mind.db"), emb)
    mind = FakeMind(tree, emb)

    res = review_clip(
        {"url": "https://example.com/x", "page_title": "Test Page"},
        mind=mind,
        llm_json_fn=lambda messages, role="default": (None, {"model": "offline"}),
    )
    assert res["ok"] is False
    assert "No model answered" in res["error"]
