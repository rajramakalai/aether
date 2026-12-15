"""A hand-off carries what the question grew from, with its link (audit 2026-12-11)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_explorer import NOW, world  # noqa: F401  (fixture)
from test_workhorse_explorer import FakeWorkhorseSociety, _make_explorer


def test_hand_off_attaches_the_item_and_link_it_grew_from(world, tmp_path, monkeypatch):
    cfg, emb, tree, led = world
    soc = FakeWorkhorseSociety()
    ex = _make_explorer(world, tmp_path, monkeypatch, [], soc)
    q0 = "What does the Godot release change for navigation?"
    root, _ = led.add(q0, emb.embed([q0])[0], 0.6, why="news from HN: Godot 4.4 (https://example.com/godot-4-4)",
                      source="Godot 4.4", now=NOW)
    q1 = "Does a braking agent stop on a whole physics tick?"
    child, _ = led.add(q1, emb.embed([q1])[0], 0.6, why="raised while thinking over", parent_id=root, now=NOW,
                       dedup_cosine=0.9999)
    assert ex.hand_off(child, q1, "test braking in Godot", NOW)
    assert soc.submitted[-1]["context"] == {"started_from": "Godot 4.4", "link": "https://example.com/godot-4-4",
                                            "first_question": q0}


def test_hand_off_from_her_own_thinking_attaches_nothing(world, tmp_path, monkeypatch):
    cfg, emb, tree, led = world
    soc = FakeWorkhorseSociety()
    ex = _make_explorer(world, tmp_path, monkeypatch, [], soc)
    q = "Which free OCR model reads Tamil best?"
    gid, _ = led.add(q, emb.embed([q])[0], 0.6, why="from my plan for: Grow what I can do", now=NOW)
    assert ex.hand_off(gid, q, "compare OCR models", NOW)
    assert soc.submitted[-1]["context"] is None
