"""Tests for S3 Memory Audience: heard_from migration, filtered recall/held, scoped dedup, episode splits."""
import json
import sqlite3
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from core.decision_model import CognitiveDecisionModel
from mind.composure import Composure
from mind.events import EventType, Origin
from mind.memory_tree import MemoryTree
from mind.resonance import Resonance
from mind.service import MindService


class FakeEmbedder:
    embedder_id = "fake-audience-v1"
    dim = 16

    def embed(self, texts):
        vecs = []
        for t in texts:
            v = np.zeros(self.dim, dtype=np.float32)
            low = (t or "").lower()
            if "chennai" in low or "trip" in low:
                v[0] = 1.0
            elif "biryani" in low or "food" in low:
                v[1] = 1.0
            elif "database" in low or "oracle" in low:
                v[2] = 1.0
            else:
                h = abs(hash(low)) % (self.dim - 3) + 3
                v[h] = 1.0
            n = float(np.linalg.norm(v))
            vecs.append(v / n if n else v)
        return np.vstack(vecs)


def test_old_db_migration_adds_heard_from(tmp_path):
    db = tmp_path / "legacy_tree.db"
    emb = FakeEmbedder()
    vec = emb.embed(["goal: legacy owner memory"])[0].astype(np.float32).tobytes()
    with sqlite3.connect(db) as c:
        c.execute(
            """CREATE TABLE nodes (
                node_id TEXT PRIMARY KEY,
                parent_id TEXT,
                caused_by TEXT,
                kind TEXT NOT NULL,
                text TEXT NOT NULL,
                outcome_status TEXT,
                outcome_text TEXT,
                lesson TEXT,
                embedding BLOB NOT NULL,
                embedder_id TEXT NOT NULL,
                charge TEXT NOT NULL,
                mass REAL NOT NULL DEFAULT 1.0,
                recall_count INTEGER NOT NULL DEFAULT 0,
                created_at REAL NOT NULL,
                last_recalled_at REAL
            )"""
        )
        c.execute(
            "INSERT INTO nodes (node_id, kind, text, embedding, embedder_id, charge, created_at) "
            "VALUES (?,?,?,?,?,?,?)",
            ("g_legacy0001", "goal", "legacy owner memory", vec, emb.embedder_id, "{}", time.time()),
        )
    tree = MemoryTree(str(db), emb)
    node = tree.get("g_legacy0001")
    assert node is not None
    assert "heard_from" in node
    assert node["heard_from"] is None


def test_perceive_filters_by_allow_and_charges_only_allowed(tmp_path):
    emb = FakeEmbedder()
    tree = MemoryTree(str(tmp_path / "tree.db"), emb)
    now = [1000.0]
    basin = Composure(clock=lambda: now[0], wall=lambda: now[0])
    res = Resonance(tree, basin, floor=0.3)

    gid_owner, _ = tree.add_goal("Chennai trip with Raj", charge={"anger": 0.6}, heard_from=None)
    gid_guest, _ = tree.add_goal("Chennai trip with Maya", charge={"bonding": 0.5}, heard_from="g:1")

    base_anger = basin.chemicals_for("g:1")["anger"]
    p_guest = res.perceive(
        "tell me about our Chennai trip",
        allow=lambda n: n.get("heard_from") == "g:1",
        person="g:1",
    )
    surfaced_ids = {i.node["node_id"] for i in p_guest.intrusions}
    assert surfaced_ids == {gid_guest}
    assert gid_owner not in surfaced_ids
    # Owner's anger must NOT enter inner or g:1's view.
    assert basin.chemicals["anger"] == pytest.approx(base_anger, abs=1e-6)
    assert basin.chemicals_for("g:1")["bonding"] > basin.common.chemicals["bonding"]

    # Master (allow=None) sees both nodes, as today.
    res2 = Resonance(tree, Composure(clock=lambda: now[0], wall=lambda: now[0]), floor=0.3)
    p_master = res2.perceive("tell me about our Chennai trip", allow=None, person="master")
    assert {i.node["node_id"] for i in p_master.intrusions} == {gid_owner, gid_guest}


def test_held_memories_isolated_between_owner_and_guest(tmp_path, monkeypatch):
    emb = FakeEmbedder()
    monkeypatch.setattr("mind.service.get_embedder", lambda: emb)
    svc = MindService(db_path=str(tmp_path / "mind.db"), llm=None)
    gid_owner, _ = svc.tree.add_goal("Oracle database backup", heard_from=None)
    gid_guest, _ = svc.tree.add_goal("Chennai trip itinerary", heard_from="g:1")

    # Owner recalls Oracle memory -> goes into master held list.
    out_m = svc.surface("check the Oracle database", source=EventType.USER_SPEECH, person="master")
    assert any(m["memory_id"] == gid_owner for m in out_m["memories"])
    assert gid_owner in svc._held

    # Guest turn must NOT receive owner's held memories.
    out_g = svc.surface("what else should I know about biryani?", source=EventType.USER_SPEECH, person="g:1", speaker="Maya")
    assert all(m["memory_id"] != gid_owner for m in out_g["memories"])
    assert all(m["memory_id"] != gid_owner for m in out_g["held"])
    assert out_g["today"] == []
    # Master's held list remains intact.
    assert gid_owner in svc._held
    assert gid_guest not in svc._held


def test_add_goal_dedup_scoped_by_heard_from(tmp_path):
    emb = FakeEmbedder()
    tree = MemoryTree(str(tmp_path / "tree.db"), emb)

    g_master, c1 = tree.add_goal("plan a Chennai trip", heard_from=None)
    g_guest, c2 = tree.add_goal("plan a Chennai trip", heard_from="g:1")
    g_guest_again, c3 = tree.add_goal("plan a Chennai trip", heard_from="g:1")
    g_master_again, c4 = tree.add_goal("plan a Chennai trip", heard_from="master")

    assert c1 is True
    assert c2 is True
    assert g_master != g_guest
    assert c3 is False and g_guest_again == g_guest
    assert c4 is False and g_master_again == g_master
    assert tree.get(g_master)["heard_from"] is None
    assert tree.get(g_guest)["heard_from"] == "g:1"


def test_consolidate_pending_splits_on_person_change(tmp_path, monkeypatch):
    emb = FakeEmbedder()
    monkeypatch.setattr("mind.service.get_embedder", lambda: emb)

    def fake_distill(prompt):
        if "Maya" in prompt or "biryani" in prompt:
            return json.dumps({
                "worth_keeping": True,
                "goal": "Maya asked about veg biryani spots",
                "actions": [{"action": "suggested options", "status": "SUCCESS", "outcome": "liked", "lesson": "loves biryani"}],
                "lesson": "Maya likes veg biryani",
                "quotes": [],
            })
        if "Oracle" in prompt:
            return json.dumps({
                "worth_keeping": True,
                "goal": "Master checked Oracle VM status",
                "actions": [],
                "lesson": "VM healthy",
                "quotes": [],
            })
        return json.dumps({
            "worth_keeping": True,
            "goal": "Master planned Chennai trip",
            "actions": [],
            "lesson": "trip planned",
            "quotes": [],
        })

    svc = MindService(db_path=str(tmp_path / "mind.db"), llm=fake_distill)
    # 2 events for master, 2 for g:1, 2 for master â€” all within seconds of each other.
    svc.events.add(EventType.USER_SPEECH, Origin.MASTER, "Let us plan a Chennai trip", person="master")
    svc.events.add(EventType.SPEECH, Origin.FOREBRAIN, "Sure, Chennai trip sounds good.", person="master")
    svc.events.add(EventType.USER_SPEECH, Origin.SENSOR, "Maya wants veg biryani", person="g:1")
    svc.events.add(EventType.SPEECH, Origin.FOREBRAIN, "Here are veg biryani ideas for Maya.", person="g:1")
    svc.events.add(EventType.USER_SPEECH, Origin.MASTER, "How is the Oracle database doing?", person="master")
    svc.events.add(EventType.SPEECH, Origin.FOREBRAIN, "Oracle database is running fine.", person="master")

    s1 = svc.consolidate_pending(force=True)
    s2 = svc.consolidate_pending(force=True)
    s3 = svc.consolidate_pending(force=True)
    assert (s1, s2, s3) == ("written", "written", "written")

    goals = sorted(svc.tree.episodes(limit=10), key=lambda g: g["created_at"])
    assert len(goals) == 3
    assert [g["heard_from"] for g in goals] == [None, "g:1", None]
    # Actions under guest goal also inherit heard_from == "g:1".
    guest_actions = svc.tree.children(goals[1]["node_id"])
    assert len(guest_actions) == 1
    assert guest_actions[0]["heard_from"] == "g:1"


def test_after_reply_skips_tracker_for_guest_but_counts_effort(tmp_path, monkeypatch):
    emb = FakeEmbedder()
    monkeypatch.setattr("mind.service.get_embedder", lambda: emb)
    svc = MindService(db_path=str(tmp_path / "mind.db"), llm=None)
    tracker_spy = MagicMock()
    svc.tracker = tracker_spy
    topic_spy = MagicMock()
    monkeypatch.setattr(svc.feelings, "on_topic_change", topic_spy)

    fat_before = svc.basin.chemicals["fatigue"]
    svc.after_reply("hi Aether", "Hey Maya, nice to meet you!", speaker="Maya", person="g:1")
    assert svc.basin.chemicals["fatigue"] > fat_before
    tracker_spy.update.assert_not_called()
    topic_spy.assert_not_called()


def test_record_episode_sets_heard_from(tmp_path, monkeypatch):
    emb = FakeEmbedder()
    monkeypatch.setattr("mind.service.get_embedder", lambda: emb)
    svc = MindService(db_path=str(tmp_path / "mind.db"), llm=None)
    aid = svc.record_episode("Build guest weather tool", "Built tool", "SUCCESS", "Passed tests", "Works", heard_from="g:7")
    act = svc.tree.get(aid)
    goal = svc.tree.get(act["parent_id"])
    assert act["heard_from"] == "g:7"
    assert goal["heard_from"] == "g:7"


def test_guest_arbitrate_skips_memory_hint(monkeypatch):
    dm = CognitiveDecisionModel()
    hint_spy = MagicMock(return_value=(0.9, "secret owner memory"))
    fake_gate = SimpleNamespace(
        trained=True,
        memory_hint=hint_spy,
        social=SimpleNamespace(logged=lambda *a, **k: None),
    )

    def fake_decide(text, *, is_owner=True, direct=False, secs_since_agent_spoke=None, agent_text=None):
        if fake_gate.memory_hint is not None:
            fake_gate.memory_hint(np.zeros(4, dtype=np.float32))
        return SimpleNamespace(
            action="speak", confidence=0.9, source="rule", probs={"speak": 0.9},
            question=None, settles=None, social={},
        )

    fake_gate.decide = fake_decide
    monkeypatch.setattr("mind.gate.get_gate", lambda: fake_gate)
    monkeypatch.setattr(dm, "_log_gate_decision", lambda *a, **k: 1)

    dm.evaluate("hello there", is_direct_addressing=True,
                speaker_override={"speaker_id": "g:1", "speaker_name": "Maya", "is_owner": False},
                person="g:1")
    hint_spy.assert_not_called()

    # Restored for master afterwards!
    dm.evaluate("hello there", is_direct_addressing=True,
                speaker_override={"speaker_id": "master", "speaker_name": "Master", "is_owner": True},
                person="master")
    assert hint_spy.call_count == 1


def test_tool_result_scoped_by_person_in_surface_stream(tmp_path, monkeypatch):
    emb = FakeEmbedder()
    monkeypatch.setattr("mind.service.get_embedder", lambda: emb)
    svc = MindService(db_path=str(tmp_path / "mind.db"), llm=None)

    svc.note(EventType.TOOL_RESULT, Origin.HINDBRAIN, "My workshop built secret_master_tool", person="master")
    svc.note(EventType.TOOL_RESULT, Origin.HINDBRAIN, "My workshop built legacy_unscoped_tool")
    svc.note(EventType.TOOL_RESULT, Origin.HINDBRAIN, "My workshop built maya_recipe_tool", person="g:1")
    svc.note(EventType.TOOL_RESULT, Origin.HINDBRAIN, "My workshop built sam_bus_tool", person="g:2")

    out_g1 = svc.surface("hello there", source=EventType.USER_SPEECH, speaker="Maya", person="g:1")
    exp_g1 = out_g1["experience_xml"]
    assert "maya_recipe_tool" in exp_g1
    assert "secret_master_tool" not in exp_g1
    assert "legacy_unscoped_tool" not in exp_g1
    assert "sam_bus_tool" not in exp_g1

    out_m = svc.surface("hello there", source=EventType.USER_SPEECH, speaker="Master", person="master")
    exp_m = out_m["experience_xml"]
    assert "secret_master_tool" in exp_m
    assert "legacy_unscoped_tool" in exp_m
    assert "maya_recipe_tool" not in exp_m
    assert "sam_bus_tool" not in exp_m
