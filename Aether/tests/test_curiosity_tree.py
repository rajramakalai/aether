"""The curiosity tree is built only from what was recorded: questions, follow-ups, trains of thought and outcomes."""
import json
import sqlite3
import sys
from pathlib import Path

import numpy as np

AETHER_DIR = Path(__file__).resolve().parent.parent
if str(AETHER_DIR) not in sys.path:
    sys.path.insert(0, str(AETHER_DIR))

from core.thought_trace_store import ThoughtTraceStore
from explorer.curiosity_tree import WANDERING, build
from explorer.ledger import DONE, PARKED, GoalLedger

V = np.ones(4, dtype=np.float32) / 2


def _trace(store, chain_id, step, topic, judged, goal_id=""):
    store.record_trace(category="OWN_QUESTION", thought=f"step {step} about {topic}", chain_id=chain_id,
                       chain_step=step, chain_total_steps=3, dopamine_level=0.9 - 0.1 * step,
                       telemetry_snapshot={"topic": topic, "goal_id": goal_id,
                                           "state_of_mind_decision": {"progression": {"outcome": judged}}})


def _world(tmp_path):
    led = GoalLedger(str(tmp_path / "explorer.db"))
    root, _ = led.add("Can Kokoro stream?", V, 0.7, why="release from GitHub: Kokoro 1.2", source="Kokoro 1.2")
    led.close(root, DONE, finding="Kokoro 1.2 streams in 120 ms chunks.", lesson="Turn streaming on.")
    follow, _ = led.add("Does streaming work on Windows?", V * -1, 0.5, why="follow-up to: Can Kokoro stream?",
                        parent_id=root, dedup_cosine=2.0)
    stuck, _ = led.add("Why does Groq throttle at night?", np.array([1, -1, 1, -1], dtype=np.float32) / 2, 0.4,
                       why="news from NewsMemory: Groq limits", dedup_cosine=2.0)
    led.close(stuck, PARKED, finding="found no answer")
    led.settle_try(led.record_try(stuck, "own_code", "groq rate limit", now=10.0), False, "nothing about Groq")
    led.settle_try(led.record_try(stuck, "search", "groq night throttling", now=20.0), True, "Groq caps free tier")
    led.record_try(stuck, "helper", "measure Groq latency hourly", now=30.0)
    store = ThoughtTraceStore(tmp_path / "traces.db")
    _trace(store, "c1", 1, "Does streaming work on Windows?", "DEEPENING_INSIGHT", goal_id=f"question-{follow}")
    _trace(store, "c1", 2, "Does streaming work on Windows?", "ROADBLOCK_IMPASSE", goal_id=f"question-{follow}")
    _trace(store, "c2", 1, "Why does Groq throttle at night?", "CIRCULAR_REPETITION")   # older trace: linked by topic
    _trace(store, "c3", 1, "Family prosperity", "DEEPENING_INSIGHT")
    return root, follow, stuck, build(str(tmp_path / "explorer.db"), str(tmp_path / "traces.db"), str(tmp_path / "mind.db"))


def test_questions_branch_from_what_set_them_off_and_end_in_their_outcome(tmp_path):
    root, follow, stuck, tree = _world(tmp_path)
    n = {x["id"]: x for x in tree["nodes"]}
    assert n[f"spark-{root}"]["label"] == "release from GitHub: Kokoro 1.2" and n[root]["parent"] == f"spark-{root}"
    assert n[follow]["parent"] == root                                       # a follow-up branches off its question
    assert n[f"outcome-{root}"]["type"] == "finding" and "120 ms" in n[f"outcome-{root}"]["label"]
    assert n[f"outcome-{stuck}"]["type"] == "dead_end"
    assert f"outcome-{follow}" not in n                                      # still open: no outcome yet


def test_each_question_carries_the_ways_she_tried_in_order(tmp_path):
    root, follow, stuck, tree = _world(tmp_path)
    n = {x["id"]: x for x in tree["nodes"]}
    assert [(t["method"], t["answered"]) for t in n[stuck]["tries"]] == \
        [("own_code", 0), ("search", 1), ("helper", None)]                 # a helper not back yet is unsettled
    assert n[stuck]["tries"][1]["arg"] == "groq night throttling" and n[stuck]["tries"][1]["note"] == "Groq caps free tier"
    assert n[root]["tries"] == []


def test_trains_of_thought_hang_under_the_question_they_were_about(tmp_path):
    root, follow, stuck, tree = _world(tmp_path)
    n = {x["id"]: x for x in tree["nodes"]}
    assert n["chain-c1"]["parent"] == follow and [s["judged"] for s in n["chain-c1"]["steps"]] == \
        ["DEEPENING_INSIGHT", "ROADBLOCK_IMPASSE"]
    assert n["chain-c1"]["ended"] == "ROADBLOCK_IMPASSE"
    assert n["chain-c2"]["parent"] == stuck                                  # matched by its topic
    assert n["chain-c3"]["parent"] == WANDERING and n[WANDERING]["type"] == "spark"


def test_missing_databases_give_an_empty_tree(tmp_path):
    assert build(str(tmp_path / "a.db"), str(tmp_path / "b.db"), str(tmp_path / "c.db")) == {"nodes": [], "links": []}


def test_each_question_shows_its_lines_drive_and_each_outcome_the_feeling_she_keeps_of_it(tmp_path):
    from mind.memory_tree import MemoryTree

    class Hashed:
        embedder_id, dim = "test:hashed", 4

        def embed(self, texts):
            return np.vstack([V for _ in texts])
    led = GoalLedger(str(tmp_path / "explorer.db"))
    tree = MemoryTree(str(tmp_path / "mind.db"), Hashed())
    q, _ = led.add("Where is the memory writer?", V, 1.0, why="her own thinking")
    node, _ = tree.add_goal("Where is the memory writer?", charge={"curious": 0.15, "friction": 0.2})
    led.close(q, PARKED, finding="the excerpt was cut off", memory_node_id=node)
    for k in range(5):
        led.log_cycle("dead_end", q, now=1000.0 + k)
    nodes = {n["id"]: n for n in build(str(tmp_path / "explorer.db"), str(tmp_path / "traces.db"),
                                       str(tmp_path / "mind.db"), now=1010.0)["nodes"]}
    assert nodes[q]["drive"]["dead_ends"] == 5 and nodes[q]["drive"]["drive"] < 0.3 and nodes[q]["touched"]
    assert nodes[f"outcome-{q}"]["feeling"] == {"curious": 0.15, "friction": 0.2}
