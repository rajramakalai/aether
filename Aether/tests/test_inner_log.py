"""The inner log shows what her mind actually did, newest first, from what was recorded and nothing else."""
import sys
import time
from pathlib import Path


AETHER_DIR = Path(__file__).resolve().parent.parent
if str(AETHER_DIR) not in sys.path:
    sys.path.insert(0, str(AETHER_DIR))

from core.thought_trace_store import ThoughtTraceStore
from explorer.ledger import GoalLedger
from mind.events import EventLog, EventStream, EventType, Origin
from mind.inner_log import build


def test_exploring_thinking_recall_and_talk_merge_newest_first(tmp_path):
    t0 = time.time() - 100
    led = GoalLedger(str(tmp_path / "explorer.db"))
    led.log_cycle("finding", "g1", {"question": "Can Kokoro stream?", "finding": "Yes, in 120 ms chunks.",
                                    "considered": [{"title": "Kokoro 1.2", "kind": "release", "interest": 0.8,
                                                    "familiarity": 0.4, "connection": 0.7, "why": "new and connected"}]},
                  now=t0)
    store = ThoughtTraceStore(tmp_path / "traces.db")
    store.record_trace(category="RECENT_FINDING", thought="I could speak sooner.", chain_id="c1", chain_step=1,
                       chain_total_steps=3, llm_call={"user_prompt": "<finding>…</finding>"},
                       telemetry_snapshot={"topic": "What it means that Kokoro streams", "aspiration": "self",
                                           "next_question": "Does it work on Windows?",
                                           "state_of_mind_decision": {"progression": {"outcome": "DEEPENING_INSIGHT"}}})
    store.record_trace(category="CONVERSATION_DELIBERATION", thought="a reply")      # not an inner thought
    log = EventStream(log=EventLog(str(tmp_path / "events.db")))
    log.add(EventType.USER_SPEECH, Origin.MASTER, "how are you?")
    log.add(EventType.THOUGHT, Origin.FOREBRAIN, "I could speak sooner.")           # shown once, from the trace
    log.add(EventType.MEMORY, Origin.HINDBRAIN, "Kokoro streams", "g1", title="Can Kokoro stream?", when="today")

    entries = build(str(tmp_path / "explorer.db"), str(tmp_path / "traces.db"), str(tmp_path / "events.db"),
                    str(tmp_path / "mind.db"))
    kinds = [e["kind"] for e in entries]
    assert kinds[-1] == "explore" and sorted(kinds) == ["explore", "heard", "recall", "thought"]
    explore = entries[-1]
    assert explore["considered"][0]["why"] == "new and connected" and explore["finding"] == "Yes, in 120 ms chunks."
    thought = next(e for e in entries if e["kind"] == "thought")
    assert thought["judged"] == "DEEPENING_INSIGHT" and thought["next_question"] == "Does it work on Windows?"
    assert thought["prompt"] == "<finding>…</finding>"
    assert next(e for e in entries if e["kind"] == "recall")["title"] == "Can Kokoro stream?"
    assert build(str(tmp_path / "explorer.db"), str(tmp_path / "traces.db"), str(tmp_path / "events.db"),
                 str(tmp_path / "mind.db"), since=time.time() + 1) == []
