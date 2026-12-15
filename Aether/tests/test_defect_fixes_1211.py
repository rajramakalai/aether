"""Regression tests for 2026-12-11 pending defect fixes."""
import sys
import time
from pathlib import Path

AETHER_DIR = Path(__file__).resolve().parent.parent
if str(AETHER_DIR) not in sys.path:
    sys.path.insert(0, str(AETHER_DIR))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from core.bg_lookups import BackgroundLookupManager
from core.instinct import Instinct
from explorer import tools as own_tools
from explorer.ledger import GoalLedger
from mind.events import EventLog, EventStream, EventType, Origin
from test_explorer import NOW, world  # noqa: F401
from test_own_tools import her  # noqa: F401

DRAFT = {
    "name": "ping_tool",
    "what": "Checks a simple test query",
    "uses": [],
    "domains": ["example.com"],
    "runs_per_day": 5,
    "cost": "free",
    "packages": [],
    "tests": ["hello"],
    "code": 'USES = []\nDOMAINS = ["example.com"]\nPACKAGES = []\ndef run(query: str, keys: dict) -> str:\n    return f"ok:{query}"\n',
}


def test_chat_my_tool_uses_are_counted_in_tools_overview(tmp_path, monkeypatch):
    tools_dir = tmp_path / "tools"
    db_path = tmp_path / "explorer.db"
    own_tools.install({**DRAFT, "name": "ping_tool", "uses": [], "runs_per_day": 5}, tools_dir, now=NOW)
    monkeypatch.setattr(own_tools, "sandbox_run", lambda code, q, uses, packages=None: (True, f"ok:{q}"))

    inst = Instinct(tools_dir=tools_dir, ledger_db_path=db_path)
    res = inst.run("my_tool:ping_tool", "hello")
    assert res["worked"] is True

    ov = own_tools.overview(GoalLedger(db_path), tools_dir=tools_dir, now=NOW)
    row = next(t for t in ov["installed"] if t["name"] == "ping_tool")
    assert row["uses"] == 1 and row["answered"] == 1


def test_event_stream_restores_recent_events_after_restart(tmp_path):
    db = tmp_path / "mind_events.db"
    s1 = EventStream(max_events=20, log=EventLog(str(db)))
    s1.add(EventType.USER_TEXT, Origin.MASTER, "check springfield weather")
    s1.add(EventType.TOOL_RESULT, Origin.FOREBRAIN, "Built and installed springfield_weather")

    s2 = EventStream(max_events=20, log=EventLog(str(db)))
    texts = [e.text for e in s2.recent()]
    assert "check springfield weather" in texts
    assert "Built and installed springfield_weather" in texts


def test_workshop_rejects_one_of_three_and_retries_partial_failure(her):
    three_test_draft = {**DRAFT, "uses": [], "tests": ["q1", "q2", "q3"]}
    ex = her(three_test_draft, three_test_draft)
    calls = {"n": 0}
    def fake_run(code, q, uses, packages=None):
        calls["n"] += 1
        if calls["n"] <= 3:
            return (q == "q1", "ok" if q == "q1" else "error: bad place")
        return (True, f"good answer for {q}")

    ex.run_tool = fake_run
    res = ex.build("a weather tool", NOW)
    assert res["outcome"] == "tool_built"
    assert calls["n"] == 6

    ex2 = her(three_test_draft, three_test_draft)
    ex2.run_tool = lambda code, q, uses, packages=None: (q == "q1", "ok" if q == "q1" else "error")
    res2 = ex2.build("a flaky tool", NOW + 10)
    assert res2["outcome"] == "build_failed"
    assert "1 of 3" in res2["why"]


def test_instinct_switch_bypasses_needle(monkeypatch):
    called = {"n": 0}
    class FakeNeedle:
        def complete(self, text, max_new_tokens=96):
            called["n"] += 1
            return {"confidence": 0.9, "function_calls": [{"name": "news_briefing", "arguments": {}}]}

    inst = Instinct(engine_factory=lambda schemas: FakeNeedle())
    monkeypatch.setenv("AETHER_INSTINCT_PICK", "0")
    p = inst.pick("check my AgentTrader portfolio")
    assert p["tool"] is None and "switched off" in p["why"] and called["n"] == 0


def test_bg_lookups_prompt_forbids_repeating_still_running():
    mgr = BackgroundLookupManager()
    job = mgr.start_background("build_tool", "test tool", lambda: (time.sleep(0.3), {"ok": True})[1])
    xml, _ = mgr.snapshot_for_prompt()
    assert "do NOT repeat" in xml
    job.future.result(timeout=2)


def test_ready_notes_stay_visible_in_prompt_behind_heavier_open_notes(tmp_path):
    from mind import notes as notes_mod
    from mind.memory_tree import MemoryTree
    from test_explorer import WordEmbedder

    t = [10000.0]
    tree = MemoryTree(str(tmp_path / "m.db"), WordEmbedder())
    book = notes_mod.NoteBook(tree, clock=lambda: t[0])
    for i in range(4):
        book.add("unanswered", f"Old heavy question {i}", by="aether")
    n, _ = book.add("task", "Upgrade nse_live_quote_lookup", by="aether")
    t[0] += 3600.0  # 1 hour later (past 30-min recent window)
    book.set_status(n["note_id"], notes_mod.READY, by="workshop", what="built and installed nse_live_quote_lookup")
    shown_ids = [x["note_id"] for x in notes_mod._shown(book)]
    assert n["note_id"] in shown_ids


def test_short_topic_strips_imperative_prefix_and_dangling_conjunction():
    from core.bg_lookups import _short_topic
    s = _short_topic("Look up Nifty 50, RELIANCE, and Infosys together; return the latest prices")
    assert not s.lower().startswith("look up")
    assert not s.endswith("and...") and not s.endswith("....")


def test_think_aloud_drops_premature_non_finding_and_deduplicates_stutter():
    from core.bg_lookups import think_aloud_lines
    # Trace 1796971224148-8419: premature negative conclusion before tool runs -> clean fallback opening
    lines1 = think_aloud_lines(
        "recent_findings",
        query="TNPDCL planned shutdown notices",
        lead_in="I can't see a completed finding about where TNPDCL publishes the notices, so I can't give you a verified source yet. That leaves the power-cut question unanswered.",
    )
    assert "can't see" not in lines1[0].lower() and "unanswered" not in lines1[0].lower()
    assert "recent findings" in lines1[0].lower()

    # Trace 1796971255391-9902: gpt-6-luna repeated its own lead-in sentence twice -> deduplicated to 1 clean sentence
    dup = (
        "I'll check whether the newspapers or TNPDCL's own social posts give a dependable way around the CAPTCHA. "
        "I'll check whether the newspapers or TNPDCL's own social posts give a dependable way around the CAPTCHA."
    )
    lines2 = think_aloud_lines("web_search", query="TNPDCL social posts", lead_in=dup)
    assert lines2[0].count("I'll check") == 1
    assert not lines2[0].endswith("...")


def test_writer_and_topics_recognize_both_claude_and_antigravity_prefixes():
    from mind import topics as topics_mod, writer as writer_mod
    from mind.events import Event, EventType, Origin

    e_c = Event(type=EventType.USER_SPEECH, origin=Origin.MASTER, text="(Claude) Checking hold.")
    e_a = Event(type=EventType.USER_SPEECH, origin=Origin.MASTER, text="(Antigravity) Checking live quotes.")
    e_m = Event(type=EventType.USER_SPEECH, origin=Origin.MASTER, text="Morning Aether.")
    who = {EventType.USER_SPEECH: "Master said"}
    assert "Claude (an AI testing me" in writer_mod._speaker(e_c, who)
    assert "Antigravity (an AI testing me" in writer_mod._speaker(e_a, who)
    assert writer_mod._speaker(e_m, who) == "Master said"
    assert "Claude (an AI testing her" in topics_mod._speaker("(Claude) hi")
    assert "Antigravity (an AI testing her" in topics_mod._speaker("(Antigravity) hi")
    assert topics_mod._speaker("hi") == "Master"


def test_recent_findings_traces_goal_origin_through_parent_chain(tmp_path):
    from core.instinct import recent_findings
    import numpy as np
    db = tmp_path / "explorer.db"
    led = GoalLedger(str(db), "test-emb")
    v1 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    v2 = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
    v3 = np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32)
    root_id, _ = led.add(
        "Which Godot 4 tools are newly highlighted?",
        v1, priority=0.8, source="Expansion of Open-Source Game Development Tools for Godot 4",
        why="news from NewsMemory: Expansion of Open-Source Game Development Tools for Godot 4",
    )
    mid_id, _ = led.add(
        "How do I get started with Recast Navigation in Godot 4?",
        v2, priority=0.7, parent_id=root_id, why="raised while thinking over: Which Godot 4 tools",
    )
    leaf_id, _ = led.add(
        "How does NavigationAgent3D brake smoothly in Godot 4.4?",
        v3, priority=0.6, parent_id=mid_id, why="follow-up to Recast Navigation",
    )
    led.close(leaf_id, "done", finding="Use path_desired_distance and target_desired_distance in Godot 4.4.", lesson="lesson")
    res = recent_findings("what got you onto Godot navigation", db_path=str(db))
    assert res["findings"]
    assert "Expansion of Open-Source Game Development Tools for Godot 4" in res["findings"][0].get("started_from", "")
