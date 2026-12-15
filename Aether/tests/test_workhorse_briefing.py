"""Tests for explorer/briefing.py: gathering memories/tries/delegations, fallback brief, and sentence-boundary cap."""
import sys
from pathlib import Path

AETHER_DIR = Path(__file__).resolve().parent.parent
if str(AETHER_DIR) not in sys.path:
    sys.path.insert(0, str(AETHER_DIR))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from explorer import briefing
from explorer.ledger import OPEN
from test_explorer import NOW, world  # noqa: F401  (fixture)


def test_write_brief_gathers_memories_goal_tries_and_past_delegations(world):
    cfg, emb, tree, led = world
    q = "Why did Groq 429 rate limits spike today?"
    gid, _ = led.add(q, emb.embed([q])[0], 0.8, why="keeps slowing replies", now=NOW)
    tid = led.record_try(gid, "search", "groq 429 limits", now=NOW - 600)
    led.settle_try(tid, False, "only docs from 2025")
    htid = led.record_try(gid, "helper", "check groq status page", now=NOW - 1200)
    led.settle_try(htid, True, "confirmed 30 rpm cap")
    led.add_proposal("groq_probe", "check groq rpm", {"task_id": "wh-abc123", "need": "check groq rpm"},
                     "installed", now=NOW - 3600)

    seen = []

    def fake_llm(prompt):
        seen.append(prompt)
        return "I need you to inspect Groq's live rate limit headers and report the exact numbers."

    out = briefing.write_brief(
        "find_out", "Check Groq live rate limit headers.",
        tree=tree, ledger=led, llm_json_or_text=fake_llm, goal=led.get(gid), now=NOW,
    )
    assert out.startswith("I need you to inspect Groq")
    prompt = seen[0]
    assert "Stop Groq 429 rate limit errors" in prompt          # related memory
    assert "groq 429 limits" in prompt                          # goal try
    assert "confirmed 30 rpm cap" in prompt                     # past helper try
    assert "groq_probe" in prompt                               # past workhorse build proposal
    assert "empty cloud sandbox" in prompt                      # HELPER_SCOPE
    assert "ask_aether" in prompt


def test_write_brief_falls_back_when_llm_fails_or_returns_empty(world):
    cfg, emb, tree, led = world

    def boom(prompt):
        raise RuntimeError("gateway down")

    out = briefing.write_brief("build_tool", "Build a PyPI release checker.", tree=tree, ledger=led,
                               llm_json_or_text=boom, now=NOW)
    assert out.startswith("Build a PyPI release checker.")
    assert "def run(query: str, keys: dict)" in out
    assert "ask_aether" in out

    out2 = briefing.write_brief("find_out", "Check FastAPI release notes.", tree=tree, ledger=led,
                                llm_json_or_text=lambda p: None, now=NOW)
    assert out2.startswith("Check FastAPI release notes.")
    assert len(out2) < 8000


def test_write_brief_truncates_at_sentence_boundary_under_8000(world):
    cfg, emb, tree, led = world
    long_reply = "This is a clear sentence with useful context. " * 250  # ~11,500 chars
    out = briefing.write_brief("find_out", "Do something big.", tree=tree, ledger=led,
                               llm_json_or_text=lambda p: long_reply, now=NOW)
    assert len(out) < 8000
    assert out.endswith(".")
