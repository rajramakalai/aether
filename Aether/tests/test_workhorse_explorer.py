"""Tests for Aether's explorer-side workhorse integration: workshop choice, check_builds, and two-way talk."""
import sys
from pathlib import Path

import pytest

AETHER_DIR = Path(__file__).resolve().parent.parent
if str(AETHER_DIR) not in sys.path:
    sys.path.insert(0, str(AETHER_DIR))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from explorer import self_knowledge, tools
from explorer.explorer import Explorer
from explorer.workhorse_talk import WorkhorseTalk
from mind.notes import NoteBook
from test_explorer import NOW, ScriptedLLM, world  # noqa: F401  (fixture)

HOUR = 3600.0

KEYLESS_CODE = '''"""Fetch latest PyPI release version."""
USES = []
DOMAINS = ["pypi.org"]
PACKAGES = []

def run(query: str, keys: dict) -> str:
    return "fastapi 0.120.0"
'''


class FakeWorkhorseSociety:
    def __init__(self):
        self.submitted = []
        self.tasks = {}
        self.active_tasks = []
        self.messages = []

    def submit(self, brief, kind="find_out", context=None):
        tid = f"wh-{len(self.submitted) + 1:012x}"
        self.submitted.append({"task_id": tid, "brief": brief, "kind": kind, "context": context})
        self.tasks[tid] = {"task_id": tid, "kind": kind, "brief": brief, "status": "QUEUED",
                           "answer": "", "error": "", "evidence": [], "verified": False, "deliverable": None,
                           "messages": []}
        return tid

    def get(self, task_id):
        return dict(self.tasks[task_id])

    def active(self, timeout=None):
        return list(self.active_tasks)

    def post_message(self, task_id, kind, text, reply_to=None):
        mid = len(self.messages) + 1
        self.messages.append({"id": mid, "task_id": task_id, "kind": kind, "text": text, "reply_to": reply_to})
        return mid


class FakeGitHub:
    configured = True

    def __init__(self):
        self.opened = []

    def open_issue(self, title, body, labels):
        self.opened.append({"title": title, "body": body, "labels": labels})
        return len(self.opened)


def _make_explorer(world, tmp_path, monkeypatch, llm_answers, society, *, runs=None):
    monkeypatch.setattr(self_knowledge, "vault_slugs", lambda: ["tavily"])
    cfg, emb, tree, led = world
    ex = Explorer(cfg, emb, tree, led, llm_json=ScriptedLLM(*llm_answers), sources=[lambda c: []],
                  clock=lambda: NOW, society=society, llm_text=lambda p: "I need you to build this tool cleanly.")
    ex.github = FakeGitHub()
    ex.tools_dir = tmp_path / "tools"
    ex.ran = []

    def run_tool(code, query, uses, packages=None):
        ex.ran.append((query, uses))
        return (runs or {}).get(query, (True, "fastapi 0.120.0"))

    ex.run_tool = run_tool
    return ex


def test_workshop_workhorse_choice_submits_build_tool_and_records_split_track_record(world, tmp_path, monkeypatch):
    cfg, emb, tree, led = world
    led.add_proposal("my_tool", "old need", {"name": "my_tool"}, "installed", now=NOW - 5000)
    led.add_proposal("wh_old", "old wh need", {"name": "wh_old", "task_id": "wh-old"}, "failed", now=NOW - 4000)

    soc = FakeWorkhorseSociety()
    ex = _make_explorer(world, tmp_path, monkeypatch, [{
        "build": True, "who": "workhorse", "need": "Check latest PyPI version of a package",
        "software": "", "spark": "", "why": "workhorse can iterate and test in E2B",
    }], soc)

    res = ex.workshop(NOW)
    assert res["outcome"] == "handed_build"
    assert res["workshop"]["who"] == "workhorse"
    assert len(soc.submitted) == 1 and soc.submitted[0]["kind"] == "build_tool"
    prompt = ex.llm_json.prompts[0]
    assert "Built by me: installed 1, failed 0, retired 0" in prompt
    assert "Built by my workhorse" in prompt and "failed 1" in prompt

    building = led.proposals(("building",))
    assert len(building) == 1 and building[0]["spec"]["task_id"] == res["task_id"]
    # builds_per_day counts both me and workhorse builds
    assert len(led.proposals(since=NOW - 86400)) >= 3


def test_check_builds_settles_done_failed_and_timeout_through_shared_verify_path(world, tmp_path, monkeypatch):
    cfg, emb, tree, led = world
    soc = FakeWorkhorseSociety()
    ex = _make_explorer(world, tmp_path, monkeypatch, [{
        "build": True, "who": "workhorse", "need": "Check PyPI version",
        "software": "", "spark": "", "why": "useful",
    }], soc)

    # 1. DONE with working keyless deliverable -> installed through _make_mine
    handed = ex.workshop(NOW)
    tid = handed["task_id"]
    soc.tasks[tid].update(
        status="DONE", verified=True, answer="Built pypi_ver.",
        deliverable={"name": "pypi_ver", "what": "Fetch latest PyPI release version", "code": KEYLESS_CODE,
                     "tests": ["fastapi"], "packages": [], "uses": [], "domains": ["pypi.org"],
                     "runs_per_day": 10, "cost": "free"},
    )
    r = ex.check_builds(NOW + 60)
    assert r["outcome"] == "tool_built" and r["name"] == "pypi_ver" and r["built_by"] == "workhorse"
    assert (ex.tools_dir / "pypi_ver.py").exists()
    assert ex.ran == [("fastapi", [])]
    node_id = led.proposals(("installed",))[-1]["spec"]["memory_node_id"]
    assert any("workhorse" in c["text"].lower() for c in tree.children(node_id))

    # 2. FAILED build -> proposal marked failed + memory action recorded
    node2, _ = tree.add_goal("A tool of my own: broken tool")
    tid2 = soc.submit("build broken", kind="build_tool")
    soc.tasks[tid2].update(status="FAILED", error="sandbox crashed")
    pid2 = led.add_proposal("workhorse_build", "broken tool",
                            {"task_id": tid2, "memory_node_id": node2}, "building", NOW)
    r2 = ex.check_builds(NOW + 120)
    assert r2["outcome"] == "build_failed" and "sandbox crashed" in r2["why"]
    assert [p for p in led.proposals(("failed",)) if p["proposal_id"] == pid2]
    assert any(c["outcome_status"] == "FAILURE" for c in tree.children(node2))

    # 3. Timed-out build -> proposal marked failed
    node3, _ = tree.add_goal("A tool of my own: slow tool")
    tid3 = soc.submit("build slow", kind="build_tool")
    soc.tasks[tid3].update(status="WORKING")
    pid3 = led.add_proposal("workhorse_build", "slow tool",
                            {"task_id": tid3, "memory_node_id": node3}, "building", NOW)
    r3 = ex.check_builds(NOW + 13 * HOUR)
    assert r3["outcome"] == "build_failed" and "timed out" in r3["why"]
    assert [p for p in led.proposals(("failed",)) if p["proposal_id"] == pid3]


def test_workhorse_talk_answers_once_never_twice_and_records_ask_master(world):
    cfg, emb, tree, led = world
    notes = NoteBook(tree, clock=lambda: NOW)
    soc = FakeWorkhorseSociety()
    q = "Check Master's Groq tier"
    gid, _ = led.add(q, emb.embed([q])[0], 0.7, now=NOW)
    node_id, _ = tree.add_goal(q)
    led.close(gid, "open", memory_node_id=node_id, now=NOW)
    tid = soc.submit("Check Groq tier")
    led.hand_off(gid, tid, "Check Groq tier", now=NOW)

    soc.active_tasks = [{
        "task_id": tid, "kind": "find_out", "brief": "Check Groq tier", "status": "WAITING_ON_AETHER",
        "waiting_question": {"id": 42, "text": "Does Master pay for Groq or use free tier?", "at": NOW},
    }]
    soc.tasks[tid]["messages"] = [{"id": 42, "sender": "workhorse", "kind": "question",
                                   "text": "Does Master pay for Groq or use free tier?", "at": NOW, "reply_to": None}]

    calls = []

    def fake_llm(prompt):
        calls.append(prompt)
        return ("From my memory we use the Groq free tier (30 rpm), though only Master knows if he upgraded today. "
                "Assume free tier. [[ask_master: Did you upgrade Groq past the free tier?]]")

    talk = WorkhorseTalk(soc, tree, led, llm_text=fake_llm, notes=notes, clock=lambda: NOW)
    first = talk.poll_once()
    second = talk.poll_once()

    assert len(first) == 1 and second == []
    assert len(calls) == 1
    assert "30 requests per minute" in calls[0]
    assert len(soc.messages) == 1
    assert soc.messages[0]["reply_to"] == 42 and "[[ask_master" not in soc.messages[0]["text"]
    assert any(n["kind"] == "ask_master" and "upgrade Groq" in n["words"] for n in notes.all())
    assert any("My workhorse asked:" in c["text"] for c in tree.children(node_id))
