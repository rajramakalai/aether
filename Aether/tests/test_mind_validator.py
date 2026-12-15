"""Validator tests: no network; the LLM is a stub so behaviour is deterministic."""
import json
import sys
from pathlib import Path

AETHER_DIR = Path(__file__).resolve().parent.parent
if str(AETHER_DIR) not in sys.path:
    sys.path.insert(0, str(AETHER_DIR))

from mind.resonance import Intrusion
from mind.validator import MemoryValidator, ToolValidator


def intr(nid, text, cos):
    return Intrusion({"node_id": nid, "text": text, "outcome_text": "", "lesson": ""}, cos, cos, 0.5, True)


def test_memory_filter_keeps_only_what_llm_keeps_and_batches_one_call():
    calls = []
    def llm(prompt):
        calls.append(prompt)
        return 'Sure. {"keep": ["a"]}'
    v = MemoryValidator(llm)
    out = v.filter("proxy drops websocket", [intr("a", "nginx upgrade headers", 0.85), intr("b", "robotic voice", 0.76)])
    assert [i.node["node_id"] for i in out] == ["a"]
    assert len(calls) == 1
    v.filter("proxy drops websocket", [intr("a", "nginx upgrade headers", 0.85), intr("b", "robotic voice", 0.76)])
    assert len(calls) == 1  # cached


def test_memory_filter_without_llm_passes_only_strong_matches():
    v = MemoryValidator(None)
    out = v.filter("x", [intr("a", "t", 0.9), intr("b", "t", 0.76)])
    assert [i.node["node_id"] for i in out] == ["a"]


def test_memory_filter_survives_llm_failure_and_garbage():
    def boom(_): raise TimeoutError()
    assert [i.node["node_id"] for i in MemoryValidator(boom).filter("x", [intr("a", "t", 0.9), intr("b", "t", 0.7)])] == ["a"]
    assert MemoryValidator(lambda _: "no json here").filter("x", [intr("b", "t", 0.7)]) == []


def make_tool_validator(tmp_path, llm=None):
    return ToolValidator([str(tmp_path)], read_only_tools=["read_file", "list_dir"], write_tools=["write_file"], llm=llm)


def test_path_jail_blocks_escape_and_unknown_tools(tmp_path):
    (tmp_path / "notes.txt").write_text("hi")
    tv = make_tool_validator(tmp_path)
    assert tv.validate("read my notes", "read_file", {"path": str(tmp_path / "notes.txt")}).allowed
    assert not tv.validate("read it", "read_file", {"path": str(tmp_path / ".." / "secret.txt")}).allowed
    assert not tv.validate("read it", "read_file", {"path": "C:/Windows/System32/config/SAM"}).allowed
    assert not tv.validate("run it", "run_shell", {"cmd": "dir"}).allowed


def test_write_tool_needs_llm_approval_and_confirmation(tmp_path):
    target = str(tmp_path / "out.txt")
    assert not make_tool_validator(tmp_path).validate("save this", "write_file", {"path": target}).allowed
    ok = make_tool_validator(tmp_path, llm=lambda p: json.dumps({"ok": True, "reason": "user asked to save"}))
    v = ok.validate("save this", "write_file", {"path": target})
    assert v.allowed and v.needs_confirmation
    no = make_tool_validator(tmp_path, llm=lambda p: json.dumps({"ok": False, "reason": "user only asked a question"}))
    assert not no.validate("what is in out.txt", "write_file", {"path": target}).allowed


def test_read_only_tool_still_passes_when_llm_is_down(tmp_path):
    def boom(_): raise TimeoutError()
    tv = make_tool_validator(tmp_path, llm=boom)
    assert tv.validate("list my files", "list_dir", {"path": str(tmp_path)}).allowed


def test_memory_validator_asks_whether_it_would_come_to_mind_not_whether_it_is_useful():
    seen = []
    def llm(prompt):
        seen.append(prompt)
        return '{"keep": ["a"]}'
    MemoryValidator(llm).filter("it works now, thanks", [intr("a", "earlier struggle with the same bug", 0.85)])
    p = seen[0]
    assert "reminded" in p and "still recalls the earlier struggle" in p
    assert "would change what" not in p
