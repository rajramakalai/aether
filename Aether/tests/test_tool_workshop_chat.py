"""Tests for Aether's conversational tool workshop bridge (core/tool_workshop.py)."""
import sys
import time
from pathlib import Path

AETHER_DIR = Path(__file__).resolve().parent.parent
if str(AETHER_DIR) not in sys.path:
    sys.path.insert(0, str(AETHER_DIR))

from core.tool_workshop import approve_pending_tool, build_tool_from_conversation, extract_doc_urls
from explorer import self_knowledge, tools


def test_extract_doc_urls_resolves_suite_paths_and_ignores_fs_paths():
    text = (
        "Read the docs at /my-service/m2m/docs and https://example.org/spec.md, "
        "do not touch /tmp/secret or /home/user/file."
    )
    urls = extract_doc_urls(text, suite_origin="https://aether.example.com")
    assert urls == ["https://example.org/spec.md", "https://aether.example.com/my-service/m2m/docs"]


def test_vault_keyed_tool_pauses_for_master_approval_then_installs(tmp_path, monkeypatch):
    monkeypatch.setattr(self_knowledge, "vault_slugs", lambda: ["demo-api"])
    monkeypatch.setattr(self_knowledge, "describe", lambda *a, **k: "Self knowledge stub")

    fetched_urls = []

    def fake_fetch(url):
        fetched_urls.append(url)
        return "# Demo API\nGET /items?q=<query> with Bearer token."

    def fake_llm(prompt):
        assert "GET /items?q=<query>" in prompt
        return {
            "name": "demo_lookup",
            "what": "Query Master's demo service for live items.",
            "uses": ["demo-api"],
            "domains": ["aether.example.com"],
            "packages": [],
            "runs_per_day": 10,
            "cost": "free self-hosted",
            "tests": ["alpha"],
            "code": '"""Demo tool"""\nUSES = ["demo-api"]\nDOMAINS = ["aether.example.com"]\nPACKAGES = []\n\ndef run(query: str, keys: dict) -> str:\n    return f"Item {query}: ₹100"\n',
        }

    def fake_judge(prompt):
        if "needs_local_files" in prompt:
            return {"needs_local_files": False, "why": "Uses HTTP API"}
        return {"useful": True, "why": "Returned specific item price."}

    def fake_sandbox(code, query, uses, packages=None):
        assert uses == ["demo-api"]
        return True, f"Item {query}: ₹100"

    db = str(tmp_path / "explorer.db")
    tdir = tmp_path / "tools"
    res = build_tool_from_conversation(
        "Build a wrapper for /demo/m2m/docs using vault slug demo-api",
        db_path=db,
        tools_dir=tdir,
        llm_json=fake_llm,
        judge_json=fake_judge,
        run_tool=fake_sandbox,
        fetch_doc=fake_fetch,
        now=time.time(),
    )
    assert fetched_urls == ["https://aether.example.com/demo/m2m/docs"]
    assert res["ok"] is True
    assert res["status"] == "needs_owner_approval"
    assert res["name"] == "demo_lookup"
    # Not installed until Master approves!
    assert tools.installed(tdir) == []

    # Master explicitly says yes -> install_built_tool installs it
    inst_res = approve_pending_tool("demo_lookup", db_path=db, tools_dir=tdir)
    assert inst_res["installed"] is True
    assert inst_res["tool_id"] == "my_tool:demo_lookup"
    installed = tools.installed(tdir)
    assert len(installed) == 1 and installed[0]["name"] == "demo_lookup"
