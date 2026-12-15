"""Tests for S7 Aether Agent Room: tokens, defense-in-depth auth, adapters, caps, unread/mark_read, heartbeat."""
import sqlite3
from types import SimpleNamespace

from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest

import room as room_mod
from core.conscious_heartbeat import ConsciousHeartbeatEngine
from mind.service import MindService
from room.adapters import NO_CODE_SYSTEM_PROMPT, _call_model_adapter
from room.service import RoomService


def _make_app(svc: RoomService, who_box: dict) -> FastAPI:
    room_mod.set_room(svc)
    app = FastAPI()

    @app.middleware("http")
    async def attach_who(request, call_next):
        request.state.who = who_box.get("who")
        return await call_next(request)

    app.include_router(room_mod.router)
    return app


def test_default_members_seeded_without_auto_tokens(tmp_path):
    svc = RoomService(db_path=str(tmp_path / "room.db"))
    members = {m["member_id"]: m for m in svc.store.list_members()}
    assert {"claude_go", "gemini_carbon", "workhorse", "claude", "antigravity"}.issubset(members.keys())
    for m in members.values():
        assert m["has_token"] is False


def test_token_mint_sha256_prefix_and_revoke(tmp_path):
    db = tmp_path / "room.db"
    svc = RoomService(db_path=str(db))
    tok = svc.store.mint_token("claude")
    assert tok.startswith("room_")

    # Raw token is NEVER stored in SQLite.
    with sqlite3.connect(db) as c:
        row = c.execute("SELECT token_sha256 FROM members WHERE member_id = 'claude'").fetchone()
        assert row is not None and row[0] is not None
        assert row[0] != tok and len(row[0]) == 64

    # Both X-Room-Token and Bearer room_... authenticate; Bearer rac_... is rejected!
    assert svc.member_of(SimpleNamespace(headers={"X-Room-Token": tok}))["member_id"] == "claude"
    assert svc.member_of(SimpleNamespace(headers={"Authorization": f"Bearer {tok}"}))["member_id"] == "claude"
    assert svc.member_of(SimpleNamespace(headers={"Authorization": "Bearer rac_owner_cloudauth_tok"})) is None
    assert svc.member_of(SimpleNamespace(headers={"X-Room-Token": "bad_prefix_tok"})) is None

    # Revoke invalidates immediately.
    assert svc.store.revoke_token("claude") is True
    assert svc.member_of(SimpleNamespace(headers={"X-Room-Token": tok})) is None


def test_router_defense_in_depth_auth(tmp_path):
    svc = RoomService(db_path=str(tmp_path / "room.db"))
    who_box = {"who": SimpleNamespace(kind="anon", person="", name="")}
    client = TestClient(_make_app(svc, who_box))

    # Anonymous gets 401 everywhere.
    assert client.get("/room").status_code == 401
    assert client.get("/api/aether/room/messages").status_code == 401
    assert client.get("/api/aether/room/members").status_code == 401

    # Invited guest gets 403 everywhere.
    who_box["who"] = SimpleNamespace(kind="guest", person="g:1", name="Maya")
    assert client.get("/room").status_code == 403
    assert client.get("/api/aether/room/messages").status_code == 403

    # Owner gets full access + token minting + member management.
    who_box["who"] = SimpleNamespace(kind="owner", person="master", name="Owner")
    r_page = client.get("/room")
    assert r_page.status_code == 200 and "Agent Room" in r_page.text
    r_mint = client.post("/api/aether/room/members/antigravity/token")
    assert r_mint.status_code == 200
    tok = r_mint.json()["token"]
    assert tok.startswith("room_")

    # Agent member with room_ token can read/post/presence even when who is anon, but gets 403 on owner-only routes.
    who_box["who"] = SimpleNamespace(kind="anon", person="", name="")
    hdr = {"Authorization": f"Bearer {tok}"}
    assert client.get("/room", headers=hdr).status_code == 200
    r_post = client.post("/api/aether/room/messages", headers=hdr, json={"text": "Here is an idea for you", "kind": "reply"})
    assert r_post.status_code == 200
    assert r_post.json()["message"]["sender"] == "antigravity"
    assert client.post("/api/aether/room/presence", headers=hdr).status_code == 200
    assert client.post("/api/aether/room/members/claude/token", headers=hdr).status_code == 403
    assert client.post("/api/aether/room/members", headers=hdr, json={
        "member_id": "x", "name": "X", "kind": "agent"
    }).status_code == 403

    # Bearer rac_ token without owner state is rejected (401).
    assert client.get("/api/aether/room/messages", headers={"Authorization": "Bearer rac_12345"}).status_code == 401


def test_post_helper_dispatch_no_code_prompt_and_daily_cap(tmp_path, monkeypatch):
    seen_payloads = []

    class FakeResp:
        status_code = 200
        def raise_for_status(self): pass
        def json(self):
            return {"choices": [{"message": {"content": "<think>hidden</think>Try grouping by neighbourhood first."}}]}

    def fake_post(url, headers=None, json=None, timeout=None):
        seen_payloads.append(json)
        return FakeResp()

    monkeypatch.setenv("OPENCODE_API_KEY", "test-key")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr("room.adapters.requests.post", fake_post)

    svc = RoomService(db_path=str(tmp_path / "room.db"))
    svc.store.update_member("claude_go", daily_cap=1)

    # First puzzled post triggers claude_go once and strips <think> tags.
    svc.post("I am puzzled how to rank local food deals fairly.", kind="puzzled", topic="deals", sync_helpers=True)
    assert len(seen_payloads) == 1
    sys_msg = seen_payloads[0]["messages"][0]["content"]
    assert "NEVER discuss Aether's source code" in sys_msg
    assert NO_CODE_SYSTEM_PROMPT.split("\n")[0] in sys_msg

    unread = svc.unread_for_aether(limit=5)
    assert len(unread) == 1
    assert unread[0]["sender"] == "claude_go"
    assert unread[0]["text"] == "Try grouping by neighbourhood first."
    assert "<think>" not in unread[0]["text"]

    # Second puzzled post hits daily_cap=1 -> no second model call.
    svc.post("Still puzzled about another ranking edge case.", kind="puzzled", sync_helpers=True)
    assert len(seen_payloads) == 1


def test_pluggable_harness_adapter_mention(tmp_path):
    calls = []
    def custom_harness(member, msg, recent):
        calls.append((member["member_id"], msg["text"]))
        return "Sandbox harness checked: feasible in 3 steps."

    svc = RoomService(db_path=str(tmp_path / "room.db"), adapters={"harness": custom_harness, "model": lambda *a: None})
    # Without @workhorse mention, workhorse (when_to_answer='mention') stays quiet.
    svc.post("Just thinking aloud about recipes.", kind="idea", sync_helpers=True)
    assert calls == []

    # With @workhorse mention, harness adapter runs!
    svc.post("Hey @workhorse could a headless check verify bus timings?", kind="idea", sync_helpers=True)
    assert len(calls) == 1 and calls[0][0] == "workhorse"
    unread = svc.unread_for_aether(limit=5)
    assert len(unread) == 1 and unread[0]["sender"] == "workhorse"


def test_unread_for_aether_non_destructive_and_mark_read(tmp_path):
    svc = RoomService(db_path=str(tmp_path / "room.db"), adapters={"model": lambda *a: None, "harness": lambda *a: None})
    svc.post("Aether's own post", kind="idea", sender="aether", sender_kind="aether", trigger_helpers=False)
    m1 = svc.post("First helper reply", kind="reply", sender="claude", sender_kind="agent", trigger_helpers=False)
    m2 = svc.post("Second helper reply", kind="reply", sender="antigravity", sender_kind="agent", trigger_helpers=False)

    # Repeated peeks do NOT mark read.
    u1 = svc.unread_for_aether(limit=5)
    u2 = svc.unread_for_aether(limit=5)
    assert [m["id"] for m in u1] == [m1["id"], m2["id"]]
    assert [m["id"] for m in u2] == [m1["id"], m2["id"]]

    # Partial mark_read leaves newer message unread.
    assert svc.mark_read(m1["id"]) == 1
    assert [m["id"] for m in svc.unread_for_aether(limit=5)] == [m2["id"]]
    assert svc.mark_read(m2["id"]) == 1
    assert svc.unread_for_aether(limit=5) == []


def test_heartbeat_reads_room_in_free_time_and_marks_only_on_success(tmp_path, monkeypatch):
    import numpy as np
    class TinyEmbedder:
        embedder_id = "tiny-room-v1"
        def embed(self, texts):
            out = []
            for t in texts:
                v = np.zeros(8, dtype=np.float32)
                v[abs(hash(t)) % 8] = 1.0
                out.append(v)
            return np.vstack(out)

    monkeypatch.setattr("mind.service.get_embedder", lambda: TinyEmbedder())
    mind = MindService(db_path=str(tmp_path / "mind.db"), llm=None)
    room_svc = RoomService(db_path=str(tmp_path / "room.db"), adapters={"model": lambda *a: None, "harness": lambda *a: None})
    reply = room_svc.post("Consider caching weather responses for 15 minutes.", kind="reply",
                          sender="claude", sender_kind="agent", topic="weather", trigger_helpers=False)

    seen_prompts = []
    should_fail = [True]

    def fake_llm(messages, **kw):
        seen_prompts.append(messages[-1]["content"])
        if should_fail[0]:
            return {"success": False, "error": "timeout"}
        return {"success": True, "content": "Caching weather for 15 minutes makes sense.\nPROGRESS: yes", "model": "test"}

    from core.thought_trace_store import ThoughtTraceStore
    from mind.chains import ChainStore
    from explorer.ledger import GoalLedger

    hb = ConsciousHeartbeatEngine(
        telemetry_bus=SimpleNamespace(emit=lambda *a, **k: None),
        ledger=GoalLedger(str(tmp_path / "ledger.db"), TinyEmbedder.embedder_id),
        mind=mind,
        llm=fake_llm,
        clock=lambda: 5000.0,
        trace_store=ThoughtTraceStore(str(tmp_path / "traces.db")),
        judge=lambda *a, **k: {"verdict": "progress", "reason": "good"},
        chains=True,
        chain_store=ChainStore(str(tmp_path / "chains.db")),
        summary_llm=lambda *a, **k: {},
        room=room_svc,
    )

    chain = hb._room_chain()
    assert chain is not None and chain.kind == "room"

    # Failed LLM call MUST NOT mark the room message read!
    assert hb._step_v2(chain) is None
    assert "<agent_room_replies>" in seen_prompts[0]
    assert "caching weather" in seen_prompts[0]
    assert len(room_svc.unread_for_aether(limit=5)) == 1

    # Successful LLM call marks read up to reply["id"].
    should_fail[0] = False
    thought = hb._step_v2(chain)
    assert thought is not None and "Caching weather" in thought
    assert room_svc.unread_for_aether(limit=5) == []
    assert reply["id"] == chain.seed["room_up_to"]
