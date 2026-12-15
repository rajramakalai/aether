"""Unit tests for shared.opencode_client routing, key resolution, and error handling."""

import json
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

SUITE_ROOT = Path(__file__).resolve().parents[2]
if str(SUITE_ROOT) not in sys.path:
    sys.path.insert(0, str(SUITE_ROOT))

from shared import opencode_client as oc  # noqa: E402


def test_resolve_api_key_prefers_explicit_then_vault_then_auth_json(tmp_path, monkeypatch):
    auth_file = tmp_path / "auth.json"
    auth_file.write_text(json.dumps({"opencode-go": {"type": "api", "key": "oc_from_file"}}), encoding="utf-8")

    monkeypatch.setenv("OPENCODE_API_KEY", "oc_from_env")
    assert oc.resolve_api_key("oc_explicit", auth_json_path=auth_file) == "oc_explicit"
    assert oc.resolve_api_key(auth_json_path=auth_file) == "oc_from_env"

    monkeypatch.delenv("OPENCODE_API_KEY", raising=False)
    with patch("shared.opencode_client.vault_token", return_value=""):
        assert oc.resolve_api_key(auth_json_path=auth_file) == "oc_from_file"


def test_resolve_api_key_ignores_public_placeholder(tmp_path, monkeypatch):
    auth_file = tmp_path / "auth.json"
    auth_file.write_text(json.dumps({"opencode": {"type": "api", "key": "public"}}), encoding="utf-8")
    monkeypatch.delenv("OPENCODE_API_KEY", raising=False)
    with patch("shared.opencode_client.vault_token", return_value=""):
        assert oc.resolve_api_key(auth_json_path=auth_file) == ""


def test_chat_routes_go_with_session_header_and_free_to_bridge():
    calls = []

    def fake_req(self, url, payload=None, headers=None, timeout=None):
        calls.append((url, payload, headers))
        return {"choices": [{"message": {"content": "OK"}}]}

    client = oc.OpenCodeClient(api_key="oc_test_key", bridge_url="http://127.0.0.1:4095/v1", session_id="ses_fixed")
    with patch.object(oc.OpenCodeClient, "_request_json", fake_req):
        reply_go = client.chat_text("opencode-go:glm-5.3-flash", [{"role": "user", "content": "hi"}])
        reply_free = client.chat_text("nemotron-3.5-lightning-free", [{"role": "user", "content": "hi"}])

    assert reply_go == "OK"
    assert reply_free == "OK"
    assert calls[0][0] == "https://opencode.ai/inference/go/openai/v1/chat/completions"
    assert calls[0][1]["model"] == "glm-5.3-flash"
    assert calls[0][2]["Authorization"] == "Bearer oc_test_key"
    assert calls[0][2]["x-opencode-session"] == "ses_fixed"

    assert calls[1][0] == "http://127.0.0.1:4095/v1/chat/completions"
    assert calls[1][1]["model"] == "nemotron-3.5-lightning-free"
    assert calls[1][2] is None


def test_tools_route_shared_free_model_to_go_and_reject_explicit_free():
    calls = []

    def fake_req(self, url, payload=None, headers=None, timeout=None):
        calls.append((url, payload))
        return {"choices": [{"message": {"content": None, "tool_calls": [{"id": "t1"}]}}]}

    client = oc.OpenCodeClient(api_key="oc_test_key")
    tools = [{"type": "function", "function": {"name": "ping", "parameters": {"type": "object", "properties": {}}}}]

    with patch.object(oc.OpenCodeClient, "_request_json", fake_req):
        res = client.chat("muse-ember-1.1-free", [{"role": "user", "content": "ping"}], tools=tools)
    assert res["choices"][0]["message"]["tool_calls"][0]["id"] == "t1"
    assert calls[0][0] == "https://opencode.ai/inference/go/openai/v1/chat/completions"

    with pytest.raises(ValueError, match="does not support tool calls"):
        client.chat("nemotron-3.5-lightning-free", [{"role": "user", "content": "ping"}], mode="free", tools=tools)


def test_embed_and_decide_endpoints():
    calls = []

    def fake_req(self, url, payload=None, headers=None, timeout=None):
        calls.append((url, payload))
        if url.endswith("/embeddings"):
            return {"data": [{"index": 1, "embedding": [0.3, 0.4]}, {"index": 0, "embedding": [0.1, 0.2]}]}
        return {"answers": {"ok": {"type": "noul", "noul": 0.99}}}

    client = oc.OpenCodeClient(api_key="oc_test_key")
    with patch.object(oc.OpenCodeClient, "_request_json", fake_req):
        vecs = client.embed(["first", "second"], model="qwen3-embedding-8b")
        d_go = client.decide("state", {"ok": {"type": "noul", "instructions": "?"}}, model="jev-1.14")
        d_free = client.decide("state", {"ok": {"type": "noul", "instructions": "?"}}, model="jev-1.13-free")

    assert vecs == [[0.1, 0.2], [0.3, 0.4]]
    assert calls[0][0] == "https://opencode.ai/inference/go/openai/v1/embeddings"
    assert calls[1][0] == "https://opencode.ai/inference/go/systemone/v1/systemone"
    assert calls[2][0] == "https://opencode.ai/inference/systemone/v1/systemone"
    assert d_go["answers"]["ok"]["noul"] == 0.99
    assert d_free["answers"]["ok"]["noul"] == 0.99


def test_extract_text_handles_reasoning_fallback():
    assert oc.extract_text({"choices": [{"message": {"content": "hello", "reasoning": "think"}}]}) == "hello"
    assert oc.extract_text({"choices": [{"message": {"content": "", "reasoning_content": "thought"}}]}) == "thought"
    assert oc.extract_text({"choices": []}) == ""
