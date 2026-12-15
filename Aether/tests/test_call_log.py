"""The permanent call log (doc 09): one row per request sent, with rate-limit headers, no message text, never overwritten."""
import io
import json
import sqlite3
import urllib.error

from core import call_log, omniroute_client
from core.llm_routes import Routes
from shared import llm_status


class _Resp:
    def __init__(self, body, headers=None):
        self.body, self.headers, self.status = json.dumps(body).encode(), headers or {}, 200

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def read(self):
        return self.body


def _rows(path):
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    return [dict(r) for r in conn.execute("SELECT * FROM calls ORDER BY id")]


def _world(tmp_path, monkeypatch, route, answer):
    path = tmp_path / "routes.json"
    path.write_text(json.dumps({"providers": {"omniroute": {"keyless": True}, "groq": {"keyless": True},
                                              "mistral": {"keyless": True}},
                                "routes": {"thought": route}}))
    monkeypatch.setattr(omniroute_client, "get_routes", lambda: Routes(path))
    monkeypatch.setattr(llm_status, "STATUS_PATH", tmp_path / "status.json")
    llm_status._cache.update(mtime=None, marks={})
    monkeypatch.setattr(omniroute_client.urllib.request, "urlopen", answer)


def test_each_request_sent_is_one_row_with_its_limits_and_no_text(tmp_path, monkeypatch, calls_are_logged_to_a_test_log):
    def answer(req, timeout, **kw):
        if json.loads(req.data)["model"] == "a":
            raise urllib.error.HTTPError(req.full_url, 429, "Too Many", {"Retry-After": "7", "X-Other": "x"},
                                         io.BytesIO(b"slow down"))
        return _Resp({"choices": [{"message": {"content": "A secret thought."}, "finish_reason": "stop"}],
                      "usage": {"prompt_tokens": 15, "completion_tokens": 4}},
                     {"x-ratelimit-remaining-requests": "999", "x-ratelimit-reset-tokens": "150ms", "Server": "cf"})
    _world(tmp_path, monkeypatch, ["mistral:a", "mistral:b", "omniroute:c"], answer)
    omniroute_client.call_llm_gateway([{"role": "user", "content": "private words"}], role="thought")

    rows = _rows(calls_are_logged_to_a_test_log)
    assert [(r["provider"], r["model"], r["result"], r["http_status"]) for r in rows] == [
        ("mistral", "a", "HTTP 429", 429), ("omniroute", "c", "answered", 200)]   # mistral:b was skipped, nothing sent
    assert json.loads(rows[0]["limits"]) == {"retry-after": "7"}
    assert json.loads(rows[1]["limits"]) == {"x-ratelimit-remaining-requests": "999", "x-ratelimit-reset-tokens": "150ms"}
    assert (rows[1]["tokens_in"], rows[1]["tokens_out"], rows[1]["pool"], rows[1]["role"]) == (15, 4, "mental", "thought")
    assert rows[0]["tokens_in"] is None                       # not reported, so not counted
    dump = json.dumps(rows)
    assert "private words" not in dump and "secret thought" not in dump


def test_a_router_names_the_real_provider_and_model(tmp_path, monkeypatch, calls_are_logged_to_a_test_log):
    def answer(req, timeout, **kw):
        return _Resp({"choices": [{"message": {"content": "Fine."}, "finish_reason": "stop"}]},
                     {"X-OmniRoute-Provider": "openrouter", "X-OmniRoute-Model": "nemotron:free"})
    _world(tmp_path, monkeypatch, ["omniroute:free-models"], answer)
    omniroute_client.call_llm_gateway([{"role": "user", "content": "hi"}], role="thought")
    row = _rows(calls_are_logged_to_a_test_log)[0]
    assert (row["provider"], row["upstream"], row["model"], row["served_model"]) == (
        "omniroute", "openrouter", "free-models", "nemotron:free")


def test_rows_are_kept_not_overwritten(calls_are_logged_to_a_test_log):
    for i in range(30):
        call_log.log(provider="groq", model="m", role="forebrain", result="answered", at=1_700_000_000 + i)
    rows = _rows(calls_are_logged_to_a_test_log)
    assert len(rows) == 30 and rows[0]["day"] == "2023-11-14" and rows[0]["pool"] == "physical"


def test_an_unknown_role_has_an_unknown_pool():
    assert call_log.pool_of("something new") == "unknown"
    assert call_log.pool_of("speech") == "physical" and call_log.pool_of("decision") == "shared"


def test_a_broken_log_never_breaks_the_call(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(call_log, "DB_PATH", tmp_path)          # a folder, so it cannot be opened as a database
    call_log.log(provider="groq", role="thought", result="answered")
    assert "could not log" in capsys.readouterr().out


def test_the_report_counts_by_provider_and_role(calls_are_logged_to_a_test_log):
    import importlib.util
    from pathlib import Path
    path = Path(__file__).resolve().parent.parent / "scripts" / "call_report.py"
    spec = importlib.util.spec_from_file_location("call_report", path)
    call_report = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(call_report)
    call_log.log(provider="groq", model="m", role="forebrain", result="answered", at=1_700_000_000, tokens_in=10,
                 tokens_out=2, latency_ms=100.0, limits={"x-ratelimit-remaining-requests": "998"})
    call_log.log(provider="groq", model="m", role="thought", result="HTTP 429", at=1_700_000_100, http_status=429)
    text = call_report.report(calls_are_logged_to_a_test_log, "2023-11-14")
    assert "groq" in text and "forebrain" in text and "x-ratelimit-remaining-requests: 998" in text
    assert "429" in text


def test_each_edge_tts_attempt_is_logged_as_speech(monkeypatch, calls_are_logged_to_a_test_log):
    import asyncio
    import server
    from tests.test_server_endpoints import _edge_attempts
    monkeypatch.setattr(server, "EDGE_FIRST_AUDIO_TIMEOUT_S", 0.05)

    async def run():
        first, rest = await server._edge_first_audio(_edge_attempts("hang", "audio"), voice="en-US-AvaNeural")
        return first

    assert asyncio.run(run()) == b"one"
    rows = _rows(calls_are_logged_to_a_test_log)
    assert [(r["provider"], r["model"], r["role"], r["pool"], r["result"]) for r in rows] == [
        ("edge-tts", "en-US-AvaNeural", "speech", "physical", "no audio: TimeoutError"),
        ("edge-tts", "en-US-AvaNeural", "speech", "physical", "answered")]
