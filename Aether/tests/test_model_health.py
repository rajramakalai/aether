"""The gateway remembers, across calls, a model that just failed, and does not wait on it again while its route has
another (core/model_health.py; owner's ask 2026-11-23)."""
import io
import json
import socket
import urllib.error

from core import model_health, omniroute_client
from test_call_log import _Resp, _world


def _ok(text="Fine."):
    return _Resp({"choices": [{"message": {"content": text}, "finish_reason": "stop"}]})


def test_a_model_that_timed_out_is_not_waited_on_in_the_next_call(tmp_path, monkeypatch):
    sent = []

    def answer(req, timeout, **kw):
        model = json.loads(req.data)["model"]
        sent.append(model)
        if model == "slow":
            raise socket.timeout("timed out")
        return _ok()
    _world(tmp_path, monkeypatch, ["omniroute:slow", "groq:quick"], answer)
    ask = lambda: omniroute_client.call_llm_gateway([{"role": "user", "content": "hi"}], role="thought")
    assert ask()["model"] == "groq:quick" and sent == ["slow", "quick"]
    assert ask()["model"] == "groq:quick" and sent == ["slow", "quick", "quick"]      # not waited on again
    assert model_health.benched("omniroute:slow")[1] == "unreachable"


def test_a_429_benches_the_whole_provider_for_its_retry_after(tmp_path, monkeypatch):
    sent = []

    def answer(req, timeout, **kw):
        model = json.loads(req.data)["model"]
        sent.append(model)
        if model == "a":
            raise urllib.error.HTTPError(req.full_url, 429, "Too Many", {"Retry-After": "30"}, io.BytesIO(b""))
        return _ok()
    _world(tmp_path, monkeypatch, ["mistral:a", "mistral:b", "omniroute:c"], answer)
    ask = lambda: omniroute_client.call_llm_gateway([{"role": "user", "content": "hi"}], role="thought")
    ask()
    ask()
    assert sent == ["a", "c", "c"]
    left, why = model_health.benched("mistral")
    assert why == "429" and 25 < left <= 30


def test_when_every_model_is_benched_they_are_tried_as_before(tmp_path, monkeypatch):
    model_health.note("omniroute:only", {"result": "unreachable"})
    _world(tmp_path, monkeypatch, ["omniroute:only"], lambda req, timeout, **kw: _ok())
    res = omniroute_client.call_llm_gateway([{"role": "user", "content": "hi"}], role="thought")
    assert res["model"] == "omniroute:only" and model_health.benched("omniroute:only") is None   # answered: forgotten


def test_failures_in_a_row_bench_for_longer_and_an_odd_reply_benches_nothing():
    now = 1000.0
    for _ in range(3):
        model_health.note("m", {"result": "unreachable"}, now=now)
    assert model_health.benched("m", now=now)[0] == 480.0                      # 2 min, 4 min, 8 min
    model_health.note("x", {"result": "answered, but not as valid JSON", "status": 200}, now=now)
    model_health.note("y", {"result": "HTTP 413", "status": 413}, now=now)
    assert model_health.benched("x", now=now) is None and model_health.benched("y", now=now) is None
    model_health.note("p", {"result": "HTTP 402", "status": 402}, now=now)
    assert model_health.benched("p", now=now) == (1800.0, "HTTP 402")
