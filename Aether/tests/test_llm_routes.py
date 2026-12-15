"""Every LLM pass asks for a role; llm_routes.json decides which provider:model refs serve it."""
import json
import re
import sys
import urllib.error
from pathlib import Path

import pytest

AETHER_DIR = Path(__file__).resolve().parent.parent
if str(AETHER_DIR) not in sys.path:
    sys.path.insert(0, str(AETHER_DIR))

from core import llm_routes, omniroute_client
from core.llm_routes import Routes, default_route
from core.omniroute_client import call_llm_gateway, call_llm_gateway_json


class _Resp:
    def __init__(self, body):
        self.body = json.dumps(body).encode()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def read(self):
        return self.body


def ok(text):
    return {"choices": [{"message": {"content": text}, "finish_reason": "stop"}]}


@pytest.fixture()
def routes(tmp_path, monkeypatch):
    path = tmp_path / "routes.json"

    def use(data):
        path.write_text(json.dumps(data), encoding="utf-8")
        r = Routes(path)
        monkeypatch.setattr(omniroute_client, "get_routes", lambda: r)
        return r
    return use


@pytest.fixture()
def wire(monkeypatch):
    """Records each request and answers from a script keyed by (url, model)."""
    calls = []

    def install(answer):
        def fake(req, timeout, **kw):
            body = json.loads(req.data)
            calls.append({"url": req.full_url, "model": body["model"], "auth": req.headers.get("Authorization"),
                          "timeout": timeout})
            out = answer(req.full_url, body["model"])
            if isinstance(out, Exception):
                raise out
            return _Resp(out)
        monkeypatch.setattr(omniroute_client.urllib.request, "urlopen", fake)
        return calls
    return install


def http_error(code):
    return urllib.error.HTTPError("u", code, "err", {}, None)


def test_a_role_is_served_by_its_own_route_through_any_openai_compatible_provider(routes, wire):
    routes({"providers": {"local": {"url": "http://127.0.0.1:9999/v1/chat/completions", "keyless": True}},
            "routes": {"gate": ["local:tiny-3b"], "forebrain": "default"}})
    calls = wire(lambda url, model: ok("No."))
    res = call_llm_gateway([{"role": "user", "content": "complaint?"}], role="gate", timeout=4.0)
    assert res["success"] and res["model"] == "local:tiny-3b" and res["role"] == "gate"
    assert calls == [{"url": "http://127.0.0.1:9999/v1/chat/completions", "model": "tiny-3b", "auth": None, "timeout": 4.0}]


def test_missing_or_default_roles_use_the_config_cascade_and_aliases_resolve(routes):
    r = routes({"routes": {"forebrain": "default", "thought": "forebrain", "loop": "loop"}})
    assert r.route("forebrain") == r.route("summarizer") == r.route("thought") == r.route("loop") == default_route()
    assert default_route()[0].startswith("omniroute:")
    r2 = routes({"routes": {"default": ["groq:a", "gemini:b"], "thought": "default"}})
    assert r2.route("thought") == ["groq:a", "gemini:b"]


def test_a_throttled_provider_is_skipped_for_the_rest_of_the_call(routes, wire, monkeypatch):
    monkeypatch.setattr(llm_routes.config, "GROQ_API_KEY", "gk", raising=False)
    monkeypatch.setattr(llm_routes.config, "MISTRAL_API_KEY", "mk", raising=False)
    routes({"routes": {"gate": ["mistral:m1", "mistral:m2", "groq:m3"]}})
    calls = wire(lambda url, model: http_error(429) if "mistral" in url else ok("Fine."))
    res = call_llm_gateway([{"role": "user", "content": "x"}], role="gate")
    assert res["model"] == "groq:m3" and [c["model"] for c in calls] == ["m1", "m3"]
    assert calls[0]["auth"] == "Bearer mk" and calls[1]["auth"] == "Bearer gk"


def test_an_unreachable_endpoint_falls_back_to_its_mirror_but_an_answering_one_does_not(routes, wire):
    routes({"providers": {"p": {"url": "http://a/v1/chat/completions", "fallback_urls": ["http://b/v1/chat/completions"],
                                "keyless": True}},
            "routes": {"r": ["p:m1", "p:m2"]}})
    calls = wire(lambda url, model: OSError("down") if url.startswith("http://a") else ok("Here."))
    assert call_llm_gateway([{"role": "user", "content": "x"}], role="r")["model"] == "p:m1"
    assert [c["url"][:8] for c in calls] == ["http://a", "http://b"]
    calls = wire(lambda url, model: http_error(500) if model == "m1" else ok("Here."))
    calls.clear()
    assert call_llm_gateway([{"role": "user", "content": "x"}], role="r")["model"] == "p:m2"
    assert [(c["url"][:8], c["model"]) for c in calls] == [("http://a", "m1"), ("http://a", "m2")]


def test_a_provider_without_a_key_is_skipped_and_nothing_answering_is_a_clean_failure(routes, wire, monkeypatch):
    monkeypatch.setattr(llm_routes.config, "NVIDIA_API_KEY", "", raising=False)
    monkeypatch.delenv("NVIDIA_API_KEY", raising=False)
    routes({"routes": {"r": ["nvidia:m1", "unknown:m2"]}})
    calls = wire(lambda url, model: ok("never"))
    res = call_llm_gateway([{"role": "user", "content": "x"}], role="r")
    assert not res["success"] and res["model"] == "offline" and calls == []


def test_the_routes_file_is_reread_when_it_changes(tmp_path):
    path = tmp_path / "routes.json"
    path.write_text(json.dumps({"routes": {"gate": ["a:1"]}}), encoding="utf-8")
    r = Routes(path)
    assert r.route("gate") == ["a:1"]
    import os, time
    path.write_text(json.dumps({"routes": {"gate": ["b:2"]}}), encoding="utf-8")
    os.utime(path, (time.time() + 5, time.time() + 5))
    assert r.route("gate") == ["b:2"]


def test_no_pass_calls_a_provider_directly_or_without_a_role():
    """Only the gateway and the routes module know providers; every gateway call says what it is for."""
    files = [p for d in ("core", "mind", "explorer") for p in (AETHER_DIR / d).glob("*.py")] + [AETHER_DIR / "server.py"]
    direct, roleless = [], []
    for p in files:
        if p.name in ("llm_routes.py", "omniroute_client.py"):
            continue
        src = p.read_text(encoding="utf-8")
        if re.search(r"api\.groq\.com|generativelanguage\.googleapis|integrate\.api\.nvidia|api\.mistral\.ai|openrouter\.ai", src):
            direct.append(p.name)
        for m in re.finditer(r"call_llm_gateway(?:_json)?\(", src):
            call = src[m.start():src.find(")", src.find("timeout", m.start())) + 1]
            if "role=" not in call:
                roleless.append(f"{p.name}:{src.count(chr(10), 0, m.start()) + 1}")
    assert direct == [] and roleless == []


# ---- every call is traced ----------------------------------------------------------------------------------
def _traced(store):
    from core import call_trace
    assert call_trace.flush()
    return [store.get_trace_by_id(t["trace_id"]) for t in store.get_recent_traces(limit=50)["traces"]]


def test_every_call_is_traced_with_each_model_tried_and_how_it_went(routes, wire, monkeypatch,
                                                                    calls_are_traced_to_a_test_store):
    monkeypatch.setattr(llm_routes.config, "GROQ_API_KEY", "gk", raising=False)
    monkeypatch.setattr(llm_routes.config, "MISTRAL_API_KEY", "mk", raising=False)
    routes({"providers": {"p": {"url": "http://a/v1/chat/completions", "keyless": True}},
            "routes": {"explorer": ["p:slow", "mistral:m1", "mistral:m2", "groq:m3"]}})
    wire(lambda url, model: TimeoutError("timed out") if model == "slow" else http_error(429) if "mistral" in url
         else ok('{"knows": "x"}'))
    parsed, res = call_llm_gateway_json([{"role": "user", "content": "plan it"}], role="explorer")
    assert parsed == {"knows": "x"}
    [t] = _traced(calls_are_traced_to_a_test_store)
    call = json.loads(t["llm_call"]) if isinstance(t["llm_call"], str) else t["llm_call"]
    assert t["category"] == "LLM_CALL" and t["model"] == "groq:m3" and "plan it" in json.dumps(t["conversation_chain"])
    assert [(a["ref"], a["result"]) for a in call["attempts"]] == [
        ("p:slow", "unreachable"), ("mistral:m1", "HTTP 429"),
        ("mistral:m2", "skipped: provider answered 429 earlier in this call"), ("groq:m3", "answered")]
    assert "timed out" in call["attempts"][0]["error"] and call["json_ok"] is True and call["role"] == "explorer"


def test_a_call_no_model_answers_and_a_reply_that_is_not_json_are_traced_as_failures(routes, wire,
                                                                                     calls_are_traced_to_a_test_store):
    routes({"providers": {"p": {"url": "http://a/v1/chat/completions", "keyless": True}}, "routes": {"r": ["p:m1"]}})
    wire(lambda url, model: http_error(503))
    assert not call_llm_gateway([{"role": "user", "content": "x"}], role="r")["success"]
    wire(lambda url, model: ok("Sure, here it is."))
    assert call_llm_gateway_json([{"role": "user", "content": "y"}], role="r")[0] is None
    traces = {t["thought"]: t for t in _traced(calls_are_traced_to_a_test_store)}
    assert "r: no model answered (p:m1 HTTP 503)" in traces
    assert "r: answered by p:m1, but not as valid JSON" in traces


def test_tracing_never_holds_up_a_call(monkeypatch):
    from core import call_trace
    slow = []

    class SlowStore:
        def record_trace(self, **kw):
            import time as t
            t.sleep(0.5)
            slow.append(kw)

    monkeypatch.setattr(call_trace, "_store", SlowStore())
    import time as t
    t0 = t.time()
    for _ in range(5):
        call_trace.record(call_trace.LLM_CALL, role="r", ok=True, summary="s")
    assert t.time() - t0 < 0.2                      # queued, not written, before returning
    assert call_trace.flush(5.0) and len(slow) == 5


def test_a_model_that_does_not_answer_in_json_is_passed_over_once(routes, wire, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "k")
    routes({"routes": {"explorer": ["groq:prose", "groq:json", "groq:unused"]}})
    calls = wire(lambda url, model: ok("I looked into it and it seems fine.") if model == "prose" else ok('{"a": 1}'))
    parsed, res = call_llm_gateway_json([{"role": "user", "content": "q"}], role="explorer")
    assert parsed == {"a": 1} and res["model"] == "groq:json" and [c["model"] for c in calls] == ["prose", "json"]
