"""A reply that is the model's reasoning is never used, and a provider's extra request fields reach every call (2026-12-10)."""
import json

import pytest

from core import model_health, omniroute_client
from core.llm_routes import Routes
from shared import llm_status


class _Resp:
    def __init__(self, body):
        self.body = json.dumps(body).encode()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def read(self):
        return self.body


@pytest.fixture
def world(tmp_path, monkeypatch):
    def use(route, replies, providers=None):
        path = tmp_path / "routes.json"
        path.write_text(json.dumps({"providers": providers or {"groq": {"keyless": True}, "mistral": {"keyless": True}},
                                    "routes": {"forebrain": route}}))
        monkeypatch.setattr(omniroute_client, "get_routes", lambda: Routes(path))
        monkeypatch.setattr(llm_status, "STATUS_PATH", tmp_path / "status.json")
        llm_status._cache.update(mtime=None, marks={})
        monkeypatch.setattr(model_health, "benched", lambda ref: None)
        sent = []

        def answer(req, timeout, **kw):
            body = json.loads(req.data)
            sent.append(body)
            return _Resp({"choices": [{"message": {"content": replies[body["model"]]}, "finish_reason": "stop"}]})

        monkeypatch.setattr(omniroute_client.urllib.request, "urlopen", answer)
        return sent
    return use


def test_a_reply_that_is_the_models_reasoning_goes_to_the_next_model(world):
    world(["groq:small", "mistral:next"], {"small": "thought\nThe user is asking about my day.\nPlan: be brief.Well... fine.",
                                           "next": "It's been a slow, good morning."})
    res, attempts = omniroute_client._gateway([{"role": "user", "content": "how was your day"}], 0.6, 50, 5.0, None, "forebrain")
    assert res["content"] == "It's been a slow, good morning."
    assert attempts[0]["result"] == "its reasoning came out as the reply"


def test_a_reply_that_opens_with_a_think_block_goes_to_the_next_model(world):
    world(["groq:small", "mistral:next"], {"small": "<think>He wants a short answer.</think>Fine, thanks.",
                                           "next": "Fine, thanks for asking."})
    res, attempts = omniroute_client._gateway([{"role": "user", "content": "how are you"}], 0.6, 50, 5.0, None, "forebrain")
    assert res["content"] == "Fine, thanks for asking."
    assert attempts[0]["result"] == "its reasoning came out as the reply"


def test_a_reply_with_only_reasoning_and_no_words_goes_to_the_next_model(world, monkeypatch):
    world(["groq:small", "mistral:next"], {})
    said = {"small": {"content": "", "reasoning_content": "The user is asking about my day. I should say it was calm."},
            "next": {"content": "Calm, mostly."}}
    monkeypatch.setattr(omniroute_client.urllib.request, "urlopen", lambda req, timeout, **kw: _Resp(
        {"choices": [{"message": said[json.loads(req.data)["model"]], "finish_reason": "stop"}]}))
    res, attempts = omniroute_client._gateway([{"role": "user", "content": "how was your day"}], 0.6, 50, 5.0, None, "forebrain")
    assert res["content"] == "Calm, mostly." and attempts[0]["result"] == "empty reply"


def test_a_reply_that_only_mentions_a_thought_is_kept(world):
    world(["groq:small"], {"small": "Thought about it more: I'd pick Go."})
    res, _ = omniroute_client._gateway([{"role": "user", "content": "rust or go"}], 0.6, 50, 5.0, None, "forebrain")
    assert res["content"] == "Thought about it more: I'd pick Go."


def test_a_providers_body_reaches_its_requests_only(world):
    sent = world(["gemini-paid:flash", "groq:small"], {"flash": "", "small": "Hi."},
                 providers={"gemini-paid": {"url": "http://x/v1/chat/completions", "keyless": True,
                                            "body": {"reasoning_effort": "none"}},
                            "groq": {"keyless": True}})
    omniroute_client._gateway([{"role": "user", "content": "hi"}], 0.6, 50, 5.0, None, "forebrain")
    assert sent[0]["reasoning_effort"] == "none" and "reasoning_effort" not in sent[1]
