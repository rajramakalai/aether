"""A provider marked expired on the LLM Quota page is passed over without being called."""
import json
from pathlib import Path

import pytest

from core import omniroute_client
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
    routes = tmp_path / "routes.json"
    routes.write_text(json.dumps({"providers": {"groq": {"keyless": True}, "mistral": {"keyless": True}}, "routes": {"gate": ["groq:a", "mistral:b"]}}))
    monkeypatch.setattr(omniroute_client, "get_routes", lambda: Routes(routes))
    monkeypatch.setattr(llm_status, "STATUS_PATH", tmp_path / "status.json")
    llm_status._cache.update(mtime=None, marks={})
    called = []

    def answer(req, timeout, **kw):
        called.append(req.full_url)
        return _Resp({"choices": [{"message": {"content": "A real answer."}, "finish_reason": "stop"}]})

    monkeypatch.setattr(omniroute_client.urllib.request, "urlopen", answer)
    return tmp_path, called


def test_a_marked_provider_is_not_called_and_the_next_answers(world):
    tmp, called = world
    (tmp / "status.json").write_text(json.dumps({"groq": {"until": None}}))
    res, attempts = omniroute_client._gateway([{"role": "user", "content": "hi"}], 0.1, 50, 5.0, None, "gate")
    assert res["model"] == "mistral:b"
    assert attempts[0] == {"ref": "groq:a", "result": "skipped: marked expired"}
    assert len(called) == 1 and "mistral" in called[0]


def test_nothing_marked_changes_nothing(world):
    res, _ = omniroute_client._gateway([{"role": "user", "content": "hi"}], 0.1, 50, 5.0, None, "gate")
    assert res["model"] == "groq:a"


def test_her_real_routes_keep_the_paid_key_last():
    path = Path(__file__).resolve().parent.parent / "llm_routes.json"
    routes = json.loads(path.read_text(encoding="utf-8"))["routes"]
    for name, route in routes.items():
        if isinstance(route, list) and any(r.startswith("gemini-paid:") for r in route):
            assert route[-1].startswith("gemini-paid:"), name
    assert routes["verifier"][0].startswith("omniroute:gemini/") and routes["background"][0] == "omniroute:free-models"


def test_when_every_provider_is_marked_she_says_no_model_answered(world):
    tmp, called = world
    (tmp / "status.json").write_text(json.dumps({"groq": {"until": None}, "mistral": {"until": None}}))
    res, attempts = omniroute_client._gateway([{"role": "user", "content": "hi"}], 0.1, 50, 5.0, None, "gate")
    assert not res["success"] and not called and len(attempts) == 2
