"""A 429 through a router (OmniRoute) skips only that model; a 429 from a direct provider skips all its models."""
import io
import json
import urllib.error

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
    def use(route, limited):
        path = tmp_path / "routes.json"
        path.write_text(json.dumps({"providers": {"omniroute": {"keyless": True}, "groq": {"keyless": True},
                                                  "mistral": {"keyless": True}},
                                    "routes": {"verifier": route}}))
        monkeypatch.setattr(omniroute_client, "get_routes", lambda: Routes(path))
        monkeypatch.setattr(llm_status, "STATUS_PATH", tmp_path / "status.json")
        llm_status._cache.update(mtime=None, marks={})
        called = []

        def answer(req, timeout, **kw):
            model = json.loads(req.data)["model"]
            called.append(model)
            if model in limited:
                raise urllib.error.HTTPError(req.full_url, 429, "Too Many Requests", {}, io.BytesIO(b"rate limited"))
            return _Resp({"choices": [{"message": {"content": "Checked."}, "finish_reason": "stop"}]})

        monkeypatch.setattr(omniroute_client.urllib.request, "urlopen", answer)
        return called
    return use


def test_a_limited_router_model_does_not_stop_the_routers_other_models(world):
    called = world(["omniroute:gemini/a", "omniroute:gemini/b", "groq:c"], limited={"gemini/a"})
    res, attempts = omniroute_client._gateway([{"role": "user", "content": "hi"}], 0.1, 50, 5.0, None, "verifier")
    assert res["model"] == "omniroute:gemini/b"
    assert called == ["gemini/a", "gemini/b"]


def test_a_limited_direct_provider_still_skips_its_other_models(world):
    called = world(["mistral:c", "mistral:d", "omniroute:gemini/b"], limited={"c"})
    res, attempts = omniroute_client._gateway([{"role": "user", "content": "hi"}], 0.1, 50, 5.0, None, "verifier")
    assert res["model"] == "omniroute:gemini/b"
    assert attempts[1] == {"ref": "mistral:d", "result": "skipped: provider answered 429 earlier in this call"}
    assert called == ["c", "gemini/b"]


def test_groq_limits_each_model_on_its_own(world):
    called = world(["groq:c", "groq:d", "omniroute:gemini/b"], limited={"c"})
    res, attempts = omniroute_client._gateway([{"role": "user", "content": "hi"}], 0.1, 50, 5.0, None, "verifier")
    assert res["model"] == "groq:d" and called == ["c", "d"]


def test_the_same_limited_router_model_is_not_retried_in_one_call(world):
    called = world(["omniroute:gemini/a", "omniroute:gemini/a"], limited={"gemini/a"})
    res, _ = omniroute_client._gateway([{"role": "user", "content": "hi"}], 0.1, 50, 5.0, None, "verifier")
    assert not res["success"] and called == ["gemini/a"]


def test_her_verifier_uses_only_free_routes():
    from pathlib import Path
    routes = json.loads((Path(__file__).resolve().parent.parent / "llm_routes.json").read_text(encoding="utf-8"))["routes"]
    assert not any(r.startswith("gemini-paid:") for r in routes["verifier"])
