"""A timed-out model isn't retried on its mirror URL (the same server); a refused connection still is."""
import json
import socket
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


class _Prov:
    usable, key, timeout, headers = True, None, None, {}

    def __init__(self, urls):
        self.urls = urls


@pytest.fixture
def world(tmp_path, monkeypatch):
    def use(failure):
        path = tmp_path / "routes.json"
        path.write_text(json.dumps({"providers": {}, "routes": {"thought": ["omniroute:slow", "groq:fast"]}}))
        routes = Routes(path)
        provs = {"omniroute": _Prov(["http://local", "http://public"]), "groq": _Prov(["http://groq"])}
        monkeypatch.setattr(routes, "providers", lambda: provs)
        monkeypatch.setattr(omniroute_client, "get_routes", lambda: routes)
        monkeypatch.setattr(llm_status, "STATUS_PATH", tmp_path / "status.json")
        llm_status._cache.update(mtime=None, marks={})
        called = []

        def answer(req, timeout, **kw):
            called.append(req.full_url)
            if json.loads(req.data)["model"] == "slow":
                raise failure
            return _Resp({"choices": [{"message": {"content": "Thought."}, "finish_reason": "stop"}]})

        monkeypatch.setattr(omniroute_client.urllib.request, "urlopen", answer)
        return called
    return use


def test_a_timeout_moves_on_without_waiting_on_the_mirror(world):
    called = world(socket.timeout("timed out"))
    res, _ = omniroute_client._gateway([{"role": "user", "content": "hi"}], 0.1, 50, 5.0, None, "thought")
    assert res["model"] == "groq:fast"
    assert called == ["http://local", "http://groq"]


def test_a_connect_timeout_wrapped_by_urllib_also_moves_on(world):
    called = world(urllib.error.URLError(TimeoutError("timed out")))
    omniroute_client._gateway([{"role": "user", "content": "hi"}], 0.1, 50, 5.0, None, "thought")
    assert called == ["http://local", "http://groq"]


def test_a_refused_connection_still_tries_the_mirror(world):
    called = world(urllib.error.URLError(ConnectionRefusedError("refused")))
    omniroute_client._gateway([{"role": "user", "content": "hi"}], 0.1, 50, 5.0, None, "thought")
    assert called == ["http://local", "http://public", "http://groq"]
