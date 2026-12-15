"""The VM's use of the workstation's GPU helper (core/gpu_helper_client.py, mind/embedder.py, server.py /tts)."""
import base64

import numpy as np
import pytest

from core import gpu_helper_client
from core.gpu_helper_client import GpuHelper
from mind.embedder import HelperFirstEmbedder

EMBEDDER_ID = "local:google/embeddinggemma-2"


class FakeResponse:
    def __init__(self, body=None, content=b"", status=200):
        self._body, self.content, self.status_code = body, content, status

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def json(self):
        return self._body


def vectors_body(vecs, embedder_id=EMBEDDER_ID):
    return {"embedder_id": embedder_id, "dim": vecs.shape[1],
            "vectors": base64.b64encode(vecs.astype("<f4").tobytes()).decode()}


class LocalStub:
    embedder_id = EMBEDDER_ID
    dim = 4

    def __init__(self):
        self.calls = 0

    def embed(self, texts):
        self.calls += 1
        return np.zeros((len(texts), 4), dtype=np.float32)


def test_unconfigured_helper_is_never_asked(monkeypatch):
    monkeypatch.setattr(gpu_helper_client.requests, "post", lambda *a, **k: pytest.fail("asked"))
    helper = GpuHelper("")
    assert helper.embed(["x"], EMBEDDER_ID) is None and helper.tts("hi", "kokoro:af_heart", None, 1.0) is None
    assert helper.status()["configured"] is False


def test_vectors_come_from_the_helper_when_it_answers(monkeypatch):
    vecs = np.eye(2, 4, dtype=np.float32)
    monkeypatch.setattr(gpu_helper_client.requests, "post", lambda *a, **k: FakeResponse(vectors_body(vecs)))
    helper, local = GpuHelper("http://helper"), LocalStub()
    out = HelperFirstEmbedder(local, helper).embed(["a", "b"])
    assert np.array_equal(out, vecs) and local.calls == 0 and helper.counts["embed_helper"] == 1


def test_a_down_helper_falls_back_to_the_cpu_and_is_not_asked_again_for_a_while(monkeypatch):
    asked = []

    def down(*a, **k):
        asked.append(1)
        raise ConnectionError("tunnel closed")
    monkeypatch.setattr(gpu_helper_client.requests, "post", down)
    helper, local = GpuHelper("http://helper"), LocalStub()
    embedder = HelperFirstEmbedder(local, helper)
    embedder.embed(["a"])
    embedder.embed(["b"])
    assert local.calls == 2 and len(asked) == 1
    assert helper.counts["embed_local"] == 2 and "tunnel closed" in helper.last_error


def test_vectors_from_another_embedder_are_refused(monkeypatch):
    vecs = np.eye(1, 4, dtype=np.float32)
    monkeypatch.setattr(gpu_helper_client.requests, "post",
                        lambda *a, **k: FakeResponse(vectors_body(vecs, "local:some-other-model")))
    helper, local = GpuHelper("http://helper"), LocalStub()
    HelperFirstEmbedder(local, helper).embed(["a"])
    assert local.calls == 1 and "some-other-model" in helper.last_error


def test_tts_says_which_machine_spoke(monkeypatch):
    from fastapi.testclient import TestClient
    import server
    monkeypatch.setattr(server, "synthesize_kokoro", lambda *a: None)
    helper = GpuHelper("http://helper")
    monkeypatch.setattr(server, "get_gpu_helper", lambda: helper)
    monkeypatch.setattr(gpu_helper_client.requests, "post", lambda *a, **k: FakeResponse(content=b"RIFFwav"))
    r = TestClient(server.app).get("/api/aether/tts", params={"text": "Hello Master", "voice": "kokoro:af_heart"})
    assert r.status_code == 200 and r.headers["x-aether-voice-source"] == "kokoro:gpu-helper"
    assert r.content == b"RIFFwav" and helper.counts["tts_helper"] == 1


def test_gpu_helper_status_endpoint_reports_unconfigured(monkeypatch):
    from fastapi.testclient import TestClient
    import server
    monkeypatch.setattr(server, "get_gpu_helper", lambda: GpuHelper(""))
    body = TestClient(server.app).get("/api/aether/gpu-helper").json()
    assert body["configured"] is False and body["reachable"] is False


def test_the_vm_is_always_the_primary(monkeypatch):
    from core import roles
    monkeypatch.delenv("AETHER_ROLE", raising=False)
    monkeypatch.setenv("AETHER_VM_SSH", "ubuntu@vm")
    monkeypatch.setattr(roles, "IS_VM", True)
    assert roles.aether_role() == "primary"


def test_a_workstation_that_knows_its_vm_lends_its_gpu(monkeypatch):
    from core import roles
    monkeypatch.delenv("AETHER_ROLE", raising=False)
    monkeypatch.setattr(roles, "IS_VM", False)
    monkeypatch.setenv("AETHER_VM_SSH", "ubuntu@vm")
    assert roles.aether_role() == "gpu-helper"
    monkeypatch.delenv("AETHER_VM_SSH")
    assert roles.aether_role() == "primary"
    monkeypatch.setenv("AETHER_ROLE", "gpu-helper")
    assert roles.aether_role() == "gpu-helper"


def test_the_helper_routes_embed_and_refuse_unknown_voices(monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from core import gpu_helper_service
    monkeypatch.setattr(gpu_helper_service.embedder, "embed", lambda texts: np.ones((len(texts), 4), dtype=np.float32))
    client = TestClient(FastAPI(routes=gpu_helper_service.router.routes))
    body = client.post("/helper/embed", json={"texts": ["a", "b"]}).json()
    vecs = np.frombuffer(base64.b64decode(body["vectors"]), dtype="<f4").reshape(2, body["dim"])
    assert body["embedder_id"] == EMBEDDER_ID and vecs.shape == (2, 4)
    assert client.post("/helper/tts", json={"spoken_text": "hi", "voice": "edge:x"}).status_code == 400


def test_the_tunnel_reads_user_and_host():
    from core.gpu_helper_service import ReverseTunnel
    t = ReverseTunnel("ubuntu@203.0.113.10", "key", 5014)
    assert (t.user, t.host, t.vm_port) == ("ubuntu", "203.0.113.10", 5117)
    assert t.status()["connected"] is False


def test_the_explorer_embeds_through_the_servers_copy_with_its_token(monkeypatch):
    from mind import embedder as embedder_mod
    vecs = np.eye(2, 4, dtype=np.float32)
    sent = {}

    def post(url, json, headers, timeout):
        sent.update(url=url, texts=json["texts"], token=headers["X-Aether-Embed-Token"])
        return FakeResponse(vectors_body(vecs))

    monkeypatch.setattr(embedder_mod.requests, "post", post)
    monkeypatch.setenv("AETHER_EMBED_URL", "http://127.0.0.1:5014/internal/embed")
    monkeypatch.setenv("AETHER_EMBED_TOKEN", "t0k")
    monkeypatch.setattr(gpu_helper_client, "_helper", GpuHelper(""))
    monkeypatch.setattr(embedder_mod, "_shared", None)
    emb = embedder_mod.get_embedder()
    assert isinstance(emb, embedder_mod.PrimaryEmbedder) and embedder_mod.get_embedder() is emb
    assert np.array_equal(emb.embed(["a", "b"]), vecs) and emb.dim == 4
    assert sent == {"url": "http://127.0.0.1:5014/internal/embed", "texts": ["a", "b"], "token": "t0k"}
