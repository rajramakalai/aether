"""
Embedder interface for the v2 hindbrain.

Every vector carries the id of the embedder that produced it; vectors from
different embedders live in different spaces and must never be compared.
"""
import base64
from collections import OrderedDict
import os
import threading
from typing import List, Optional, Protocol

import numpy as np
import requests

LOCAL_MODEL_ID = "google/embeddinggemma-2"
# The checkpoint allows a practically unlimited input; a long page then costs memory and CPU time without bound.
MAX_SEQ_TOKENS = 2048
PRIMARY_TIMEOUT_S = 300.0


class Embedder(Protocol):
    embedder_id: str
    dim: int

    def embed(self, texts: List[str]) -> np.ndarray:
        """Returns an (n, dim) float32 array of L2-normalised vectors."""
        ...


class LocalGemmaEmbedder:
    """EmbeddingGemma 2 through sentence-transformers; GPU when available."""

    def __init__(self, model_id: str = LOCAL_MODEL_ID, device: Optional[str] = None):
        self.model_id = model_id
        self.embedder_id = f"local:{model_id}"
        self._device = device
        self._model = None
        self._lock = threading.Lock()
        self._encode_lock = threading.Lock()
        self._cache: OrderedDict = OrderedDict()
        self._cache_max = 256
        self.dim = 0

    def _load(self):
        if self._model is not None:
            return
        with self._lock:
            if self._model is not None:
                return
            import torch
            from sentence_transformers import SentenceTransformer
            device = self._device or ("cuda" if torch.cuda.is_available() else "cpu")
            # The checkpoint is bfloat16, which the VM's ARM CPU has no fast path for: float32 there is twice as fast
            # (500 vs 1115 ms a text, measured 2026-10-31) and its vectors match the GPU's.
            kwargs = {"model_kwargs": {"dtype": torch.float32}} if device == "cpu" else {}
            model = SentenceTransformer(self.model_id, device=device, **kwargs)
            model.max_seq_length = MAX_SEQ_TOKENS
            self._model = model
            self.dim = model.get_sentence_embedding_dimension()

    def embed(self, texts: List[str]) -> np.ndarray:
        self._load()
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        with self._encode_lock:       # the appraiser thread and request threads share one GPU/CPU model
            missing = []
            seen_missing = set()
            for t in texts:
                if t not in self._cache and t not in seen_missing:
                    missing.append(t)
                    seen_missing.add(t)
            fresh = {}
            if missing:
                encoded = np.asarray(
                    self._model.encode(missing, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False),
                    dtype=np.float32,
                )
                for t, v in zip(missing, encoded):
                    fresh[t] = v
            out = []
            for t in texts:
                if t in fresh:
                    v = fresh[t]
                else:
                    self._cache.move_to_end(t)
                    v = self._cache[t]
                out.append(v)
            for t, v in fresh.items():
                self._cache[t] = v
                self._cache.move_to_end(t)
            while len(self._cache) > self._cache_max:
                self._cache.popitem(last=False)
        return np.stack(out, axis=0)


class HelperFirstEmbedder:
    """On the VM: the workstation's GPU copy of the same model when its helper answers, the VM's own CPU copy when it
    does not (core/gpu_helper_client.py). Both write vectors under the same embedder id: same model and weights."""

    def __init__(self, local: LocalGemmaEmbedder, helper):
        self.local, self.helper = local, helper
        self.embedder_id = local.embedder_id

    @property
    def dim(self) -> int:
        return self.local.dim

    def embed(self, texts: List[str]) -> np.ndarray:
        vecs = self.helper.embed(texts, self.embedder_id)
        if vecs is not None:
            return vecs
        self.helper.count("embed_local")
        return self.local.embed(texts)


class PrimaryEmbedder:
    """In the explorer process: the server's own copy of the model, asked over loopback (POST /internal/embed with the
    token the server gave it), so the VM holds one model and not one a process (4.2 GB each in float32 on the VM's
    CPU, measured 2026-11-01; two of them ran the VM out of memory)."""

    def __init__(self, url: str, token: str, model_id: str = LOCAL_MODEL_ID):
        self.url, self.token = url, token
        self.embedder_id = f"local:{model_id}"
        self.dim = 0

    def embed(self, texts: List[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        r = requests.post(self.url, json={"texts": texts}, headers={"X-Aether-Embed-Token": self.token},
                          timeout=PRIMARY_TIMEOUT_S)
        r.raise_for_status()
        body = r.json()
        if body["embedder_id"] != self.embedder_id:
            raise ValueError(f"the server embeds with {body['embedder_id']}, not {self.embedder_id}")
        self.dim = body["dim"]
        vecs = np.frombuffer(base64.b64decode(body["vectors"]), dtype="<f4").reshape(len(texts), self.dim)
        return vecs.astype(np.float32)


_shared: Optional[Embedder] = None
_shared_lock = threading.Lock()


def get_embedder() -> Embedder:
    """One embedder a process, whoever asks (the mind, the gate, the social reader and the atlas each used to load
    their own copy of the model). Chooses the backend from AETHER_PROFILE (local-gpu is the default; on a machine
    without a GPU it runs on the CPU). With AETHER_GPU_HELPER_URL set, the workstation's GPU is asked first; with
    AETHER_EMBED_URL and AETHER_EMBED_TOKEN set (the server sets them for its explorer), the server's copy is used
    in place of a local one."""
    global _shared
    with _shared_lock:
        if _shared is None:
            _shared = _make_embedder()
    return _shared


def _make_embedder() -> Embedder:
    profile = os.getenv("AETHER_PROFILE", "local-gpu")
    if profile == "local-gpu":
        from core.gpu_helper_client import get_gpu_helper
        helper = get_gpu_helper()
        url, token = os.getenv("AETHER_EMBED_URL", ""), os.getenv("AETHER_EMBED_TOKEN", "")
        local = PrimaryEmbedder(url, token) if url and token else LocalGemmaEmbedder()
        return HelperFirstEmbedder(local, helper) if helper.configured else local
    raise NotImplementedError(f"No embedder for profile '{profile}' yet (cloud backend is a later step)")
