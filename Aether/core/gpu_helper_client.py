"""
The VM's side of the GPU helper: Aether's own app on Master's workstation in the gpu-helper role (core/roles.py,
core/gpu_helper_service.py), which tunnels itself to the VM's loopback.

The VM is where Aether lives and thinks; the workstation's GPU only lends speed and voices when it is on:
  embed()  EmbeddingGemma on the GPU. Same model and weights as the VM's CPU copy (measured 2026-10-31: cosine
           >= 0.997 between the two), so its vectors share her memory's space; the helper must report the same
           embedder id or its vectors are refused.
  tts()    Kokoro and Pocket voices, which are not installed on the VM.
  transcribe()  Cohere nano on the GPU (asr_service.py, started by the helper); core/transcriber.py falls back to
           the VM's own CPU copy.

AETHER_GPU_HELPER_URL (http://127.0.0.1:5117/helper, the tunnel's end on the VM) turns it on. When the helper does not
answer, the caller uses its own way (CPU embedding, edge-tts) and the helper is not asked again for RETRY_AFTER_S.
status() says whether it is reachable and how much each side did.
"""
import base64
import os
import threading
import time
from typing import Any, Dict, List, Optional

import numpy as np
import requests

RETRY_AFTER_S = 60.0
EMBED_TIMEOUT_S = 5.0
TTS_TIMEOUT_S = 30.0
ASR_TIMEOUT_S = 4.0  # ~0.3 s on the GPU; past this the VM's own copy is quicker


class GpuHelper:
    def __init__(self, url: str = ""):
        self.url = url.rstrip("/")
        self._down_until = 0.0
        self._lock = threading.Lock()
        self.last_error: Optional[str] = None
        self.counts = {"embed_helper": 0, "embed_local": 0, "tts_helper": 0, "tts_failed": 0,
                       "asr_helper": 0, "asr_failed": 0}

    @property
    def configured(self) -> bool:
        return bool(self.url)

    def _usable(self) -> bool:
        return self.configured and time.time() >= self._down_until

    def _failed(self, what: str, error: Exception) -> None:
        with self._lock:
            self._down_until = time.time() + RETRY_AFTER_S
            self.last_error = f"{what}: {type(error).__name__}: {error}"

    def count(self, key: str) -> None:
        with self._lock:
            self.counts[key] += 1

    def embed(self, texts: List[str], embedder_id: str) -> Optional[np.ndarray]:
        """Vectors from the GPU, or None (not configured, down, or a different embedder)."""
        if not self._usable():
            return None
        try:
            r = requests.post(f"{self.url}/embed", json={"texts": texts}, timeout=EMBED_TIMEOUT_S)
            r.raise_for_status()
            body = r.json()
            if body["embedder_id"] != embedder_id:
                raise ValueError(f"helper embeds with {body['embedder_id']}, not {embedder_id}")
            vecs = np.frombuffer(base64.b64decode(body["vectors"]), dtype="<f4").reshape(len(texts), body["dim"])
        except Exception as e:
            self._failed("embed", e)
            return None
        self.count("embed_helper")
        return vecs.astype(np.float32)

    def tts(self, spoken_text: str, voice: str, emotion: Optional[str], speed: float) -> Optional[bytes]:
        """WAV bytes in a Kokoro or Pocket voice, or None."""
        if not self._usable():
            return None
        try:
            r = requests.post(f"{self.url}/tts", timeout=TTS_TIMEOUT_S,
                              json={"spoken_text": spoken_text, "voice": voice, "emotion": emotion, "speed": speed})
            r.raise_for_status()
        except Exception as e:
            self._failed("tts", e)
            self.count("tts_failed")
            return None
        self.count("tts_helper")
        return r.content

    def transcribe(self, samples: bytes) -> Optional[Dict[str, Any]]:
        """{"text", "ms", "device"} from nano on the GPU, or None. samples: float32 at 16 kHz, as bytes."""
        if not self._usable():
            return None
        try:
            r = requests.post(f"{self.url}/transcribe", data=samples, timeout=ASR_TIMEOUT_S,
                              headers={"Content-Type": "application/octet-stream"})
            r.raise_for_status()
            body = r.json()
        except Exception as e:
            self._failed("transcribe", e)
            self.count("asr_failed")
            return None
        self.count("asr_helper")
        return body

    def status(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {"configured": self.configured, "url": self.url or None, "counts": dict(self.counts),
                               "last_error": self.last_error}
        if not self.configured:
            out["reachable"] = False
            return out
        try:
            r = requests.get(f"{self.url}/health", timeout=3)
            r.raise_for_status()
            out["reachable"], out["helper"] = True, r.json()
        except Exception as e:
            out["reachable"], out["reason"] = False, f"{type(e).__name__}: {e}"
        return out


_helper: Optional[GpuHelper] = None


def get_gpu_helper() -> GpuHelper:
    global _helper
    if _helper is None:
        _helper = GpuHelper(os.getenv("AETHER_GPU_HELPER_URL", ""))
    return _helper
