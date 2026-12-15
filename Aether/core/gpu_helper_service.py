"""
The gpu-helper role (core/roles.py): Aether's app on Master's workstation lends its GPU to Aether on the VM.

  /helper/health, /helper/embed, /helper/tts   what the VM asks for (core/gpu_helper_client.py)
  /helper/transcribe, /helper/transcribe-health  passed on to Cohere nano (asr_service.py), which this role starts as a
                                               child process in its own venv (AETHER_ASR_PYTHON) on port AETHER_ASR_PORT
  ReverseTunnel                                an SSH connection from inside the app (paramiko) that makes this app
                                               reachable on the VM's 127.0.0.1:AETHER_GPU_HELPER_VM_PORT (5117),
                                               reconnecting when the line drops. Nothing else to start.

AETHER_VM_SSH (user@host) and AETHER_VM_SSH_KEY (private key file) say where the VM is. The VM must already be in
~/.ssh/known_hosts: an unknown host key is refused, not trusted on sight.
"""
import asyncio
import atexit
import base64
import os
import subprocess
import sys
import select
import socket
import threading
import time
from typing import List, Optional

import requests
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import Response
from pydantic import BaseModel

from core.neural_voices import get_kokoro_pipeline, get_pocket_tts_model, synthesize_kokoro, synthesize_pocket
from mind.embedder import LocalGemmaEmbedder

VM_PORT = int(os.getenv("AETHER_GPU_HELPER_VM_PORT", "5117"))
RECONNECT_S = 10.0
ASR_PORT = int(os.getenv("AETHER_ASR_PORT", "5118"))
ASR_URL = f"http://127.0.0.1:{ASR_PORT}"

router = APIRouter(prefix="/helper")
embedder = LocalGemmaEmbedder()


class EmbedRequest(BaseModel):
    texts: List[str]


class TtsRequest(BaseModel):
    spoken_text: str
    voice: str
    emotion: Optional[str] = None
    speed: float = 1.0


@router.get("/health")
def health():
    embedder._load()
    return {"embedder_id": embedder.embedder_id, "device": str(embedder._model.device), "dim": embedder.dim,
            "kokoro": get_kokoro_pipeline() is not None, "pocket": get_pocket_tts_model() is not None,
            "tunnel": tunnel.status() if tunnel else None}


@router.post("/embed")
def embed(req: EmbedRequest):
    if not req.texts:
        raise HTTPException(status_code=400, detail="no texts")
    vecs = embedder.embed(req.texts).astype("<f4")
    return {"embedder_id": embedder.embedder_id, "dim": int(vecs.shape[1]),
            "vectors": base64.b64encode(vecs.tobytes()).decode("ascii")}


@router.post("/tts")
def tts(req: TtsRequest):
    kind, _, name = req.voice.partition(":")
    if kind == "kokoro":
        wav = synthesize_kokoro(req.spoken_text, name, req.emotion, req.speed)
    elif kind == "pocket":
        wav = synthesize_pocket(req.spoken_text, name)
    else:
        raise HTTPException(status_code=400, detail=f"unknown voice {req.voice}")
    if not wav:
        raise HTTPException(status_code=503, detail=f"{kind} could not speak here")
    return Response(content=wav, media_type="audio/wav")


@router.get("/transcribe-health")
def transcribe_health():
    try:
        r = requests.get(f"{ASR_URL}/health", timeout=1)
        r.raise_for_status()
        return r.json()
    except Exception as e:
        return {"ready": False, "reason": f"{type(e).__name__}: {e}"}


@router.post("/transcribe")
async def transcribe(request: Request):
    body = await request.body()
    try:
        r = await asyncio.to_thread(requests.post, f"{ASR_URL}/transcribe", data=body, timeout=10,
                                    headers={"Content-Type": "application/octet-stream"})
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"nano is not running here: {type(e).__name__}")
    if not r.ok:
        raise HTTPException(status_code=r.status_code, detail=r.text[:200])
    return r.json()


asr_process: Optional[subprocess.Popen] = None


def start_asr() -> None:
    """Starts asr_service.py on the GPU in its own venv. AETHER_ASR_PYTHON is that venv's python; unset = no nano here."""
    global asr_process
    python = os.getenv("AETHER_ASR_PYTHON", "")
    if not python or not os.path.exists(python):
        print("GPU helper: AETHER_ASR_PYTHON not set or missing, so nano does not run here", flush=True)
        return
    script = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "asr_service.py")
    log = open(os.path.join(os.path.dirname(script), "data", "asr_service.log"), "a", encoding="utf-8")
    flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
    asr_process = subprocess.Popen([python, script, "--port", str(ASR_PORT)], stdout=log, stderr=subprocess.STDOUT,
                                   creationflags=flags)
    atexit.register(lambda: asr_process.poll() is None and asr_process.terminate())
    print(f"GPU helper: nano starting on port {ASR_PORT} (pid {asr_process.pid})", flush=True)


def _pipe(channel, local_port: int) -> None:
    """Carries one connection from the VM to this app and back."""
    try:
        sock = socket.create_connection(("127.0.0.1", local_port), timeout=10)
    except OSError:
        channel.close()
        return
    try:
        while True:
            readable, _, _ = select.select([sock, channel], [], [], 60)
            if not readable:
                continue
            if sock in readable:
                data = sock.recv(65536)
                if not data:
                    break
                channel.sendall(data)
            if channel in readable:
                data = channel.recv(65536)
                if not data:
                    break
                sock.sendall(data)
    except Exception:
        pass
    finally:
        sock.close()
        channel.close()


class ReverseTunnel:
    """VM 127.0.0.1:vm_port -> this machine 127.0.0.1:local_port, over SSH from inside the app."""

    def __init__(self, target: str, key_file: str, local_port: int, vm_port: int = VM_PORT):
        self.user, _, self.host = target.rpartition("@")
        self.key_file, self.local_port, self.vm_port = key_file, local_port, vm_port
        self._stop = threading.Event()
        self.connected_since: Optional[float] = None
        self.last_error: Optional[str] = None
        self.connections = 0

    def start(self) -> None:
        threading.Thread(target=self._run, name="aether-gpu-tunnel", daemon=True).start()

    def stop(self) -> None:
        self._stop.set()

    def status(self) -> dict:
        return {"vm": f"{self.user}@{self.host}", "vm_port": self.vm_port, "connected": self.connected_since is not None,
                "connected_since": self.connected_since, "connections": self.connections, "last_error": self.last_error}

    def _run(self) -> None:
        import paramiko
        while not self._stop.is_set():
            client = paramiko.SSHClient()
            try:
                client.load_system_host_keys()
                client.set_missing_host_key_policy(paramiko.RejectPolicy())
                client.connect(self.host, username=self.user or None, key_filename=self.key_file, timeout=15,
                               allow_agent=False, look_for_keys=False)
                transport = client.get_transport()
                transport.set_keepalive(30)
                transport.request_port_forward("127.0.0.1", self.vm_port)
                self.connected_since, self.last_error = time.time(), None
                print(f"🔗 GPU helper reachable from the VM at 127.0.0.1:{self.vm_port}", flush=True)
                while transport.is_active() and not self._stop.is_set():
                    channel = transport.accept(1.0)
                    if channel is not None:
                        self.connections += 1
                        threading.Thread(target=_pipe, args=(channel, self.local_port), daemon=True).start()
                self.last_error = self.last_error or "connection closed"
            except Exception as e:
                self.last_error = f"{type(e).__name__}: {e}"
                print(f"GPU helper tunnel: {self.last_error}; retrying in {RECONNECT_S:.0f} s", flush=True)
            finally:
                self.connected_since = None
                client.close()
            self._stop.wait(RECONNECT_S)


tunnel: Optional[ReverseTunnel] = None


def start(local_port: int) -> None:
    """Called at startup in the gpu-helper role: warms the GPU models and opens the tunnel."""
    global tunnel
    target, key = os.getenv("AETHER_VM_SSH", ""), os.getenv("AETHER_VM_SSH_KEY", "")
    if target and key:
        tunnel = ReverseTunnel(target, key, local_port)
        tunnel.start()
    else:
        print("GPU helper: AETHER_VM_SSH / AETHER_VM_SSH_KEY not set, so the VM cannot reach this machine", flush=True)
    threading.Thread(target=lambda: (embedder._load(), get_kokoro_pipeline()), daemon=True).start()
    start_asr()
