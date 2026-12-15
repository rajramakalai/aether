"""
Speech to text with Cohere Transcribe 2 nano (450M, Apache 2.0), as a small service of its own.

It runs in its own Python 3.11+ environment, because the model needs transformers from git and Aether's venv
stays as it is:
  on the workstation, started by the gpu-helper role (core/gpu_helper_service.py) on the GPU;
  on the VM, as the systemd unit aether-asr, on the CPU (the backup when the workstation is off).
Measured 2026-12-09 on Master's own clips (asr_eval/RESULTS.md): 6.8% word errors and ~0.3 s a sentence on the
RTX 3060; 7.2% and ~1.1 s on the VM's 2 cores, with 3.1 GB of memory.

  GET  /health       {"model", "device", "ready"}
  POST /transcribe   body: mono float32 little-endian at 16 kHz -> {"text", "ms", "device"}

English only: the model has no Tamil, so Tanglish stays with the browser's recogniser.
usage: python asr_service.py [--port 5118]
"""
import argparse
import asyncio
import threading
import time
from typing import Optional

import numpy as np
import torch
import uvicorn
from fastapi import FastAPI, HTTPException, Request

MODEL_ID = "CohereLabs/cohere-transcribe-2.0-nano"
SR = 16000
MAX_SECONDS = 60

app = FastAPI()
_lock = threading.Lock()  # one transcription at a time: the GPU or the VM's two cores are shared
_queue_lock: Optional[asyncio.Lock] = None
_model = _processor = None
_device = "cuda" if torch.cuda.is_available() else "cpu"


def _load() -> None:
    global _model, _processor
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
    _processor = AutoProcessor.from_pretrained(MODEL_ID)
    # Hub kernels need Triton, which Windows lacks; the plain layers are what was measured.
    _model = AutoModelForSpeechSeq2Seq.from_pretrained(
        MODEL_ID, dtype=torch.bfloat16 if _device == "cuda" else torch.float32, use_kernels=False).to(_device).eval()
    _transcribe(np.zeros(SR, dtype=np.float32))  # warm-up


def _transcribe(samples: np.ndarray) -> str:
    with _lock, torch.inference_mode():
        inputs = _processor.apply_transcription_request(samples, language="en").to(_model.device, dtype=_model.dtype)
        out = _model.generate(**inputs)
        return _processor.decode(out, skip_special_tokens=True, audio_chunk_index=inputs["audio_chunk_index"])[0]


@app.get("/health")
def health():
    return {"model": MODEL_ID, "device": _device, "ready": _model is not None}


@app.post("/transcribe")
async def transcribe(request: Request):
    if _model is None:
        raise HTTPException(status_code=503, detail="model still loading")
    body = await request.body()
    if not body or len(body) % 4:
        raise HTTPException(status_code=400, detail="expected float32 samples")
    if len(body) > 4 * SR * MAX_SECONDS:
        raise HTTPException(status_code=413, detail=f"more than {MAX_SECONDS} s of audio")
    global _queue_lock
    if _queue_lock is None:
        _queue_lock = asyncio.Lock()
    samples = np.frombuffer(body, dtype="<f4").copy()
    async with _queue_lock:
        if await request.is_disconnected():
            raise HTTPException(status_code=499, detail="client disconnected before transcription started")
        t0 = time.perf_counter()
        text = await asyncio.to_thread(_transcribe, samples)
        return {"text": text.strip(), "ms": round((time.perf_counter() - t0) * 1000), "device": _device}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=5118)
    args = parser.parse_args()
    _load()
    print(f"nano ready on {_device}, port {args.port}", flush=True)
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")
