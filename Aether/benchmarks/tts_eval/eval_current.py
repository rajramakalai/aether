"""Her current voices on the same lines: Kokoro on GPU and CPU, and Edge-TTS's time to first audio. Run with Aether's venv."""
import asyncio
import json
import os
import statistics
import sys
import threading
import time

threading.Timer(300, lambda: (print("stopped at the 300 s limit", flush=True), os._exit(0))).start()
import numpy as np
import soundfile as sf
import torch
import edge_tts
from kokoro import KPipeline

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
os.makedirs(OUT, exist_ok=True)
LINES = {
    "short": "Yes, Master. I heard you clearly.",
    "medium": "I checked the server logs, and the explorer stopped because it used up today's limit. Nothing crashed, and it will start again at half past five.",
    "names": "Rajesh, the deployment in Bengaluru finished, and the Oracle VM is back on OmniRoute.",
    "sad": "I'm sorry for the silence, Master. That was my mistake, and I should have told you sooner.",
    "tanglish": "Naan ready, Master. Indha task ah mudichitu sollren.",
}


def kokoro(device, threads=0):
    if threads:
        torch.set_num_threads(threads)
    t = time.perf_counter()
    pipe = KPipeline(lang_code="a", device=device, repo_id="hexgrad/Kokoro-82M")
    print(f"kokoro loaded on {device} threads={threads or 'default'} in {time.perf_counter() - t:.1f}s", flush=True)
    for name, text in (LINES.items() if device == "cuda" else [("short", LINES["short"])]):
        t = time.perf_counter()
        parts = [a.numpy() if hasattr(a, "numpy") else a for _, _, a in pipe(text, voice="af_heart")]
        secs = time.perf_counter() - t
        audio = np.concatenate(parts)
        if device == "cuda":
            sf.write(os.path.join(OUT, f"kokoro_{name}.wav"), audio, 24000)
        print(json.dumps({"name": name, "device": device, "threads": threads, "seconds": round(secs, 3), "audio_s": round(len(audio) / 24000, 2), "realtime_x": round(len(audio) / 24000 / secs, 1)}), flush=True)
    runs = []
    for _ in range(5):
        t = time.perf_counter()
        list(pipe(LINES["short"], voice="af_heart"))
        runs.append(time.perf_counter() - t)
    print(f"kokoro {device} threads={threads or 'default'} warm short, 5 runs: median {statistics.median(runs):.3f}s", flush=True)
    if device == "cuda":
        print(f"kokoro peak_gb={torch.cuda.max_memory_allocated() / 1e9:.2f}", flush=True)


async def edge(name, text):
    t = time.perf_counter()
    first, data = None, b""
    async for chunk in edge_tts.Communicate(text, "en-US-AvaNeural").stream():
        if chunk["type"] == "audio":
            first = first or time.perf_counter() - t
            data += chunk["data"]
    open(os.path.join(OUT, f"edge_{name}.mp3"), "wb").write(data)
    print(json.dumps({"name": name, "engine": "edge", "first_audio_s": round(first, 2), "total_s": round(time.perf_counter() - t, 2)}), flush=True)


kokoro("cuda")
kokoro("cpu", 2)
kokoro("cpu", 12)
for name, text in LINES.items():
    asyncio.run(edge(name, text))
print("done", flush=True)
os._exit(0)
