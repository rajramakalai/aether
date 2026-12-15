"""Second round: faster settings on the GPU, and CPU in 32-bit floats because the shipped code fails on CPU with 16-bit. Stops itself at 480 s."""
import json
import os
import sys
import threading
import time

threading.Timer(480, lambda: (print("stopped at the 480 s limit", flush=True), os._exit(0))).start()
sys.path.insert(0, os.getcwd())
import torch  # noqa: E402
from ming_tts import MingTTS  # noqa: E402

OUT = os.path.abspath(os.path.join("..", "out"))
TEXT = "Yes, Master. I heard you clearly."
KW = {"controls": {"ip": "US_Emma"}, "use_zero_spk_emb": True}
mode = sys.argv[1]


def run(model, label, path=None, **extra):
    t = time.perf_counter()
    try:
        wav = model.synthesize(task="IP", text=TEXT, output_path=path, **KW, **extra)
    except Exception as e:
        print(f"{label}: FAILED {type(e).__name__}: {str(e)[:220]}", flush=True)
        return
    secs = time.perf_counter() - t
    dur = wav.shape[-1] / model.sample_rate
    print(json.dumps({"label": label, "seconds": round(secs, 2), "audio_s": round(dur, 2), "realtime_x": round(dur / secs, 2)}), flush=True)


if mode == "gpu":
    model = MingTTS("../models/ming-0.5b", device="cuda:0", text_normalization=False)
    print("gpu util check, dtype", next(model.model.parameters()).dtype, flush=True)
    run(model, "warmup cfg2")
    run(model, "cfg 2.0 (default)", cfg=2.0)
    run(model, "cfg 1.0 (no guidance)", path=os.path.join(OUT, "ming_short_cfg1.wav"), cfg=1.0)
    run(model, "cfg 1.5", path=os.path.join(OUT, "ming_short_cfg15.wav"), cfg=1.5)
else:
    threads = int(sys.argv[2])
    torch.set_num_threads(threads)
    t = time.perf_counter()
    model = MingTTS("../models/ming-0.5b", device="cpu", text_normalization=False)
    model.model.to(torch.float32)
    print(f"cpu float32 threads={threads} ready in {time.perf_counter() - t:.1f}s", flush=True)
    run(model, f"cpu {threads} threads, float32, cfg 1", path=os.path.join(OUT, f"ming_short_cpu{threads}.wav"), cfg=1.0)
import psutil; print("peak memory GB", round(psutil.Process().memory_info().peak_wset / 1e9, 2), flush=True); print("done", flush=True)
os._exit(0)
