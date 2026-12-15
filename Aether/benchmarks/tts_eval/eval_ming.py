"""Ming 3.0 TTS 0.5B on her real kinds of reply. Usage: eval_ming.py cuda | cpu <threads>. Run from the Ming-3.0-tts folder. Prints every line as it happens."""
import json
import os
import statistics
import sys
import threading
import time

device = sys.argv[1]
threads = int(sys.argv[2]) if len(sys.argv) > 2 else 0
LIMIT_S = 780 if device == "cuda" else 420
threading.Timer(LIMIT_S, lambda: (print(f"stopped at the {LIMIT_S} s limit", flush=True), os._exit(0))).start()
sys.path.insert(0, os.getcwd())
import torch  # noqa: E402

if threads:
    torch.set_num_threads(threads)
from ming_tts import MingTTS  # noqa: E402

OUT = os.path.abspath(os.path.join("..", "out"))
os.makedirs(OUT, exist_ok=True)
DESIGN = "A warm, thoughtful young Indian woman speaking English, calm and clear, like a close companion."
CASES = [
    ("short", "IP", "Yes, Master. I heard you clearly.", {"controls": {"ip": "US_Emma"}, "use_zero_spk_emb": True}),
    ("medium", "IP", "I checked the server logs, and the explorer stopped because it used up today's limit. Nothing crashed, and it will start again at half past five.", {"controls": {"ip": "US_Emma"}, "use_zero_spk_emb": True}),
    ("names", "IP", "Rajesh, the deployment in Bengaluru finished, and the Oracle VM is back on OmniRoute.", {"controls": {"ip": "US_Emma"}, "use_zero_spk_emb": True}),
    ("design", "FREEFORM", "I checked the server logs, and the explorer stopped because it used up today's limit.", {"instruction": DESIGN, "use_zero_spk_emb": True}),
    ("sad_sigh", "FREEFORM", "[Sigh] I'm sorry for the silence, Master. That was my mistake, and I should have told you sooner.", {"instruction": DESIGN + " She sounds sorry and a little sad.", "use_zero_spk_emb": True}),
    ("happy_laugh", "FREEFORM", "It worked! [Laughter] All the tests passed, and I finally found the answer you asked for.", {"instruction": DESIGN + " She sounds delighted.", "use_zero_spk_emb": True}),
    ("tanglish", "FREEFORM", "Naan ready, Master. Indha task ah mudichitu sollren.", {"instruction": DESIGN, "use_zero_spk_emb": True}),
    ("hindi", "FREEFORM", "Main theek hoon, Master. Aap kaise hain?", {"instruction": DESIGN, "use_zero_spk_emb": True}),
]
if device != "cuda":
    CASES = CASES[:1]


def peak():
    return round(torch.cuda.max_memory_allocated() / 1e9, 2) if device == "cuda" else None


t = time.perf_counter()
model = MingTTS("../models/ming-0.5b", device=device if device == "cpu" else "cuda:0", text_normalization=False)
print(f"loaded in {time.perf_counter() - t:.1f}s on {device} threads={threads or 'default'} peak_gb={peak()} sample_rate={model.sample_rate}", flush=True)

results = []
suffix = "" if device == "cuda" else f"_cpu{threads}"
for name, task, text, kw in CASES:
    t = time.perf_counter()
    path = os.path.join(OUT, f"ming_{name}{suffix}.wav")
    try:
        wav = model.synthesize(task=task, text=text, output_path=path, **kw)
    except Exception as e:
        print(f"{name}: FAILED {type(e).__name__}: {str(e)[:300]}", flush=True)
        continue
    secs = time.perf_counter() - t
    dur = wav.shape[-1] / model.sample_rate
    row = {"name": name, "seconds": round(secs, 2), "audio_s": round(dur, 2), "realtime_x": round(dur / secs, 2), "peak_gb": peak()}
    results.append(row)
    print(json.dumps(row), flush=True)

if device == "cuda":
    runs = []
    for _ in range(5):
        t = time.perf_counter()
        model.synthesize(task="IP", text=CASES[0][2], **CASES[0][3])
        runs.append(time.perf_counter() - t)
    print(f"warm short reply, 5 runs: median {statistics.median(runs):.2f}s, best {min(runs):.2f}s, worst {max(runs):.2f}s", flush=True)
print("done", flush=True)
os._exit(0)
