"""A rough, objective check of clarity: what speech recognition hears in each sample. Not a judgement of how good a voice sounds."""
import os
import threading
threading.Timer(240, lambda: (print("stopped at the limit", flush=True), os._exit(0))).start()
from faster_whisper import WhisperModel

m = WhisperModel("base.en", device="cpu", compute_type="int8", cpu_threads=8)
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
for f in ["ming_short.wav", "kokoro_short.wav", "edge_short.mp3", "ming_names.wav", "kokoro_names.wav", "edge_names.mp3", "ming_medium.wav", "kokoro_medium.wav", "edge_medium.mp3",
          "ming_design.wav", "ming_sad_sigh.wav", "ming_happy_laugh.wav", "ming_short_cpu12.wav", "ming_short_cfg1.wav"]:
    seg, _ = m.transcribe(os.path.join(OUT, f), language="en", beam_size=1, vad_filter=False)
    print(f"{f:24} {' '.join(s.text.strip() for s in seg)}", flush=True)
os._exit(0)
