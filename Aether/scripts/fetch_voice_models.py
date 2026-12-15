"""
Downloads the files turn-taking runs on, at pinned versions, and checks each against its SHA-256.

  models/smart-turn-v3.2-cpu.onnx   Smart Turn v3.2 (pipecat-ai, BSD-2-Clause): has the speaker finished? 8 MB, int8.
  static/vendor/vad/                Silero VAD v5 in the browser: @ricky0123/vad-web 0.0.31 (ISC) on
                                    onnxruntime-web 1.22.0 (MIT).

Both folders are git-ignored. Without these files the turn-taking features report themselves off
(GET /api/aether/voice-features) and Aether keeps the browser's own end-of-speech.

    Aether/venv/Scripts/python.exe scripts/fetch_voice_models.py
"""
import hashlib
import sys
import urllib.request
from pathlib import Path

AETHER = Path(__file__).resolve().parent.parent

HF = "https://huggingface.co/pipecat-ai/smart-turn-v3/resolve/f766f81d3cfdf7737ac64aad813d91bbfd56bf93"
VAD = "https://cdn.jsdelivr.net/npm/@ricky0123/vad-web@0.0.31/dist"
ORT = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.22.0/dist"

FILES = [
    ("models/smart-turn-v3.2-cpu.onnx", f"{HF}/smart-turn-v3.2-cpu.onnx",
     "2bb026316b14a660486a75b1733cd3fbab8c2fd0314dc9af7be49f8cca967e4f"),
    ("models/3dspeaker_speech_campplus_sv_en_voxceleb_16k.onnx",
     "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/3dspeaker_speech_campplus_sv_en_voxceleb_16k.onnx",
     "98daf9bcf1c8abf3db374fec4c27a5eda7c58705bb3f180d057b085a72a88bb5"),
    ("static/vendor/vad/bundle.min.js", f"{VAD}/bundle.min.js",
     "4b3f72db78dc5f65c0ba9047a9033581e15fe57810a3ac5742aca274d1702e1f"),
    ("static/vendor/vad/vad.worklet.bundle.min.js", f"{VAD}/vad.worklet.bundle.min.js",
     "8a48fdc7429948a2fde3d29a84bb1a64c1f67b4ba578ccaa7548b7f989f06a74"),
    ("static/vendor/vad/silero_vad_v5.onnx", f"{VAD}/silero_vad_v5.onnx",
     "2623a2953f6ff3d2c1e61740c6cdb7168133479b267dfef114a4a3cc5bdd788f"),
    ("static/vendor/vad/ort.wasm.min.js", f"{ORT}/ort.wasm.min.js",
     "65e09376df69107e881b5c34d2d37aed333a366b6d941073ec518168e269b87d"),
    ("static/vendor/vad/ort-wasm-simd-threaded.mjs", f"{ORT}/ort-wasm-simd-threaded.mjs",
     "30dd851d9c00622940500f71ddd2ff8820c5cb65270816080175b958705385a8"),
    ("static/vendor/vad/ort-wasm-simd-threaded.wasm", f"{ORT}/ort-wasm-simd-threaded.wasm",
     "71aef04959c5c1b6de461b6538e2058e306610034a85aad2742d0c7fd4533fe4"),
]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    failed = 0
    for rel, url, digest in FILES:
        dest = AETHER / rel
        if dest.exists() and sha256(dest) == digest:
            print(f"ok       {rel}")
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        part = dest.with_suffix(dest.suffix + ".part")
        try:
            urllib.request.urlretrieve(url, part)
        except Exception as e:
            print(f"FAILED   {rel}: {e}")
            failed += 1
            continue
        got = sha256(part)
        if got != digest:
            part.unlink()
            print(f"FAILED   {rel}: checksum {got} is not the pinned {digest}")
            failed += 1
            continue
        part.replace(dest)
        print(f"fetched  {rel}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
