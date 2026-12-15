"""
Which turn-taking features are on on this machine, and why the others are not (GET /api/aether/voice-features).

  speech_detector  Silero VAD in the browser (static/js/turn_taking.js): finds where speech starts and stops.
  smart_turn       Has he finished or only paused (core/turn_detector.py). Fed by the speech detector.
  barge_in         Talking over Aether stops her. Fed by the speech detector. The browser also needs this
                   browser's own echo test passed (her voice through the speakers must not set it off), which only
                   the browser can measure, so the cockpit adds that check itself.

Each is "auto" (on where it works) or "off" in config.py. A feature that is off says why; the cockpit then keeps the
browser's own end-of-speech and the spacebar to interrupt, as before.
"""
from typing import Any, Dict

from config import BASE_DIR, VOICE_BARGE_IN, VOICE_SMART_TURN, VOICE_SPEECH_DETECTOR
from core.turn_detector import get_turn_detector

VAD_DIR = BASE_DIR / "static" / "vendor" / "vad"
VAD_FILES = ["bundle.min.js", "vad.worklet.bundle.min.js", "silero_vad_v5.onnx",
             "ort.wasm.min.js", "ort-wasm-simd-threaded.mjs", "ort-wasm-simd-threaded.wasm"]


def _feature(on: bool, reason: str = None) -> Dict[str, Any]:
    return {"on": on, "reason": None if on else reason}


def voice_features() -> Dict[str, Any]:
    if VOICE_SPEECH_DETECTOR == "off":
        detector = _feature(False, "switched off (AETHER_VOICE_SPEECH_DETECTOR=off)")
    else:
        missing = [f for f in VAD_FILES if not (VAD_DIR / f).exists()]
        detector = _feature(not missing, f"files missing ({', '.join(missing)}); run scripts/fetch_voice_models.py")

    if VOICE_SMART_TURN == "off":
        smart_turn = _feature(False, "switched off (AETHER_VOICE_SMART_TURN=off)")
    elif not detector["on"]:
        smart_turn = _feature(False, "needs the speech detector")
    else:
        status = get_turn_detector().status()
        smart_turn = _feature(status["available"], status["reason"])
        smart_turn["model"] = status["model"]

    if VOICE_BARGE_IN == "off":
        barge_in = _feature(False, "switched off (AETHER_VOICE_BARGE_IN=off)")
    elif not detector["on"]:
        barge_in = _feature(False, "needs the speech detector")
    else:
        barge_in = _feature(True)
        barge_in["needs_echo_test"] = True

    try:
        from core.voiceprint import get_voiceprint_extractor
        from core.speaker_profiles import get_speaker_store
        vp = get_voiceprint_extractor()
        st = get_speaker_store()
        speaker_id = _feature(vp.available, vp.reason)
        speaker_id["master_enrolled"] = st.master_enrolled()
        speaker_id["profiles"] = len(st.list_profiles())
    except Exception as exc:
        speaker_id = _feature(False, str(exc))

    return {"speech_detector": detector, "smart_turn": smart_turn, "barge_in": barge_in, "speaker_id": speaker_id}
