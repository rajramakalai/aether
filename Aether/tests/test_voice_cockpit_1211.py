"""Regression tests for 2026-12-11 voice & cockpit end-to-end audit fixes."""
import io
import pathlib
import subprocess
import wave

import numpy as np

from core.bg_lookups import think_aloud_lines
from core.diarization import DiarizationEngine
from core.prosody_modulator import ProsodyModulator
from core.s2_atlas import _say
from core import transcriber


def _make_varying_speech(freqs_hz, sr=16000, seg_s=0.4, pause_s=0.15):
    """Multi-second harmonic signal with varying F0 and pauses (like real speech)."""
    chunks = []
    for f0 in freqs_hz:
        t = np.arange(int(sr * seg_s), dtype=np.float32) / sr
        sig = 0.25 * np.sin(2 * np.pi * f0 * t) + 0.12 * np.sin(2 * np.pi * 2 * f0 * t)
        chunks.append(sig.astype(np.float32))
        chunks.append(np.zeros(int(sr * pause_s), dtype=np.float32))
    return np.concatenate(chunks)


def _to_wav_bytes(pcm: np.ndarray, sr: int = 16000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes((np.clip(pcm, -1.0, 1.0) * 32767).astype("<i2").tobytes())
    return buf.getvalue()


def test_diarization_framed_f0_handles_multi_second_varying_speech():
    eng = DiarizationEngine(owner_name="Master", owner_pitch_centroid=118.0)
    # Adult male voice varying across 4+ seconds with pauses (global autocorr returned 0.0)
    male_pcm = _make_varying_speech([110.0, 128.0, 118.0, 134.0, 114.0, 122.0, 116.0])
    f0_male = eng.estimate_pitch_f0(male_pcm)
    assert 105.0 <= f0_male <= 135.0, f"expected male F0 ~118 Hz, got {f0_male}"
    spk = eng.identify_speaker(audio_bytes=_to_wav_bytes(male_pcm))
    assert spk["is_owner"] is True and spk["pitch_hz"] > 85.0

    # Adult female voice varying across words + pauses
    fem_pcm = _make_varying_speech([195.0, 215.0, 205.0, 222.0, 200.0])
    f0_fem = eng.estimate_pitch_f0(fem_pcm)
    assert 185.0 <= f0_fem <= 230.0, f"expected female F0 ~205 Hz, got {f0_fem}"

    # Pure silence -> 0.0
    assert eng.estimate_pitch_f0(np.zeros(16000, dtype=np.float32)) == 0.0


def test_transcriber_timeout_accommodates_cold_cpu_page_in():
    assert transcriber.LOCAL_TIMEOUT_S >= 18.0


def test_think_aloud_lines_never_emits_quadruple_dots():
    long_q = "specific NewsMemory headline that kicked off the Godot 4 Recast navigation and braking trail"
    lines = think_aloud_lines("recent_findings", query=long_q)
    assert "...." not in lines[0]
    assert lines[0].endswith(".")


def test_say_emits_opening_kind_for_cockpit_draft_clear():
    seen = []
    _say(seen.append, "Checking that now.")
    assert seen == [{"event": "stall", "text": "Checking that now.", "kind": "opening"}]


def test_prosody_modulator_default_voice_is_female():
    pm = ProsodyModulator()
    assert pm.default_voice == "en-US-AvaNeural"


def test_cockpit_js_syntax_and_no_dead_hunch_route():
    root = pathlib.Path(__file__).resolve().parent.parent
    for rel in ("static/js/tts_player.js", "static/js/voice_arbiter.js", "static/js/aether_client.js"):
        r = subprocess.run(["node", "--check", str(root / rel)], capture_output=True, text=True)
        assert r.returncode == 0, f"{rel}: {r.stderr}"
    ac = (root / "static/js/aether_client.js").read_text(encoding="utf-8")
    assert "/api/aether/hunch-telemetry" not in ac
    tp = (root / "static/js/tts_player.js").read_text(encoding="utf-8")
    assert "_settleFinish" in tp
    va = (root / "static/js/voice_arbiter.js").read_text(encoding="utf-8")
    assert "AbortController" in va
