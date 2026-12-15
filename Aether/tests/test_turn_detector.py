"""Smart Turn (core/turn_detector.py) and the voice-features report (core/voice_features.py)."""
import numpy as np
import pytest

from core import turn_detector
from core.turn_detector import N_SAMPLES, TurnDetector, fit_window, log_mel

RNG = np.random.default_rng(7)
model_present = pytest.mark.skipif(not turn_detector.MODEL_PATH.exists(),
                                   reason="model not fetched (scripts/fetch_voice_models.py)")


def test_short_audio_is_padded_at_the_front_and_long_audio_keeps_its_end():
    short = np.ones(16000, dtype=np.float32)
    fitted = fit_window(short)
    assert len(fitted) == N_SAMPLES and fitted[0] == 0 and fitted[-1] == 1
    long = np.arange(N_SAMPLES + 500, dtype=np.float32)
    assert fit_window(long)[0] == 500


def test_features_have_the_shape_the_model_takes():
    features = log_mel(RNG.standard_normal(16000).astype(np.float32))
    assert features.shape == (80, 800) and features.dtype == np.float32


def test_features_match_whispers_own_extractor():
    transformers = pytest.importorskip("transformers")
    extractor = transformers.WhisperFeatureExtractor(chunk_length=8)
    t = np.arange(3 * 16000) / 16000
    for audio in (RNG.standard_normal(16000).astype(np.float32) * 0.1,
                  (0.3 * np.sin(2 * np.pi * 220 * t) * np.exp(-t)).astype(np.float32)):
        reference = extractor(fit_window(audio), sampling_rate=16000, return_tensors="np", padding="max_length",
                              max_length=N_SAMPLES, truncation=True, do_normalize=True).input_features[0]
        assert np.abs(reference - log_mel(audio)).max() < 1e-4


def test_a_missing_model_says_why_and_predicts_nothing(tmp_path):
    detector = TurnDetector(tmp_path / "absent.onnx")
    status = detector.status()
    assert status["available"] is False and "fetch_voice_models" in status["reason"]
    with pytest.raises(RuntimeError):
        detector.predict(np.zeros(16000, dtype=np.float32))


@model_present
def test_the_model_gives_a_probability_and_the_time_it_took():
    result = TurnDetector().predict(RNG.standard_normal(32000).astype(np.float32) * 0.1)
    assert 0.0 <= result["probability"] <= 1.0
    assert result["complete"] == (result["probability"] > 0.5)
    assert result["ms"] > 0 and result["audio_s"] == 2.0


def test_features_report_a_missing_speech_detector(tmp_path, monkeypatch):
    from core import voice_features
    monkeypatch.setattr(voice_features, "VAD_DIR", tmp_path)
    report = voice_features.voice_features()
    assert report["speech_detector"]["on"] is False and "fetch_voice_models" in report["speech_detector"]["reason"]
    assert report["smart_turn"] == {"on": False, "reason": "needs the speech detector"}
    assert report["barge_in"]["on"] is False


def test_a_switched_off_feature_says_so(monkeypatch):
    from core import voice_features
    monkeypatch.setattr(voice_features, "VOICE_BARGE_IN", "off")
    assert voice_features.voice_features()["barge_in"] == {
        "on": False, "reason": "switched off (AETHER_VOICE_BARGE_IN=off)"}


def test_end_of_turn_refuses_when_smart_turn_is_off(monkeypatch):
    from fastapi.testclient import TestClient
    import server
    from core import voice_features
    monkeypatch.setattr(voice_features, "VOICE_SMART_TURN", "off")
    r = TestClient(server.app).post("/api/aether/end-of-turn", content=np.zeros(160, dtype="<f4").tobytes())
    assert r.status_code == 503 and "AETHER_VOICE_SMART_TURN=off" in r.json()["detail"]


@model_present
def test_end_of_turn_answers_for_float32_audio(monkeypatch):
    from fastapi.testclient import TestClient
    import server
    from core import voice_features
    monkeypatch.setattr(voice_features, "VAD_FILES", [])
    client = TestClient(server.app)
    assert client.post("/api/aether/end-of-turn", content=b"abc").status_code == 400
    r = client.post("/api/aether/end-of-turn", content=(RNG.standard_normal(16000) * 0.1).astype("<f4").tobytes())
    assert r.status_code == 200 and set(r.json()) == {"complete", "probability", "ms", "audio_s"}


@model_present
def test_recorded_clips_are_kept_and_scored(tmp_path):
    detector = TurnDetector()
    turn_detector.save_clip("complete", (RNG.standard_normal(16000) * 0.1).astype(np.float32), tmp_path)
    turn_detector.save_clip("incomplete", (RNG.standard_normal(16000) * 0.1).astype(np.float32), tmp_path)
    results = turn_detector.evaluate_clips(detector, tmp_path)
    assert results["complete"]["clips"] == 1 and results["incomplete"]["clips"] == 1
    assert results["accuracy"] in (0.0, 0.5, 1.0) and results["median_ms"] > 0


def test_no_clips_means_no_accuracy(tmp_path):
    results = turn_detector.evaluate_clips(TurnDetector(tmp_path / "unused.onnx"), tmp_path)
    assert results["accuracy"] is None and results["median_ms"] is None


def test_a_clip_needs_a_known_label():
    from fastapi.testclient import TestClient
    import server
    r = TestClient(server.app).post("/api/aether/turn-clips/maybe", content=np.zeros(160, dtype="<f4").tobytes())
    assert r.status_code == 400
