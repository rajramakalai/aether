"""
Has Master finished his turn, or only paused? Smart Turn v3.2 (pipecat-ai, BSD-2-Clause) answers from the sound of
the last 8 seconds of his voice, not from the words: a Whisper Tiny encoder with a one-number head, int8 ONNX, CPU.

The browser's speech detector (static/js/turn_taking.js) sends the turn so far each time he pauses. "Complete" ends
the turn; "incomplete" keeps listening. Which words were said, and whether they were for Aether, is decided after
this by the addressing gate (core/decision_model.py, mind/gate.py).

The model file comes from scripts/fetch_voice_models.py. Without it, or without onnxruntime, status() says why and
predict() raises: nothing is guessed in its place.

Input features follow the model's own inference code (github.com/pipecat-ai/smart-turn, inference.py): audio cut to
the last 8 s or zero-padded at the front, normalised to zero mean and unit variance, then Whisper's 80-bin log-mel
spectrogram. Computed here in numpy so the VM needs no transformers; tests/test_turn_detector.py checks it against
transformers' WhisperFeatureExtractor when that is installed.
"""
import threading
import time
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

SAMPLE_RATE = 16000
WINDOW_S = 8
N_SAMPLES = SAMPLE_RATE * WINDOW_S
N_FFT = 400
HOP = 160
N_MELS = 80
COMPLETE_THRESHOLD = 0.5  # the model's own cut-off

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "smart-turn-v3.2-cpu.onnx"


def _hertz_to_mel(freq):
    """Slaney mel scale: linear below 1 kHz, logarithmic above."""
    freq = np.asarray(freq, dtype=np.float64)
    mels = 3.0 * freq / 200.0
    log_region = freq >= 1000.0
    mels = np.where(log_region, 15.0 + np.log(np.maximum(freq, 1e-10) / 1000.0) * 27.0 / np.log(6.4), mels)
    return mels


def _mel_to_hertz(mels):
    mels = np.asarray(mels, dtype=np.float64)
    freq = 200.0 * mels / 3.0
    log_region = mels >= 15.0
    return np.where(log_region, 1000.0 * np.exp(np.log(6.4) / 27.0 * (mels - 15.0)), freq)


def _mel_filters() -> np.ndarray:
    """(201, 80) triangular filters with Slaney area normalisation, as Whisper uses."""
    fft_freqs = np.linspace(0, SAMPLE_RATE // 2, N_FFT // 2 + 1)
    mel_freqs = np.linspace(_hertz_to_mel(0.0), _hertz_to_mel(SAMPLE_RATE / 2), N_MELS + 2)
    filter_freqs = _mel_to_hertz(mel_freqs)
    filter_diff = np.diff(filter_freqs)
    slopes = filter_freqs[None, :] - fft_freqs[:, None]
    down = -slopes[:, :-2] / filter_diff[:-1]
    up = slopes[:, 2:] / filter_diff[1:]
    filters = np.maximum(0.0, np.minimum(down, up))
    filters *= 2.0 / (filter_freqs[2:N_MELS + 2] - filter_freqs[:N_MELS])
    return filters


_MEL_FILTERS = _mel_filters()
_WINDOW = np.hanning(N_FFT + 1)[:-1]  # periodic Hann


def fit_window(samples: np.ndarray) -> np.ndarray:
    """The last 8 s, or zero-padded at the front to 8 s."""
    samples = np.asarray(samples, dtype=np.float32).reshape(-1)
    if len(samples) >= N_SAMPLES:
        return samples[-N_SAMPLES:]
    return np.pad(samples, (N_SAMPLES - len(samples), 0))


def log_mel(samples: np.ndarray) -> np.ndarray:
    """(80, 800) features for an 8 s window, float32."""
    x = fit_window(samples).astype(np.float64)
    x = (x - x.mean()) / np.sqrt(x.var() + 1e-7)
    x = np.pad(x, N_FFT // 2, mode="reflect")
    n_frames = 1 + (len(x) - N_FFT) // HOP
    frames = np.lib.stride_tricks.as_strided(
        x, shape=(n_frames, N_FFT), strides=(x.strides[0] * HOP, x.strides[0]), writeable=False)
    power = np.abs(np.fft.rfft(frames * _WINDOW, axis=1)) ** 2
    mel = power @ _MEL_FILTERS
    log_spec = np.log10(np.maximum(mel, 1e-10)).T[:, :-1]
    log_spec = np.maximum(log_spec, log_spec.max() - 8.0)
    return ((log_spec + 4.0) / 4.0).astype(np.float32)


class TurnDetector:
    def __init__(self, model_path: Path = MODEL_PATH):
        self.model_path = Path(model_path)
        self._session = None
        self._error: Optional[str] = None
        self._lock = threading.Lock()

    def _load(self):
        if self._session is not None or self._error is not None:
            return
        with self._lock:
            if self._session is not None or self._error is not None:
                return
            if not self.model_path.exists():
                self._error = f"model file missing ({self.model_path.name}); run scripts/fetch_voice_models.py"
                return
            try:
                import onnxruntime as ort
                options = ort.SessionOptions()
                options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
                options.inter_op_num_threads = 1
                options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                self._session = ort.InferenceSession(str(self.model_path), sess_options=options,
                                                     providers=["CPUExecutionProvider"])
            except Exception as e:
                self._error = f"could not load the model: {type(e).__name__}: {e}"

    def status(self) -> Dict[str, Any]:
        self._load()
        return {"available": self._session is not None, "reason": self._error, "model": self.model_path.name}

    def predict(self, samples: np.ndarray) -> Dict[str, Any]:
        """samples: mono float32 at 16 kHz, the turn so far. Returns complete, probability and the time it took."""
        self._load()
        if self._session is None:
            raise RuntimeError(self._error)
        started = time.perf_counter()
        features = log_mel(samples)[None, :, :]
        probability = float(self._session.run(None, {"input_features": features})[0][0].item())
        return {
            "complete": probability > COMPLETE_THRESHOLD,
            "probability": round(probability, 4),
            "ms": round((time.perf_counter() - started) * 1000.0, 1),
            "audio_s": round(len(samples) / SAMPLE_RATE, 2),
        }


CLIPS_DIR = Path(__file__).resolve().parent.parent / "data" / "turn_clips"
CLIP_LABELS = ("complete", "incomplete")


def save_clip(label: str, samples: np.ndarray, clips_dir: Path = CLIPS_DIR) -> Path:
    """Keeps one of Master's recorded turns (16 kHz wav) under its label, for evaluate_clips."""
    import soundfile as sf
    folder = clips_dir / label
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{time.strftime('%Y%m%d-%H%M%S')}-{int(time.time() * 1000) % 1000:03d}.wav"
    sf.write(str(path), samples, SAMPLE_RATE)
    return path


def evaluate_clips(detector: "TurnDetector", clips_dir: Path = CLIPS_DIR) -> Dict[str, Any]:
    """How Smart Turn does on Master's own recordings: per label, how many it got right, and how long it took."""
    import soundfile as sf
    results, times = {}, []
    for label in CLIP_LABELS:
        files = sorted((clips_dir / label).glob("*.wav"))
        right = 0
        for f in files:
            samples, rate = sf.read(str(f), dtype="float32")
            if rate != SAMPLE_RATE:
                raise ValueError(f"{f.name} is {rate} Hz, not {SAMPLE_RATE}")
            verdict = detector.predict(samples)
            times.append(verdict["ms"])
            right += verdict["complete"] == (label == "complete")
        results[label] = {"clips": len(files), "right": right}
    total = sum(r["clips"] for r in results.values())
    results["accuracy"] = round(sum(r["right"] for r in results.values()) / total, 3) if total else None
    results["median_ms"] = round(float(np.median(times)), 1) if times else None
    return results


_detector: Optional[TurnDetector] = None


def get_turn_detector() -> TurnDetector:
    global _detector
    if _detector is None:
        _detector = TurnDetector()
    return _detector
