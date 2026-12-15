"""
Local ONNX Speaker Voiceprint Extractor (3D-Speaker Cam++ 16 kHz).

Computes 512-dimensional L2-normalized speaker embeddings on CPU in ~100-250 ms
using pure NumPy + onnxruntime (no PyTorch / torchaudio / librosa required).
Degrades gracefully (`available == False`) when the model file is absent.
"""

from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Optional

import numpy as np

MODEL_FILENAME = "3dspeaker_speech_campplus_sv_en_voxceleb_16k.onnx"
MODEL_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
    "speaker-recongition-models/3dspeaker_speech_campplus_sv_en_voxceleb_16k.onnx"
)
MODEL_SHA256 = "98daf9bcf1c8abf3db374fec4c27a5eda7c58705bb3f180d057b085a72a88bb5"
DEFAULT_MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / MODEL_FILENAME

TARGET_SR = 16000
MIN_ACTIVE_SAMPLES = int(0.55 * TARGET_SR)
MIN_RAW_SAMPLES = int(0.75 * TARGET_SR)
MAX_SAMPLES = int(15.0 * TARGET_SR)
MIN_RMS = 0.005


def _resample_linear(pcm: np.ndarray, src_sr: int, dst_sr: int = TARGET_SR) -> np.ndarray:
    if src_sr == dst_sr or len(pcm) == 0:
        return pcm.astype(np.float32, copy=False)
    n_out = max(1, int(round(len(pcm) * float(dst_sr) / float(src_sr))))
    x_old = np.linspace(0.0, 1.0, num=len(pcm), endpoint=False)
    x_new = np.linspace(0.0, 1.0, num=n_out, endpoint=False)
    return np.interp(x_new, x_old, pcm).astype(np.float32)


def trim_silence(pcm: np.ndarray, sr: int = TARGET_SR) -> np.ndarray:
    """Keep active speech frames so leading/trailing silence does not dilute voiceprint."""
    x = np.asarray(pcm, dtype=np.float32).reshape(-1)
    if len(x) < sr // 4:
        return x
    frame = int(0.020 * sr)  # 20 ms
    n = len(x) // frame
    if n < 4:
        return x
    framed = x[: n * frame].reshape(n, frame)
    rms = np.sqrt(np.mean(framed ** 2, axis=1))
    peak = float(np.max(rms)) if len(rms) else 0.0
    if peak < MIN_RMS:
        return np.array([], dtype=np.float32)
    thresh = max(MIN_RMS * 0.8, peak * 0.08)
    active = np.where(rms >= thresh)[0]
    if len(active) == 0:
        return x
    # Keep active frames with +/- 2 frame collar
    keep = np.zeros(n, dtype=bool)
    for idx in active:
        lo = max(0, idx - 2)
        hi = min(n, idx + 3)
        keep[lo:hi] = True
    kept = framed[keep].reshape(-1)
    return kept if len(kept) >= MIN_ACTIVE_SAMPLES else x


def compute_fbank_80(pcm: np.ndarray, sr: int = TARGET_SR, n_mels: int = 80) -> np.ndarray:
    """Kaldi-compatible 80-dim log-Mel filterbank with global mean normalization."""
    x = np.asarray(pcm, dtype=np.float32).reshape(-1)
    frame_len = int(0.025 * sr)   # 400 samples at 16 kHz
    frame_step = int(0.010 * sr)  # 160 samples at 16 kHz
    if len(x) < frame_len:
        return np.zeros((0, n_mels), dtype=np.float32)

    x = x - float(np.mean(x))
    x = np.append(x[0], x[1:] - 0.97 * x[:-1]).astype(np.float32)

    n_fft = 512
    num_frames = 1 + (len(x) - frame_len) // frame_step
    if num_frames <= 0:
        return np.zeros((0, n_mels), dtype=np.float32)

    idx = np.arange(frame_len)[None, :] + np.arange(num_frames)[:, None] * frame_step
    frames = x[idx].copy()
    frames -= frames.mean(axis=1, keepdims=True)
    # Povey window (Hann^0.85), matching Kaldi fbank defaults
    win = np.power(
        0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(frame_len, dtype=np.float32) / (frame_len - 1)),
        0.85,
    ).astype(np.float32)
    frames *= win[None, :]

    spec = np.fft.rfft(frames, n=n_fft)
    pow_spec = (spec.real ** 2 + spec.imag ** 2).astype(np.float32)

    fb = _mel_filterbank(sr=sr, n_fft=n_fft, n_mels=n_mels)
    mel_e = np.maximum(pow_spec @ fb.T, 1e-10)
    feats = np.log(mel_e).astype(np.float32)
    # Global mean normalization per 3D-Speaker Cam++ metadata (feature_normalize_type=global-mean)
    feats -= feats.mean(axis=0, keepdims=True)
    return feats


_FB_CACHE: dict[tuple[int, int, int], np.ndarray] = {}


def _mel_filterbank(sr: int = TARGET_SR, n_fft: int = 512, n_mels: int = 80) -> np.ndarray:
    key = (sr, n_fft, n_mels)
    cached = _FB_CACHE.get(key)
    if cached is not None:
        return cached
    hz2mel = lambda f: 1127.0 * np.log(1.0 + f / 700.0)
    mel2hz = lambda m: 700.0 * (np.exp(m / 1127.0) - 1.0)
    m_lo, m_hi = hz2mel(20.0), hz2mel(min(7600.0, sr / 2.0))
    hz_pts = mel2hz(np.linspace(m_lo, m_hi, n_mels + 2))
    fft_freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    fb = np.zeros((n_mels, len(fft_freqs)), dtype=np.float32)
    for m in range(n_mels):
        f_l, f_c, f_r = hz_pts[m], hz_pts[m + 1], hz_pts[m + 2]
        up = (fft_freqs - f_l) / max(f_c - f_l, 1e-6)
        dn = (f_r - fft_freqs) / max(f_r - f_c, 1e-6)
        fb[m] = np.maximum(0.0, np.minimum(up, dn))
    _FB_CACHE[key] = fb
    return fb


def l2_normalize(vec: np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-8:
        return arr
    return (arr / norm).astype(np.float32)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    va = l2_normalize(a)
    vb = l2_normalize(b)
    if va.shape != vb.shape or va.size == 0:
        return 0.0
    return float(np.clip(np.dot(va, vb), -1.0, 1.0))


def pack_embedding(vec: np.ndarray) -> bytes:
    return l2_normalize(vec).astype("<f4").tobytes()


def unpack_embedding(blob: Optional[bytes]) -> Optional[np.ndarray]:
    if not blob or len(blob) % 4 != 0:
        return None
    arr = np.frombuffer(blob, dtype="<f4").copy()
    return l2_normalize(arr) if arr.size > 0 else None


class VoiceprintExtractor:
    """Lazy-loading, thread-safe ONNX speaker voiceprint extractor."""

    def __init__(self, model_path: Optional[Path] = None):
        env_path = os.getenv("AETHER_SPEAKER_MODEL")
        self.model_path = Path(model_path or env_path or DEFAULT_MODEL_PATH)
        self._lock = threading.Lock()
        self._session = None
        self._input_name: Optional[str] = None
        self._load_error: Optional[str] = None

    @property
    def available(self) -> bool:
        if os.getenv("AETHER_SPEAKER_ID", "1") == "0":
            return False
        if not self.model_path.exists():
            return False
        try:
            import onnxruntime  # noqa: F401
            return True
        except Exception:
            return False

    @property
    def reason(self) -> str:
        if os.getenv("AETHER_SPEAKER_ID", "1") == "0":
            return "switched off (AETHER_SPEAKER_ID=0)"
        if not self.model_path.exists():
            return f"model missing ({self.model_path.name}; run scripts/fetch_voice_models.py)"
        if self._load_error:
            return self._load_error
        return "ready"

    def _ensure_session(self):
        if self._session is not None:
            return self._session
        with self._lock:
            if self._session is not None:
                return self._session
            if not self.available:
                return None
            try:
                import onnxruntime as ort
                opts = ort.SessionOptions()
                opts.intra_op_num_threads = 2
                opts.inter_op_num_threads = 1
                sess = ort.InferenceSession(
                    str(self.model_path),
                    sess_options=opts,
                    providers=["CPUExecutionProvider"],
                )
                self._input_name = sess.get_inputs()[0].name
                self._session = sess
                self._load_error = None
                return sess
            except Exception as exc:
                self._load_error = f"could not load {self.model_path.name}: {exc}"
                return None

    def extract(self, pcm: np.ndarray, sr: int = TARGET_SR) -> Optional[np.ndarray]:
        """Extract a normalized 512-d speaker embedding from mono PCM, or None if unavailable/too short."""
        sess = self._ensure_session()
        if sess is None or pcm is None or len(pcm) == 0:
            return None
        x = np.asarray(pcm, dtype=np.float32).reshape(-1)
        if sr != TARGET_SR:
            x = _resample_linear(x, sr, TARGET_SR)
        rms = float(np.sqrt(np.mean(x ** 2))) if len(x) else 0.0
        if rms < MIN_RMS or len(x) < MIN_RAW_SAMPLES:
            return None

        active = trim_silence(x, TARGET_SR)
        if len(active) < MIN_ACTIVE_SAMPLES:
            return None
        if len(active) > MAX_SAMPLES:
            active = active[:MAX_SAMPLES]

        feats = compute_fbank_80(active, TARGET_SR)
        if feats.shape[0] < 40:
            return None

        with self._lock:
            out = sess.run(None, {self._input_name: feats[None, :, :]})[0]
        return l2_normalize(out.reshape(-1))


_extractor: Optional[VoiceprintExtractor] = None


def get_voiceprint_extractor() -> VoiceprintExtractor:
    global _extractor
    if _extractor is None:
        _extractor = VoiceprintExtractor()
    return _extractor
