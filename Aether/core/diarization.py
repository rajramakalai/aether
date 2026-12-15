"""
Aether Speaker Diarization, Voiceprint Recognition & Voice Register Engine.

Primary identification uses local 3D-Speaker Cam++ ONNX 512-d speaker embeddings
compared against enrolled profiles in SpeakerProfileStore (One Master + named guests).
Falls back cleanly to framed 64 ms autocorrelation F0 pitch estimation whenever the
ONNX model is absent, audio is unavailable (pitch_hint only), or Master has not yet
enrolled his voiceprint (preventing false lockout before first enrollment).
"""

from __future__ import annotations

import io
import os
import threading
import time
import wave
from typing import Any, Dict, Optional, Tuple

import numpy as np
from scipy.signal import correlate

from core.speaker_profiles import (
    ADAPT_THRESHOLD,
    MARGIN_THRESHOLD,
    MASTER_ID,
    MATCH_THRESHOLD,
    SpeakerProfileStore,
    get_speaker_store,
)
from core.voiceprint import VoiceprintExtractor, get_voiceprint_extractor


class DiarizationEngine:
    """
    Hybrid Voiceprint + Acoustic Pitch Speaker Diarization Engine.
    """

    def __init__(
        self,
        owner_name: str = "Master",
        owner_pitch_centroid: float = 118.0,
        voiceprint: Optional[VoiceprintExtractor] = None,
        store: Optional[SpeakerProfileStore] = None,
        use_voiceprint: bool = True,
    ):
        self.owner_name = owner_name
        self.owner_centroid = owner_pitch_centroid
        self.owner_min_pitch = 85.0
        self.owner_max_pitch = 155.0

        # Known vocal registers (fallback when voiceprint unavailable / unenrolled)
        self.female_min_pitch = 158.0
        self.female_max_pitch = 255.0
        self.child_min_pitch = 255.0
        self.child_max_pitch = 420.0

        # Stats
        self.owner_utterance_count = 0
        self.other_utterance_count = 0

        self.use_voiceprint = use_voiceprint
        self._voiceprint = voiceprint
        self._store = store
        self._unknown_lock = threading.Lock()
        self._last_unknown: Optional[Tuple[np.ndarray, float, float]] = None  # (embedding, pitch_hz, ts)

    @property
    def voiceprint(self) -> Optional[VoiceprintExtractor]:
        if not self.use_voiceprint:
            return None
        if self._voiceprint is None:
            self._voiceprint = get_voiceprint_extractor()
        return self._voiceprint

    @property
    def store(self) -> Optional[SpeakerProfileStore]:
        if not self.use_voiceprint:
            return None
        if self._store is None:
            self._store = get_speaker_store()
        return self._store

    def calibrate_owner(self, pitch_hz: float) -> bool:
        """Calibrates the owner's vocal pitch centroid with a smooth moving average."""
        if 75.0 <= pitch_hz <= 170.0:
            self.owner_centroid = round(0.7 * self.owner_centroid + 0.3 * pitch_hz, 1)
            self.owner_min_pitch = max(70.0, self.owner_centroid - 35.0)
            self.owner_max_pitch = min(160.0, self.owner_centroid + 35.0)
            self.owner_utterance_count += 1
            return True
        return False

    @staticmethod
    def _resample_1d(arr: np.ndarray, src_sr: int, target_sr: int) -> np.ndarray:
        if src_sr == target_sr or len(arr) == 0:
            return arr.astype(np.float32, copy=False)
        n_out = max(1, int(round(len(arr) * float(target_sr) / float(src_sr))))
        x_old = np.linspace(0.0, 1.0, num=len(arr), endpoint=False)
        x_new = np.linspace(0.0, 1.0, num=n_out, endpoint=False)
        return np.interp(x_new, x_old, arr).astype(np.float32)

    def decode_audio_to_pcm(self, audio_bytes: bytes, target_sr: int = 16000) -> Tuple[np.ndarray, float]:
        """
        Decodes in-memory WebM / OGG / WAV / MP3 audio bytes (or raw float32 PCM)
        into a 16 kHz float32 NumPy array. Returns (pcm_array, rms_energy).
        """
        if not audio_bytes or len(audio_bytes) < 300:
            return np.array([], dtype=np.float32), 0.0

        # 1. PyAV stream decoding (WebM, OGG, Opus, AAC)
        try:
            import av
            container = av.open(io.BytesIO(audio_bytes))
            if container.streams.audio:
                stream = container.streams.audio[0]
                resampler = av.AudioResampler(format="fltp", layout="mono", rate=target_sr)
                samples = []
                for frame in container.decode(stream):
                    for resampled_frame in resampler.resample(frame):
                        samples.append(resampled_frame.to_ndarray())
                if samples:
                    pcm = np.concatenate(samples, axis=1).squeeze().astype(np.float32)
                    rms = float(np.sqrt(np.mean(pcm ** 2))) if len(pcm) > 0 else 0.0
                    return pcm, rms
        except Exception:
            pass

        # 2. Soundfile fallback (WAV, FLAC, OGG)
        try:
            import soundfile as sf
            data, sr = sf.read(io.BytesIO(audio_bytes))
            if data.ndim > 1:
                data = np.mean(data, axis=1)
            pcm = self._resample_1d(data.astype(np.float32), int(sr), target_sr)
            rms = float(np.sqrt(np.mean(pcm ** 2))) if len(pcm) > 0 else 0.0
            return pcm, rms
        except Exception:
            pass

        # 3. Wave module fallback
        try:
            with wave.open(io.BytesIO(audio_bytes), "rb") as wf:
                n_channels = wf.getnchannels()
                sampwidth = wf.getsampwidth()
                framerate = wf.getframerate()
                raw_data = wf.readframes(wf.getnframes())
                dtype_map = {1: np.int8, 2: np.int16, 4: np.int32}
                dt = dtype_map.get(sampwidth, np.int16)
                arr = np.frombuffer(raw_data, dtype=dt).astype(np.float32)
                mono = np.mean(arr.reshape(-1, n_channels), axis=1) if n_channels >= 2 else arr
                mono = mono / float(2 ** (8 * sampwidth - 1))
                pcm = self._resample_1d(mono, int(framerate), target_sr)
                rms = float(np.sqrt(np.mean(pcm ** 2))) if len(pcm) > 0 else 0.0
                return pcm, rms
        except Exception:
            pass

        # 4. Raw 16 kHz little-endian float32 PCM fallback (only if values look like audio in [-1.5, 1.5])
        if len(audio_bytes) % 4 == 0 and len(audio_bytes) >= 1600:
            try:
                raw = np.frombuffer(audio_bytes, dtype="<f4")
                if np.all(np.isfinite(raw)) and float(np.max(np.abs(raw))) <= 1.5:
                    pcm = raw.astype(np.float32, copy=True)
                    rms = float(np.sqrt(np.mean(pcm ** 2))) if len(pcm) > 0 else 0.0
                    return pcm, rms
            except Exception:
                pass

        return np.array([], dtype=np.float32), 0.0

    def estimate_pitch_f0(self, audio_np: np.ndarray, sr: int = 16000) -> float:
        """
        Estimates fundamental frequency (F0) using framed normalized autocorrelation
        (64 ms frames, 32 ms hop) and returns the median voiced F0 across speech.
        """
        if audio_np is None or len(audio_np) < 512:
            return 0.0

        sig = np.asarray(audio_np, dtype=np.float32).reshape(-1)
        sig = sig - np.mean(sig)
        if float(np.max(np.abs(sig))) < 0.01:
            return 0.0

        min_lag = max(1, int(sr / 420.0))
        max_lag = int(sr / 70.0)
        frame_len = min(len(sig), max(1024, max_lag * 3))
        hop = max(256, frame_len // 2)

        pitches = []
        max_frames = 120
        step = max(hop, (len(sig) - frame_len) // max_frames) if len(sig) > frame_len + hop * max_frames else hop
        for start in range(0, max(1, len(sig) - frame_len + 1), step):
            frame = sig[start : start + frame_len]
            if len(frame) < max_lag + 16:
                continue
            frame = frame - np.mean(frame)
            if float(np.sqrt(np.mean(frame ** 2))) < 0.012:
                continue
            windowed = frame * np.hanning(len(frame))
            corr = correlate(windowed, windowed, mode="full")
            corr = corr[len(corr) // 2 :]
            if corr[0] <= 1e-8 or max_lag >= len(corr):
                continue
            search_corr = corr[min_lag:max_lag]
            if len(search_corr) == 0:
                continue
            peak_rel = int(np.argmax(search_corr))
            peak_lag = min_lag + peak_rel
            if corr[peak_lag] > 0.25 * corr[0]:
                pitches.append(sr / peak_lag)

        if not pitches:
            return 0.0
        return float(round(float(np.median(pitches)), 1))

    def remember_unknown_embedding(self, emb: np.ndarray, pitch_hz: float = 0.0) -> None:
        with self._unknown_lock:
            self._last_unknown = (emb.copy(), float(pitch_hz or 0.0), time.time())

    def peek_unknown_embedding(self, max_age_s: float = 180.0) -> Tuple[Optional[np.ndarray], float]:
        with self._unknown_lock:
            if self._last_unknown is None:
                return None, 0.0
            emb, pitch_hz, ts = self._last_unknown
            if time.time() - ts > max_age_s:
                return None, 0.0
            return emb.copy(), pitch_hz

    def consume_unknown_embedding(self, max_age_s: float = 180.0) -> Tuple[Optional[np.ndarray], float]:
        with self._unknown_lock:
            if self._last_unknown is None:
                return None, 0.0
            emb, pitch_hz, ts = self._last_unknown
            self._last_unknown = None
            if time.time() - ts > max_age_s:
                return None, 0.0
            return emb.copy(), pitch_hz

    def enroll_speaker(
        self,
        *,
        audio_bytes: Optional[bytes] = None,
        audio_np: Optional[np.ndarray] = None,
        sr: int = 16000,
        name: str = "",
        is_master: bool = False,
        relationship: str = "",
        location: str = "",
        notes: str = "",
        speaker_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Enroll or update a speaker profile (Master or guest) with real audio."""
        st = self.store
        if st is None:
            raise RuntimeError("Speaker profile store is disabled.")
        pcm = None
        if audio_bytes is not None and len(audio_bytes) > 0:
            pcm, _ = self.decode_audio_to_pcm(audio_bytes, target_sr=16000)
            sr = 16000
        elif audio_np is not None and len(audio_np) > 0:
            pcm = np.asarray(audio_np, dtype=np.float32).reshape(-1)

        emb = None
        pitch_hz = 0.0
        if pcm is not None and len(pcm) > 0:
            pitch_hz = self.estimate_pitch_f0(pcm, sr=sr)
            vp = self.voiceprint
            if vp is not None and vp.available:
                emb = vp.extract(pcm, sr=sr)
                if emb is None:
                    raise ValueError(
                        "Audio clip was too short or too quiet for a voiceprint — please speak for at least 1.5 seconds."
                    )
            else:
                raise RuntimeError(vp.reason if vp is not None else "Voiceprint model unavailable.")

        if is_master:
            if pitch_hz > 0:
                self.calibrate_owner(pitch_hz)
            prof = st.enroll_master(embedding=emb, pitch_hz=pitch_hz, location=location or None, notes=notes or None)
            return prof

        prof = st.upsert_guest(
            name=name,
            location=location,
            relationship=relationship,
            notes=notes,
            embedding=emb,
            pitch_hz=pitch_hz,
            speaker_id=speaker_id,
        )
        if prof is None:
            raise ValueError("Please provide a valid person name (not a reserved name like Master or Unknown).")
        return prof

    def identify_speaker(
        self,
        audio_bytes: Optional[bytes] = None,
        audio_np: Optional[np.ndarray] = None,
        pitch_hint: Optional[float] = None,
        sr: int = 16000,
    ) -> Dict[str, Any]:
        """
        Identifies the speaker from raw audio bytes, a PCM array, or a client pitch hint.
        Uses local Cam++ voiceprint matching first when audio and enrolled profiles exist,
        falling back cleanly to F0 vocal register classification when unavailable or unenrolled.
        """
        pitch_hz = 0.0
        rms_energy = 0.0
        pcm: Optional[np.ndarray] = None

        if audio_bytes is not None and len(audio_bytes) > 0:
            pcm, rms_energy = self.decode_audio_to_pcm(audio_bytes, target_sr=16000)
            sr = 16000
        elif audio_np is not None and len(audio_np) > 0:
            pcm = np.asarray(audio_np, dtype=np.float32).reshape(-1)
            rms_energy = float(np.sqrt(np.mean(pcm ** 2)))

        if pcm is not None and len(pcm) > 0:
            pitch_hz = self.estimate_pitch_f0(pcm, sr=sr)
        elif pitch_hint is not None and pitch_hint > 0:
            pitch_hz = float(pitch_hint)

        vp = self.voiceprint
        st = self.store
        vp_ready = bool(vp is not None and vp.available)
        master_is_enrolled = bool(st is not None and st.master_enrolled())

        # 1. Voiceprint identification (preferred whenever real audio & enrolled profiles exist)
        if pcm is not None and len(pcm) > 0 and vp_ready and st is not None and st.any_voice_enrolled():
            emb = vp.extract(pcm, sr=sr)
            if emb is not None:
                matched, best_score, runner_up = st.match_embedding(
                    emb, threshold=MATCH_THRESHOLD, margin=MARGIN_THRESHOLD
                )
                if matched is not None:
                    is_master = bool(matched["is_master"])
                    # Gentle online adaptation only on very confident, clear utterances
                    dur_s = len(pcm) / float(sr or 16000)
                    if best_score >= ADAPT_THRESHOLD and dur_s >= 1.5:
                        try:
                            st.update_voiceprint(matched["speaker_id"], emb, pitch_hz=pitch_hz, adaptive=True)
                        except Exception:
                            pass
                    else:
                        try:
                            st.touch(matched["speaker_id"])
                        except Exception:
                            pass
                    if is_master:
                        self.owner_utterance_count += 1
                    else:
                        self.other_utterance_count += 1
                    display = f"{self.owner_name} (Owner)" if is_master else matched["name"]
                    tag = (
                        f"Voiceprint: {matched['name']}"
                        + (f" ({matched['location']})" if matched.get("location") and not is_master else "")
                    )
                    return {
                        "speaker_id": matched["speaker_id"],
                        "speaker_name": display,
                        "is_owner": is_master,
                        "needs_identification": False,
                        "match_method": "voiceprint",
                        "similarity": best_score,
                        "runner_up_similarity": runner_up,
                        "pitch_hz": pitch_hz,
                        "profile_tag": tag,
                        "confidence": round(min(0.99, max(0.55, best_score)), 2),
                        "rms_energy": round(rms_energy, 4),
                        "voiceprint_ready": True,
                        "master_enrolled": master_is_enrolled,
                        "speaker_profile": matched,
                    }

                # No enrolled profile matched
                self.remember_unknown_embedding(emb, pitch_hz=pitch_hz)
                if master_is_enrolled:
                    self.other_utterance_count += 1
                    return {
                        "speaker_id": "unknown",
                        "speaker_name": "Unknown speaker",
                        "is_owner": False,
                        "needs_identification": True,
                        "match_method": "voiceprint_unmatched",
                        "similarity": best_score,
                        "runner_up_similarity": runner_up,
                        "pitch_hz": pitch_hz,
                        "profile_tag": "Unrecognized voice (not enrolled)",
                        "confidence": round(max(0.15, min(0.95, 1.0 - max(0.0, best_score))), 2),
                        "rms_energy": round(rms_energy, 4),
                        "voiceprint_ready": True,
                        "master_enrolled": True,
                        "speaker_profile": None,
                    }
                # Master has not enrolled his own voiceprint yet: fall through to pitch heuristic
                # so Master is never locked out before first enrollment.

        # 2. Pitch-based acoustic register fallback
        base_meta = {
            "needs_identification": False,
            "match_method": "pitch_fallback",
            "similarity": 0.0,
            "voiceprint_ready": vp_ready,
            "master_enrolled": master_is_enrolled,
            "speaker_profile": None,
        }

        if pitch_hz <= 0:
            return {
                "speaker_id": "ambient_unknown",
                "speaker_name": "Ambient Acoustic Source",
                "is_owner": True,  # Default to owner if unvoiced to prevent false lockout
                "pitch_hz": 0.0,
                "profile_tag": "Unvoiced / Ambient Energy",
                "confidence": 0.50,
                "rms_energy": round(rms_energy, 4),
                **base_meta,
            }

        if self.owner_min_pitch <= pitch_hz <= self.owner_max_pitch:
            dist = abs(pitch_hz - self.owner_centroid)
            conf = max(0.65, round(1.0 - (dist / 40.0) * 0.35, 2))
            self.owner_utterance_count += 1
            return {
                "speaker_id": "rajesh_owner",
                "speaker_name": f"{self.owner_name} (Owner)",
                "is_owner": True,
                "pitch_hz": pitch_hz,
                "profile_tag": "Adult Male Vocal Register (Owner)",
                "confidence": conf,
                "rms_energy": round(rms_energy, 4),
                **base_meta,
            }

        if self.female_min_pitch <= pitch_hz <= self.female_max_pitch:
            self.other_utterance_count += 1
            return {
                "speaker_id": "speaker_female",
                "speaker_name": "Speaker 2 (Female / Family)",
                "is_owner": False,
                "pitch_hz": pitch_hz,
                "profile_tag": "Higher Adult Register (Family)",
                "confidence": 0.88,
                "rms_energy": round(rms_energy, 4),
                **{**base_meta, "needs_identification": True},
            }

        if self.child_min_pitch <= pitch_hz <= self.child_max_pitch:
            self.other_utterance_count += 1
            return {
                "speaker_id": "speaker_child",
                "speaker_name": "Speaker 3 (Child)",
                "is_owner": False,
                "pitch_hz": pitch_hz,
                "profile_tag": "Child Vocal Register",
                "confidence": 0.90,
                "rms_energy": round(rms_energy, 4),
                **{**base_meta, "needs_identification": True},
            }

        is_low = pitch_hz < 85.0
        return {
            "speaker_id": "rajesh_owner" if is_low else "speaker_ambient",
            "speaker_name": f"{self.owner_name} (Owner - Low)" if is_low else "Ambient Guest",
            "is_owner": is_low,
            "pitch_hz": pitch_hz,
            "profile_tag": "Deep Vocal Register" if is_low else "Atypical Register",
            "confidence": 0.60,
            "rms_energy": round(rms_energy, 4),
            **{**base_meta, "needs_identification": not is_low},
        }


# Global Singleton
_diarization_engine: Optional[DiarizationEngine] = None


def get_diarization_engine() -> DiarizationEngine:
    global _diarization_engine
    if _diarization_engine is None:
        _diarization_engine = DiarizationEngine()
    return _diarization_engine
