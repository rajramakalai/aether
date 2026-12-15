"""
Aether's neural voices: Kokoro (emotion-blended style vectors) and Kyutai Pocket TTS. Both want a GPU and are only
installed on the workstation; the VM reaches them through the GPU helper (core/gpu_helper_service.py, core/gpu_helper_client.py).

Each synthesize_* returns WAV bytes, or None when the engine is not installed or fails (the caller then tries the
next way to speak and says which one spoke).
"""
import io
import re
from typing import Optional

import numpy as np

_kokoro_pipeline = None
_kokoro_voice_cache = {}
_pocket_tts_model = None
_pocket_voice_states = {}


def get_kokoro_pipeline():
    global _kokoro_pipeline
    if _kokoro_pipeline is None:
        try:
            from kokoro import KPipeline
            _kokoro_pipeline = KPipeline(lang_code='a')
        except Exception as e:
            print("Failed to initialize Kokoro:", e)
            return None
    return _kokoro_pipeline


def get_kokoro_voice(name: str):
    if name not in _kokoro_voice_cache:
        p = get_kokoro_pipeline()
        if p:
            try:
                _kokoro_voice_cache[name] = p.load_voice(name)
            except Exception as e:
                print(f"Notice: Kokoro voice {name} load:", e)
    return _kokoro_voice_cache.get(name)


def get_blended_kokoro_voice(emotion: str = "equanimity"):
    """
    Computes a continuous mathematical blend of Kokoro latent style vectors
    steered dynamically by Aether's Inside-Out emotional state.
    """
    heart = get_kokoro_voice("af_heart")
    bella = get_kokoro_voice("af_bella")
    nicole = get_kokoro_voice("af_nicole")
    sky = get_kokoro_voice("af_sky")
    sarah = get_kokoro_voice("af_sarah")
    fenrir = get_kokoro_voice("am_fenrir")

    if heart is None:
        return "af_heart"
    if bella is None or nicole is None:
        return heart

    from core.prosody_modulator import ProsodyModulator
    raw_emo = (emotion or "equanimity").lower().strip()
    emo = ProsodyModulator.STATE_TO_EMOTION.get(raw_emo, raw_emo)
    if emo in ["joy", "dopamine", "pride", "amusement"]:
        s = sky if sky is not None else bella
        return 0.55 * bella + 0.30 * s + 0.15 * heart
    elif emo in ["relief", "warmth", "bonding", "trust"]:
        return 0.60 * heart + 0.25 * nicole + 0.15 * bella
    elif emo in ["alarm", "anger", "friction", "startle", "serious", "analytical"]:
        if fenrir is not None and sarah is not None:
            return 0.50 * sarah + 0.35 * fenrir + 0.15 * heart
        return 0.65 * heart + 0.35 * bella
    elif emo in ["curious", "curiosity", "interest"]:
        s = sky if sky is not None else heart
        return 0.45 * s + 0.35 * bella + 0.20 * heart
    elif emo in ["sadness", "pain", "contrition", "fatigue"]:
        return 0.50 * heart + 0.40 * nicole + 0.10 * bella
    else:
        # Default Equanimity: Perfectly balanced warm executive persona
        return 0.50 * heart + 0.30 * bella + 0.20 * nicole


def get_pocket_tts_model():
    global _pocket_tts_model
    if _pocket_tts_model is None:
        try:
            from pocket_tts import TTSModel
            _pocket_tts_model = TTSModel.load_model()
            print("⚡ Kyutai Pocket TTS (Moshi Mimi Engine) initialized successfully.")
        except Exception as e:
            print("Pocket TTS init notice:", e)
            return None
    return _pocket_tts_model


def _wav(audio: np.ndarray, sample_rate: int) -> bytes:
    import soundfile as sf
    buf = io.BytesIO()
    sf.write(buf, audio, sample_rate, format='WAV')
    return buf.getvalue()


def synthesize_pocket(spoken_text: str, pocket_voice: str) -> Optional[bytes]:
    model = get_pocket_tts_model()
    if not model:
        return None
    try:
        clean_text = re.sub(r'[*_#`]', '', spoken_text).strip()
        if pocket_voice not in _pocket_voice_states:
            _pocket_voice_states[pocket_voice] = model.get_state_for_audio_prompt(pocket_voice)
        vstate = _pocket_voice_states[pocket_voice]
        audio_tensor = model.generate_audio(vstate, clean_text, frames_after_eos=2, copy_state=True)
        audio_np = audio_tensor.numpy() if hasattr(audio_tensor, 'numpy') else audio_tensor
        return _wav(audio_np, model.sample_rate)
    except Exception as e:
        print("Pocket TTS generation failed:", e)
        return None


def synthesize_kokoro(spoken_text: str, kokoro_voice: str, emotion: Optional[str], speed: float) -> Optional[bytes]:
    pipeline = get_kokoro_pipeline()
    if not pipeline:
        return None
    try:
        # Clean markdown characters while preserving phonetic breath cues
        clean_text = re.sub(r'[*_#`]', '', spoken_text).strip()
        clean_text = re.sub(r'\bRajesh\b', 'Master', clean_text, flags=re.IGNORECASE)

        # Calculate dynamic emotional pause duration between thought clauses
        from core.prosody_modulator import ProsodyModulator
        raw_emo = (emotion or "equanimity").lower().strip()
        dom_emo = ProsodyModulator.STATE_TO_EMOTION.get(raw_emo, raw_emo)
        if dom_emo in ["contrition", "sadness", "pain", "relief", "fatigue"]:
            pause_sec = 0.28
        elif dom_emo in ["alarm", "startle", "anger"]:
            pause_sec = 0.08
        elif dom_emo in ["pride", "curious", "friction"]:
            pause_sec = 0.16
        else:
            pause_sec = 0.20

        # Adaptive Dynamic Emotion Blend or single voice
        if kokoro_voice in ["blend_adaptive", "blend", "dynamic"]:
            effective_voice = get_blended_kokoro_voice(dom_emo)
        else:
            effective_voice = kokoro_voice

        generator = pipeline(clean_text, voice=effective_voice, speed=speed)
        segments = []
        for _, _, audio in generator:
            audio_data = audio.numpy() if hasattr(audio, 'numpy') else audio
            if len(audio_data) > 0:
                segments.append(audio_data)
        if not segments:
            return None

        silence_samples = np.zeros(int(24000 * pause_sec), dtype=np.float32)
        interleaved = []
        for idx, seg in enumerate(segments):
            interleaved.append(seg)
            if idx < len(segments) - 1:
                interleaved.append(silence_samples)
        full_audio = np.concatenate(interleaved) if len(interleaved) > 1 else segments[0]
        return _wav(full_audio, 24000)
    except Exception as e:
        print("Kokoro generation failed:", e)
        return None
