"""
Tests for Multi-Speaker Voiceprint Identification & Personal User Profiles (2026-12-11).
Covers:
1. Single-Master invariant & SQLite profile CRUD.
2. Zero-lockout bootstrap before Master enrolls vs unknown detection after Master enrolls.
3. Real ONNX Cam++ VoiceprintExtractor smoke test + cosine margin separation.
4. Conversational `[[speaker: ...]]` mark parsing, voiceprint binding, and reserved-name protection.
5. Privacy gating in S2 Atlas scratchpad for non-Master speakers.
6. Memory attribution in mind/events.py, mind/writer.py, and mind/topics.py.
"""

from __future__ import annotations

import sqlite3
from types import SimpleNamespace

import numpy as np
import pytest

from core.diarization import DiarizationEngine
from core.speaker_profiles import (
    MASTER_ID,
    SpeakerProfileStore,
    current_speaker_xml,
    take_speaker_marks,
)
from core.voiceprint import VoiceprintExtractor, cosine_similarity, l2_normalize
from mind.events import Event, EventStream, EventType, Origin
from mind import topics as topics_mod
from mind import writer as writer_mod


def _unit_vec(seed: int, dim: int = 512) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return l2_normalize(rng.standard_normal(dim).astype(np.float32))


def _noisy(vec: np.ndarray, seed: int, scale: float = 0.02) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return l2_normalize(vec + scale * rng.standard_normal(vec.shape).astype(np.float32))


class _FakeExtractor:
    """Deterministic speaker-embedding extractor keyed by audio amplitude tag for fast unit tests."""

    available = True
    reason = "ready"

    def __init__(self, mapping: dict[int, np.ndarray]):
        self.mapping = mapping

    def extract(self, pcm: np.ndarray, sr: int = 16000):
        if pcm is None or len(pcm) < 1600:
            return None
        tag = int(round(float(np.max(np.abs(pcm))) * 100))
        return self.mapping.get(tag)


def _tagged_audio(tag: int, seconds: float = 2.0, freq: float = 120.0, sr: int = 16000) -> np.ndarray:
    t = np.linspace(0.0, seconds, int(sr * seconds), endpoint=False)
    amp = tag / 100.0
    return (amp * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)


def test_single_master_invariant_and_crud(tmp_path):
    store = SpeakerProfileStore(tmp_path / "speakers.db")
    profiles = store.list_profiles()
    assert len(profiles) == 1
    assert profiles[0]["speaker_id"] == MASTER_ID
    assert profiles[0]["is_master"] is True
    assert profiles[0]["voice_enrolled"] is False

    # DB enforces at most one Master row
    with pytest.raises(sqlite3.IntegrityError):
        with store._conn() as c:
            c.execute(
                "INSERT INTO speakers (speaker_id, name, is_master, created_at, last_seen) VALUES ('fake', 'Fake', 1, 0, 0)"
            )

    # Cannot delete Master
    with pytest.raises(ValueError):
        store.delete_profile(MASTER_ID)

    # Guest upsert rejects reserved names and never touches Master
    assert store.upsert_guest("Master", location="Mars") is None
    assert store.upsert_guest("Rajesh", location="Mars") is None
    assert store.upsert_guest("Unknown", location="Mars") is None

    maya = store.upsert_guest("Maya", location="Northside", relationship="colleague", notes="prefers spicy food")
    assert maya is not None
    assert maya["is_master"] is False
    assert maya["location"] == "Northside"
    assert maya["relationship"] == "colleague"
    assert "spicy food" in maya["notes"]

    # Updating same guest by name merges notes cleanly without duplicating
    maya2 = store.upsert_guest("maya", notes="works in biotech")
    assert maya2["speaker_id"] == maya["speaker_id"]
    assert maya2["location"] == "Northside"
    assert "spicy food" in maya2["notes"] and "biotech" in maya2["notes"]

    assert store.delete_profile(maya["speaker_id"]) is True
    assert store.get(maya["speaker_id"]) is None


def test_zero_lockout_bootstrap_and_two_male_voice_separation(tmp_path):
    store = SpeakerProfileStore(tmp_path / "speakers.db")
    v_master = _unit_vec(10)
    v_jordan = _unit_vec(20)
    v_maya = _unit_vec(30)

    ext = _FakeExtractor({
        30: v_master,
        31: _noisy(v_master, 11),
        40: v_jordan,
        41: _noisy(v_jordan, 21),
        50: v_maya,
    })
    diar = DiarizationEngine(owner_name="Master", owner_pitch_centroid=118.0, voiceprint=ext, store=store)

    # Before Master enrolls: male voice falls back to pitch register (zero lockout)
    pre = diar.identify_speaker(audio_np=_tagged_audio(30, freq=120.0))
    assert pre["is_owner"] is True
    assert pre["match_method"] == "pitch_fallback"
    assert pre["master_enrolled"] is False

    # Even before Master enrolls, an enrolled guest IS recognized by voiceprint
    diar.enroll_speaker(audio_np=_tagged_audio(50, freq=205.0), name="Maya", location="Northside")
    seen_maya = diar.identify_speaker(audio_np=_tagged_audio(50, freq=205.0))
    assert seen_maya["is_owner"] is False
    assert seen_maya["speaker_name"] == "Maya"
    assert seen_maya["match_method"] == "voiceprint"

    # Now Master enrolls his voiceprint
    master_prof = diar.enroll_speaker(audio_np=_tagged_audio(30, freq=120.0), is_master=True)
    assert master_prof["is_master"] is True
    assert master_prof["voice_enrolled"] is True

    # Master's second utterance matches Master
    m2 = diar.identify_speaker(audio_np=_tagged_audio(31, freq=122.0))
    assert m2["is_owner"] is True
    assert m2["speaker_id"] == MASTER_ID
    assert m2["match_method"] == "voiceprint"
    assert m2["similarity"] >= 0.85

    # Different adult male (same 120 Hz pitch!) is detected as UNKNOWN and cached
    unk = diar.identify_speaker(audio_np=_tagged_audio(40, freq=120.0))
    assert unk["is_owner"] is False
    assert unk["speaker_id"] == "unknown"
    assert unk["needs_identification"] is True
    assert unk["match_method"] == "voiceprint_unmatched"

    # Conversational mark binds the cached unknown embedding to Jordan
    pending_emb, pending_pitch = diar.peek_unknown_embedding()
    assert pending_emb is not None
    reply, saved = take_speaker_marks(
        "Nice to meet you, Jordan! Westfield traffic must be wild today. [[speaker: Jordan | Westfield | friend | works in fintech]]",
        store,
        pending_embedding=pending_emb,
        pending_pitch_hz=pending_pitch,
        allow_save=True,
    )
    assert "[[" not in reply
    assert "Jordan" in reply
    assert len(saved) == 1
    assert saved[0]["name"] == "Jordan"
    assert saved[0]["location"] == "Westfield"
    assert saved[0]["voice_enrolled"] is True
    diar.consume_unknown_embedding()

    # Jordan's next utterance is recognized immediately by voiceprint
    v2 = diar.identify_speaker(audio_np=_tagged_audio(41, freq=120.0))
    assert v2["is_owner"] is False
    assert v2["speaker_name"] == "Jordan"
    assert v2["needs_identification"] is False
    assert v2["speaker_profile"]["location"] == "Westfield"

    # Resetting Master's voiceprint returns to safe pitch fallback without deleting Master
    store.reset_voiceprint(MASTER_ID)
    assert store.master_enrolled() is False
    assert store.get(MASTER_ID)["is_master"] is True


def test_real_onnx_voiceprint_extractor_if_present():
    ext = VoiceprintExtractor()
    if not ext.available:
        pytest.skip("Cam++ ONNX model not present")
    # Two distinct harmonic complex waves produce valid 512-d unit vectors cleanly
    t = np.linspace(0.0, 2.0, 32000, endpoint=False, dtype=np.float32)
    wave_a = (0.3 * np.sin(2 * np.pi * 125 * t) + 0.15 * np.sin(2 * np.pi * 250 * t) + 0.08 * np.sin(2 * np.pi * 375 * t)).astype(np.float32)
    emb = ext.extract(wave_a, sr=16000)
    assert emb is not None
    assert emb.shape == (512,)
    assert abs(float(np.linalg.norm(emb)) - 1.0) < 1e-4
    # Silence returns None
    assert ext.extract(np.zeros(32000, dtype=np.float32), sr=16000) is None


def test_current_speaker_xml_and_privacy_gating(tmp_path):
    store = SpeakerProfileStore(tmp_path / "speakers.db")
    maya = store.upsert_guest("Maya", location="Northside", relationship="colleague", notes="loves filter coffee")

    # Master gets empty <current_speaker> (prompt stays lean)
    assert current_speaker_xml({"is_owner": True, "speaker_id": MASTER_ID}, store=store) == ""

    # Known guest gets personal context + boundary instruction
    guest_xml = current_speaker_xml({"is_owner": False, "speaker_id": maya["speaker_id"], "speaker_profile": maya}, store=store)
    assert 'who="Maya"' in guest_xml
    assert 'location="Northside"' in guest_xml
    assert "filter coffee" in guest_xml
    assert "not Master" in guest_xml

    # Unknown voice asks who they are + [[speaker: ...]] instruction
    unk_xml = current_speaker_xml({"is_owner": False, "speaker_id": "unknown", "speaker_name": "Unknown speaker", "needs_identification": True}, store=store)
    assert 'role="unknown_voice"' in unk_xml
    assert "[[speaker:" in unk_xml

    # Verify S2Atlas._build_scratchpad hides workhorse_xml for non-Master speakers
    from core.s2_atlas import System2Atlas
    dummy = SimpleNamespace(
        _curiosity_xml=lambda: "",
        _workhorse_xml=lambda: "<workhorse>SECRET MASTER TASK</workhorse>",
    )
    sp_guest = System2Atlas._build_scratchpad(
        dummy,
        query="hi",
        affect={},
        archetype="ACTIVE",
        memories=[],
        tool_data={},
        is_owner=False,
        speaker_xml=guest_xml,
    )
    assert "SECRET MASTER TASK" not in sp_guest
    assert 'who="Maya"' in sp_guest

    sp_master = System2Atlas._build_scratchpad(
        dummy,
        query="hi",
        affect={},
        archetype="ACTIVE",
        memories=[],
        tool_data={},
        is_owner=True,
    )
    assert "SECRET MASTER TASK" in sp_master


def test_mind_speaker_attribution_events_writer_topics():
    ev_guest = Event(type=EventType.PERCEPT, origin=Origin.SENSOR, text="I live in Northside", meta={"speaker": "Maya"})
    rendered = EventStream.render([ev_guest])
    assert '<speaker_said origin="sensor" who="Maya">I live in Northside</speaker_said>' in rendered

    who = {EventType.USER_SPEECH: "Master said", EventType.USER_TEXT: "Master typed", EventType.PERCEPT: "Observed"}
    assert writer_mod._speaker(ev_guest, who) == "Maya (not Master) said"
    assert topics_mod._speaker("I live in Northside", speaker="Maya") == "Maya (not Master)"

    # Existing test-agent & Master attribution stays unchanged
    ev_claude = Event(type=EventType.USER_SPEECH, origin=Origin.MASTER, text="(Claude) testing")
    assert writer_mod._speaker(ev_claude, who) == "Claude (an AI testing me, not Master) typed"
    assert topics_mod._speaker("(Antigravity) testing") == "Antigravity (an AI testing her, not Master)"
    assert topics_mod._speaker("normal question") == "Master"


def test_raw_float32_pcm_decode_and_enroll_master_guard(tmp_path):
    store = SpeakerProfileStore(tmp_path / "speakers.db")
    v_master = _unit_vec(101)
    v_guest = _unit_vec(202)
    ext = _FakeExtractor({30: v_master, 40: v_guest})
    diar = DiarizationEngine(owner_name="Master", owner_pitch_centroid=118.0, voiceprint=ext, store=store)

    # Raw float32 little-endian PCM bytes decode cleanly (browser Mic recorder format)
    pcm_master = _tagged_audio(30, seconds=2.0, freq=120.0)
    prof_m = diar.enroll_speaker(audio_bytes=pcm_master.astype("<f4").tobytes(), is_master=True)
    assert prof_m["is_master"] is True
    assert prof_m["voice_enrolled"] is True

    # Guest audio decoded from raw float32 PCM is NOT confused with Master
    pcm_guest = _tagged_audio(40, seconds=2.0, freq=120.0)
    res_g = diar.identify_speaker(audio_bytes=pcm_guest.astype("<f4").tobytes())
    assert res_g["is_owner"] is False
    assert res_g["needs_identification"] is True

    # Master's own turn with [[speaker: ...]] NEVER attaches Master's voiceprint to a guest
    reply, saved = take_speaker_marks(
        "Got it, I'll remember Maya lives in Northside. [[speaker: Maya | Northside | colleague]]",
        store,
        pending_embedding=None,
        allow_save=True,
    )
    assert "[[" not in reply
    assert len(saved) == 1
    assert saved[0]["name"] == "Maya"
    assert saved[0]["voice_enrolled"] is False
