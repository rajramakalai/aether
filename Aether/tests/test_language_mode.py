import sys
from pathlib import Path

import pytest

AETHER_DIR = Path(__file__).resolve().parent.parent
if str(AETHER_DIR) not in sys.path:
    sys.path.insert(0, str(AETHER_DIR))

from core import language_mode
from core.turn_arbiter import TurnArbiter, chatter_cues, note_cues


@pytest.fixture(autouse=True)
def isolated_mode(tmp_path, monkeypatch):
    monkeypatch.setattr(language_mode, "_PATH", tmp_path / "language_mode.json")
    monkeypatch.setattr(language_mode, "_mode", None)
    monkeypatch.delenv("AETHER_LANGUAGE_MODE", raising=False)
    yield
    language_mode._mode = None


def test_english_is_the_default_and_asks_for_indian_english_speech():
    assert language_mode.get_language_mode() == "english"
    assert language_mode.stt_lang() == "en-IN"


def test_switching_to_tanglish_changes_speech_language_and_persists():
    language_mode.set_language_mode("tanglish")
    assert language_mode.stt_lang() == "ta-IN"
    language_mode._mode = None                       # a restart reads it back from disk
    assert language_mode.get_language_mode() == "tanglish"


def test_unknown_mode_is_rejected():
    with pytest.raises(KeyError):
        language_mode.set_language_mode("klingon")


def test_tanglish_cues_are_only_active_in_tanglish_mode():
    assert not any("mudichitiya" in p for p in chatter_cues())
    assert not any("vaanganum" in p for p in note_cues())
    language_mode.set_language_mode("tanglish")
    assert any("mudichitiya" in p for p in chatter_cues())
    assert any("vaanganum" in p for p in note_cues())


def test_arbiter_treats_tanglish_banter_as_ambient_only_in_tanglish_mode():
    arb = TurnArbiter()
    said = "Papa, homework ellam mudichitiya ma? Polam va."
    kw = dict(pitch_hz=118.0, is_direct_addressing=False)
    assert arb.arbitrate(said, **kw)["action"] != "AMBIENT_ROOM_CHATTER"
    language_mode.set_language_mode("tanglish")
    assert arb.arbitrate(said, **kw)["action"] == "AMBIENT_ROOM_CHATTER"
