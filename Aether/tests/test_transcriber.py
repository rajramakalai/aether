"""core/transcriber.py: her misheard name is put back, and nano is asked on the GPU helper first, then the VM."""
import numpy as np

import core.transcriber as tr
from core.transcriber import Transcriber, fix_wake_name

AUDIO = np.zeros(16000, dtype="<f4").tobytes()


def test_misheard_names_at_the_start_become_aether():
    # What nano and the 2B model wrote on Master's own clips (asr_eval/RESULTS.md).
    assert fix_wake_name("Nathan, what did you find in the Explorer logs today?") == \
        "Aether, what did you find in the Explorer logs today?"
    assert fix_wake_name("Eta plays some music in the living room.") == "Aether plays some music in the living room."
    assert fix_wake_name("Ether, play some music") == "Aether, play some music"
    assert fix_wake_name("Hey Nathar, are you there?") == "Hey Aether, are you there?"


def test_ordinary_words_and_later_names_are_left_alone():
    for text in ("Either way, check the logs.", "Neither of them worked.", "Call Nathan tomorrow.",
                 "Etazone is a word nobody says.", "Set a timer for 25 minutes."):
        assert fix_wake_name(text) == text


class FakeHelper:
    def __init__(self, answer):
        self.answer, self.configured, self.url = answer, True, "http://helper"

    def transcribe(self, samples):
        return self.answer


def test_the_gpu_helper_answers_first(monkeypatch):
    monkeypatch.setattr(tr, "get_gpu_helper", lambda: FakeHelper({"text": "Nathan, hello", "device": "cuda"}))
    t = Transcriber(local_url="http://vm")
    monkeypatch.setattr(t, "_local", lambda s: (_ for _ in ()).throw(AssertionError("VM asked")))
    out = t.transcribe(AUDIO)
    assert out["source"] == "helper" and out["text"] == "Aether, hello" and out["heard"] == "Nathan, hello"
    assert t.counts == {"helper": 1, "vm": 0, "failed": 0}


def test_the_vm_copy_answers_when_the_helper_is_off(monkeypatch):
    monkeypatch.setattr(tr, "get_gpu_helper", lambda: FakeHelper(None))
    t = Transcriber(local_url="http://vm")
    monkeypatch.setattr(t, "_local", lambda s: {"text": "Why is the VM using so much memory?", "device": "cpu"})
    out = t.transcribe(AUDIO)
    assert out["source"] == "vm" and out["device"] == "cpu"


def test_nothing_answers_gives_none_so_the_browser_keeps_its_words(monkeypatch):
    monkeypatch.setattr(tr, "get_gpu_helper", lambda: FakeHelper(None))
    t = Transcriber(local_url="http://127.0.0.1:9")  # nothing listens there
    assert t.transcribe(AUDIO) is None
    assert t.counts["failed"] == 1 and t.last_error.startswith("vm:")


def test_switched_off_says_so(monkeypatch):
    monkeypatch.setattr(tr, "VOICE_TRANSCRIBER", "off")
    status = Transcriber().status()
    assert status["on"] is False and "AETHER_VOICE_TRANSCRIBER=off" in status["reason"]
