import sys
from pathlib import Path

import pytest

AETHER_DIR = Path(__file__).resolve().parent.parent
for p in (AETHER_DIR, AETHER_DIR / "tests"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from core import language_mode
from heldout_addressing_set import HELDOUT
from mind.gate import SPEAK_THRESHOLD, AddressingGate, get_gate
from mind.social import SocialMind


@pytest.fixture(scope="module")
def gate():
    g = get_gate()
    assert g.trained, "run scripts/train_addressing_gate.py"
    return g


@pytest.fixture(autouse=True)
def english(monkeypatch, tmp_path):
    monkeypatch.setattr(language_mode, "_PATH", tmp_path / "m.json")
    monkeypatch.setattr(language_mode, "_mode", "english")


@pytest.fixture(autouse=True)
def calm(gate):
    """Every test starts unrestrained, with no doubt held open, and never touches the owner's saved state."""
    old = gate._social
    gate.social = SocialMind(gate.embedder, path=None)
    yield
    gate.social = old


def test_push_to_talk_always_engages_and_memos_stay_silent(gate):
    assert gate.decide("what's the weather", direct=True).action == "speak"
    assert gate.decide("take a note buy milk", direct=True).action == "note"


def test_a_request_to_be_quiet_wins_even_with_the_name_in_it(gate):
    d = gate.decide("Aether, don't speak now", direct=False)
    assert d.action == "observe" and d.source == "directive:less"


def test_name_as_vocative_engages_and_note_cues_are_memos(gate):
    assert gate.decide("Aether, what is the market doing today?").action == "speak"
    assert gate.decide("remember to renew the domain on friday").action == "note"


def test_other_voices_need_the_name_or_push_to_talk(gate):
    d = gate.decide("what's the status of the deployment", is_owner=False)
    assert d.action == "observe" and d.source == "rule:not_owner"
    assert gate.decide("Aether, what's the status?", is_owner=False).action == "speak"


def test_a_tanglish_request_to_be_quiet_is_understood_in_tanglish_mode(gate):
    language_mode._mode = "tanglish"
    assert gate.decide("Aether, konjam summa iru").source == "directive:less"


def test_family_talk_is_not_for_aether_and_a_direct_question_is(gate):
    assert gate.decide("dinner is ready come and eat").action == "observe"
    assert gate.decide("papa homework mudichitiya").action == "observe"
    assert gate.decide("what's the status of the deployment").action == "speak"
    assert gate.decide("deploy status enna").action == "speak"


def test_a_reply_only_counts_when_aether_just_spoke(gate):
    said = "I can open the dashboard if you like."
    assert gate.decide("yes go ahead", secs_since_agent_spoke=3, agent_text=said).action == "speak"
    assert gate.decide("yes go ahead", secs_since_agent_spoke=120, agent_text=said).action == "observe"
    assert gate.decide("yes go ahead").action == "observe"


def test_held_out_accuracy_and_few_interruptions(gate):
    right = wrong_speak = 0
    for text, recent, want in HELDOUT:
        gate.social.reset()               # each held-out line is judged on its own
        d = gate.decide(text, secs_since_agent_spoke=3 if recent else None,
                        agent_text="I checked that and here is what I found." if recent else None)
        right += int((d.action if d.action != "wait" else "observe") == want)
        wrong_speak += int(d.action == "speak" and want != "speak")
    assert right / len(HELDOUT) >= 0.85
    assert wrong_speak <= 2


def test_untrained_gate_reports_it(tmp_path):
    g = AddressingGate(model_path=tmp_path / "missing.npz")
    assert not g.trained
    with pytest.raises(RuntimeError):
        g.classify("hello", False)


def test_what_he_says_after_her_question_is_his_answer(gate):
    long_reply = "Yes that is what I'm asking for but more specifically where does it actually run?"
    asked = "Does that sound like the direction you want to go?"
    d = gate.decide(long_reply, secs_since_agent_spoke=61, agent_text=asked)
    assert (d.action, d.source) == ("speak", "rule:answers_her_question")
    assert gate.decide("pass me the salt", secs_since_agent_spoke=400, agent_text=asked).source != "rule:answers_her_question"
    assert gate.decide("pass me the salt", secs_since_agent_spoke=61, agent_text=asked, is_owner=False).action == "observe"


def test_warming_up_prepares_the_example_phrases(gate):
    from mind.gate import warm_gate
    warm_gate(gate)
    assert gate.social.reader._cache
