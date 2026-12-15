import sys
from pathlib import Path

import numpy as np
import pytest

AETHER_DIR = Path(__file__).resolve().parent.parent
for p in (AETHER_DIR, AETHER_DIR / "tests"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from core import language_mode
from heldout_social_set import ANSWERS, COMPLAINTS, DIRECTIVES, DURATIONS
from mind.config import SocialConfig
from mind.gate import SPEAK_THRESHOLD, get_gate
from mind.social import SocialMind, SocialReader

VEC = np.zeros(4, dtype=np.float32)


class Clock:
    def __init__(self):
        self.t = 1_000_000.0

    def __call__(self):
        return self.t


class FakeReader:
    """Says whatever the test sets, so the state logic is checked without a model."""
    def __init__(self):
        self.next = {}

    def directive(self, vec):
        return self.next.get("directive")

    def duration(self, vec):
        return self.next.get("duration", "unspecified")

    def answer(self, vec):
        return self.next.get("answer")

    def leans_more(self, vec):
        return self.next.get("leans_more", False)


class Basin:
    def __init__(self):
        self.impulses = []

    def inject_impulse(self, impulse, weight=1.0):
        self.impulses.append(impulse)


def make(tmp_path=None):
    clock, basin, notes, reader = Clock(), Basin(), [], FakeReader()
    s = SocialMind(path=(tmp_path / "social.json") if tmp_path else None, clock=clock,
                   basin=lambda: basin, note=lambda kind, text: notes.append((kind, text)))
    s._reader = reader
    return s, clock, basin, notes, reader


def test_a_request_to_hold_back_raises_restraint_hurts_a_little_and_fades_on_its_own():
    s, clock, basin, notes, reader = make()
    reader.next = {"directive": "less", "duration": "today"}
    heard = s.hear("don't pester me today", VEC, is_owner=True)
    assert heard.reaction == "hurt" and basin.impulses[-1] == {"sadness": 0.15}
    assert notes[-1][0] == "feeling" and "don't pester me today" in notes[-1][1]
    high = s.restraint()
    assert high == pytest.approx(0.75)
    assert s.speak_threshold(SPEAK_THRESHOLD) > 0.85
    clock.t += 6 * 3600                       # one time constant of "today"
    assert s.restraint() == pytest.approx(high / np.e, rel=1e-3)
    clock.t += 30 * 3600
    assert s.restraint() < 0.01 and s.speak_threshold(SPEAK_THRESHOLD) < SPEAK_THRESHOLD + 0.01


def test_a_moment_passes_much_faster_than_until_told():
    s, clock, _, _, reader = make()
    reader.next = {"directive": "less", "duration": "moment"}
    s.hear("quiet a sec", VEC, True)
    clock.t += 3600
    moment = s.restraint()
    s.reset()
    reader.next = {"directive": "less", "duration": "until_told"}
    s.hear("never interrupt me", VEC, True)
    clock.t += 3600
    assert moment < 0.02 < 0.7 < s.restraint()


def test_blamed_for_silence_it_was_asked_for_aether_is_irritated_and_can_quote_the_request():
    s, clock, basin, notes, reader = make()
    reader.next = {"directive": "less", "duration": "today"}
    s.hear("don't pester me today", VEC, True)
    clock.t += 2 * 3600
    reader.next = {"directive": "more"}
    heard = s.hear("why didn't you tell me the build broke?", VEC, True)
    assert heard.reaction == "irritated"
    assert basin.impulses[-1]["friction"] > 0
    assert "don't pester me today" in notes[-1][1]          # the forebrain can justify itself from the stream
    assert s.restraint() < 0.15                               # the complaint eases restraint
    assert s.directive_quote is None


def test_blamed_with_no_request_behind_the_silence_aether_is_contrite():
    s, _, basin, notes, reader = make()
    reader.next = {"directive": "more"}
    assert s.hear("you should have warned me", VEC, True).reaction == "contrite"
    assert basin.impulses[-1] == {"contrition": 0.20}


def test_while_holding_back_a_doubtful_complaint_is_put_to_the_llm():
    s, clock, basin, notes, reader = make()
    prompts = []
    s.llm = lambda p: prompts.append(p) or '{"complaint": true}'
    reader.next = {"directive": "less", "duration": "today"}
    s.hear("don't pester me today", VEC, True)
    reader.next = {"leans_more": True}
    heard = s.hear("you saw the deploy was broken and you just kept quiet?", VEC, True)
    assert heard.directive == "more" and heard.reaction == "irritated"
    assert "don't pester me today" in prompts[0] and "kept quiet" in prompts[0]


def test_the_llm_is_not_asked_when_aether_is_not_holding_back_or_the_line_does_not_lean():
    s, _, _, _, reader = make()
    s.llm = lambda p: pytest.fail("the llm should not be asked")
    reader.next = {"leans_more": True}
    assert s.hear("you saw it and kept quiet", VEC, True).directive is None
    reader.next = {"directive": "less"}
    s.hear("not now", VEC, True)
    reader.next = {}
    assert s.hear("tell your brother to come down", VEC, True).directive is None


def test_a_failing_or_unsure_llm_leaves_the_line_unread():
    s, _, _, _, reader = make()
    reader.next = {"directive": "less"}
    s.hear("not now", VEC, True)
    reader.next = {"leans_more": True}
    for reply in ('{"complaint": false}', "no idea", RuntimeError("down")):
        s.llm = (lambda r: (lambda p: (_ for _ in ()).throw(r)) if isinstance(r, Exception) else (lambda p: r))(reply)
        assert s.hear("he kept quiet the whole meeting", VEC, True).directive is None
    assert s.restraint() > 0.5


def test_only_the_owner_changes_restraint():
    s, _, _, _, reader = make()
    reader.next = {"directive": "less"}
    s.hear("stop talking", VEC, is_owner=False)
    assert s.restraint() == 0.0


def test_restraint_survives_a_restart(tmp_path):
    s, clock, _, _, reader = make(tmp_path)
    reader.next = {"directive": "less", "duration": "today"}
    s.hear("leave me alone today", VEC, True)
    again = SocialMind(path=tmp_path / "social.json", clock=clock)
    assert again.restraint() == pytest.approx(s.restraint())
    assert again.directive_quote == "leave me alone today"


def test_asking_needs_low_restraint_and_stays_within_the_hourly_budget():
    s, clock, _, _, reader = make()
    for _ in range(SocialConfig().ask_per_hour):
        assert s.may_ask()
        s.ask("Are you talking about the deploy?", [], [])
    assert not s.may_ask()
    clock.t += 3601
    assert s.may_ask()
    reader.next = {"directive": "less"}
    s.hear("not now", VEC, True)
    assert not s.may_ask()


def test_a_doubt_stays_open_only_briefly():
    s, clock, _, _, _ = make()
    s.hold_doubt("the deploy looks odd")
    clock.t += 5
    assert s.take_doubt().text == "the deploy looks odd"
    assert s.take_doubt() is None
    s.hold_doubt("again")
    clock.t += SocialConfig().wait_window_s + 1
    assert s.take_doubt() is None


def test_an_answer_settles_the_decisions_behind_the_question():
    s, clock, _, notes, reader = make()
    s.ask("Are you talking about the deploy?", [11], ["hmm the deploy", "it failed again"])
    s.logged("ask", 12)
    assert [k for k, _ in notes] == ["heard", "heard", "speech"]
    reader.next = {"answer": "yes"}
    heard = s.hear("yes", VEC, True)
    assert heard.answer == "yes" and heard.settles == [11, 12]
    assert s.hear("yes", VEC, True).answer is None          # the question is closed once answered


def test_a_late_answer_is_not_taken_as_one():
    s, clock, _, _, reader = make()
    s.ask("Are you talking about the deploy?", [1], [])
    clock.t += SocialConfig().answer_window_s + 1
    reader.next = {"answer": "yes"}
    assert s.hear("yes", VEC, True).answer is None


# ---- with the real embedder -------------------------------------------------------------

@pytest.fixture(scope="module")
def gate():
    g = get_gate()
    assert g.trained, "run scripts/train_addressing_gate.py"
    return g


@pytest.fixture(autouse=True)
def english(monkeypatch, tmp_path):
    monkeypatch.setattr(language_mode, "_PATH", tmp_path / "m.json")
    monkeypatch.setattr(language_mode, "_mode", "english")


@pytest.fixture
def fresh(gate):
    old = gate._social
    clock, basin, notes = Clock(), Basin(), []
    gate.social = SocialMind(gate.embedder, path=None, clock=clock, basin=lambda: basin,
                             note=lambda kind, text: notes.append((kind, text)))
    yield gate, clock, basin, notes
    gate.social = old
    gate.memory_hint = None


def test_reader_on_held_out_sentences(gate):
    r = SocialReader(gate.embedder)
    emb = lambda t: gate.embedder.embed([t])[0]
    right = sum(r.directive(emb(t)) == want for t, want in DIRECTIVES)
    false_alarms = sum(r.directive(emb(t)) is not None for t, want in DIRECTIVES if want is None)
    assert right >= 15 and false_alarms == 0          # a false "less" would silence Aether for hours
    assert sum(r.duration(emb(t)) == want for t, want in DURATIONS) >= 5
    assert sum(r.answer(emb(t)) == want for t, want in ANSWERS) >= 7
    # The reader alone misses complaints that name what was missed; the LLM check covers them while holding back.
    assert sum(r.directive(emb(t)) == want for t, want in COMPLAINTS) >= 11


def test_pester_then_blame_through_the_gate(fresh):
    gate, clock, basin, notes = fresh
    d = gate.decide("Aether, please don't pester me today")
    assert d.action == "observe" and d.source == "directive:less" and d.social["reaction"] == "hurt"
    assert d.social["restraint"] > 0.5
    clock.t += 3 * 3600
    d = gate.decide("why didn't you say anything about the failed build?")
    assert d.action == "speak" and d.source == "directive:more" and d.social["reaction"] == "irritated"
    assert "pester" in notes[-1][1]


def test_unsure_waits_then_asks_about_the_closest_memory(fresh, monkeypatch):
    gate, clock, basin, notes = fresh
    monkeypatch.setattr(gate, "classify", lambda *a, **k: {"speak": 0.45, "observe": 0.5, "note": 0.05})
    gate.memory_hint = lambda vec: (0.8, "the deploy that failed this morning")
    d = gate.decide("hmm that deploy again")
    assert d.action == "wait"
    gate.social.logged("wait", 7)
    clock.t += 4
    d = gate.decide("it keeps failing at the same step")
    assert d.action == "ask" and "the deploy that failed this morning" in d.question
    gate.social.logged("ask", 8)
    clock.t += 3
    d = gate.decide("yes exactly")
    assert d.action == "speak" and d.source == "answer:yes" and d.settles == {7: "speak", 8: "speak"}


def test_unsure_without_a_related_memory_only_listens(fresh, monkeypatch):
    gate, clock, _, _ = fresh
    monkeypatch.setattr(gate, "classify", lambda *a, **k: {"speak": 0.45, "observe": 0.5, "note": 0.05})
    gate.memory_hint = lambda vec: (0.2, "something unrelated")
    assert gate.decide("hmm interesting").action == "wait"
    clock.t += 4
    assert gate.decide("very interesting").action == "observe"


def test_restraint_turns_a_borderline_request_into_silence(fresh, monkeypatch):
    gate, _, _, _ = fresh
    monkeypatch.setattr(gate, "classify", lambda *a, **k: {"speak": 0.75, "observe": 0.2, "note": 0.05})
    assert gate.decide("check the logs").action == "speak"
    gate.decide("please leave me alone for the rest of the day")
    assert gate.decide("check the logs").action != "speak"
    assert gate.decide("Aether, check the logs").action == "speak"     # being named still wins
