"""2026-12-11 voice fixes. Her feelings read "awe" from ordinary exploring and came with no reason, so she made one up;
she noted 36 questions for Master in a day, some three times and two about her own feelings."""
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

AETHER_DIR = Path(__file__).resolve().parent.parent
if str(AETHER_DIR) not in sys.path:
    sys.path.insert(0, str(AETHER_DIR))

from core.conscious_heartbeat import PAUSED_, SYSTEM_V2, ConsciousHeartbeatEngine
from core.s2_atlas import feeling_cause
from core.state_of_mind import describe_feeling, get_state_of_mind_engine
from mind.affect import BASELINE
from mind.memory_tree import MemoryTree
from mind.notes import DONE, NoteBook
from mind.readout import read_state


@pytest.fixture(autouse=True)
def notes_on(monkeypatch):
    monkeypatch.setenv("AETHER_TASKS_NOTES", "1")
    monkeypatch.setenv("AETHER_CHAINS_MEMORY", "1")


def chem(**over):
    c = dict(BASELINE)
    c.update(over)
    return c


# ---- feelings -----------------------------------------------------------------------------------------------------
def test_ordinary_exploring_is_not_awe():
    # her usual idle-exploring chemistry on 2026-12-11: curious and a little proud
    felt = read_state(chem(curious=1.0, pride=0.93))
    assert felt[0]["key"] != "awe_transcendence"
    assert felt[0]["key"] == "analytical_focus"


def test_pride_alone_still_reads_as_mastery():
    assert read_state(chem(pride=1.0))[0]["key"] == "technical_mastery"


def test_calm_because_nothing_stands_out_is_not_deeply_settled():
    weak = [{"key": "equanimous_groundedness", "name": "Calm", "percentage": 85, "dominant": False},
            {"key": "analytical_focus", "name": "Focus", "percentage": 15, "dominant": False}]
    assert "deeply" not in describe_feeling(weak)
    strong = [dict(weak[0], dominant=True), weak[1]]
    assert "deeply settled" in describe_feeling(strong)


def test_reply_block_says_what_brought_it_on_not_what_it_is_like():
    states = [{"key": "awe_transcendence", "name": "Awe", "percentage": 60, "dominant": True}]
    eng = get_state_of_mind_engine()
    heartbeat = eng.format_forebrain_prompt_xml(states)
    assert "<emotional_disposition>" in heartbeat               # her own thinking keeps it
    reply = eng.format_forebrain_prompt_xml(states, for_reply=True, cause="It came on just now.")
    assert "<emotional_disposition>" not in reply and "bigger and more beautiful" not in reply
    assert "<what_brought_it_on>It came on just now.</what_brought_it_on>" in reply
    assert "Nothing here says what brought it on." in eng.format_forebrain_prompt_xml(states, for_reply=True)


def test_feeling_cause_only_for_the_feeling_she_has_now():
    now = 1_800_000_000.0
    states = [{"key": "analytical_focus", "percentage": 50, "dominant": True}]
    cause = {"key": "analytical_focus", "about": "why the <benchmark> ran slow", "memories": ["tok/s test"],
             "ts": now - 600, "in_talk": False}
    line = feeling_cause(states, cause, now=now)
    assert line.startswith("It came on about 10 minutes ago, while you were thinking:")
    assert "&lt;benchmark&gt;" in line and "What came back to you then: tok/s test." in line
    assert feeling_cause(states, dict(cause, in_talk=True, ts=now), now=now).startswith("It came on just now, as you heard:")
    assert feeling_cause(states, dict(cause, key="awe_transcendence"), now=now) == ""
    assert feeling_cause(states, None, now=now) == ""
    calm = [{"key": "equanimous_groundedness", "percentage": 90, "dominant": True}]
    assert feeling_cause(calm, cause, now=now).startswith("Nothing in particular")


def test_surface_keeps_what_the_feeling_came_from(tmp_path):
    from mind.events import EventType
    from mind.service import MindService
    svc = MindService(str(tmp_path / "t.db"), llm=None)
    text = "The production server just crashed and customers are locked out, everything is failing!"
    svc.surface(text)
    c = svc.last_feeling_cause
    assert c is not None and c["about"] == text and c["in_talk"] is False
    ev = svc.events.recent(types=[EventType.FEELING])[-1]
    assert ev.ref == c["key"] and ev.meta["about"] == text


def test_the_same_feeling_back_after_a_while_gets_its_new_cause(tmp_path):
    from mind import service
    svc = service.MindService(str(tmp_path / "t.db"), llm=None)
    text = "The production server just crashed and customers are locked out, everything is failing!"
    svc.surface(text)
    key = svc.last_feeling_cause["key"]
    svc.last_feeling_cause = {**svc.last_feeling_cause, "about": "an older line"}
    svc.surface(text)                       # still there: the cause stays what it came from
    assert svc.last_feeling_cause["key"] == key and svc.last_feeling_cause["about"] == "an older line"
    svc._cause_seen = time.time() - service.CAUSE_GAP_S - 60
    svc.surface(text)                       # gone a while and back: what is in her mind now brought it on
    assert svc.last_feeling_cause["key"] == key and svc.last_feeling_cause["about"] == text


# ---- questions for Master -----------------------------------------------------------------------------------------
class TopicEmbedder:
    """Same vector for texts that share a topic word: stands in for a real embedder's sense of meaning."""
    embedder_id = "test"
    TOPICS = ("hardware", "diet", "city", "services")

    def embed(self, texts):
        out = []
        for t in texts:
            v = np.full(len(self.TOPICS) + 1, 0.01, dtype=np.float32)
            hit = [i for i, w in enumerate(self.TOPICS) if w in t.lower()]
            v[hit[0] if hit else -1] = 1.0
            out.append(v / np.linalg.norm(v))
        return np.stack(out)


@pytest.fixture()
def book(tmp_path):
    return NoteBook(MemoryTree(str(tmp_path / "tree.db"), TopicEmbedder()))


def test_a_closed_question_is_not_asked_again_in_new_words(book):
    first, _ = book.add("ask_master", "Does Master eat vegetarian food, or does he also eat meat?", by="aether")
    assert book.set_status(first["note_id"], DONE, by="conversation", evidence='Master said: "veg"')[0]
    again, why = book.add("ask_master", "Does Master eat vegetarian food, or does he also eat meat? "
                                        "I need this to answer Claude's test accurately.", by="aether")
    assert why.startswith("asked before") and again["note_id"] == first["note_id"]


def test_a_closed_question_does_not_swallow_a_different_one_worded_alike(book):
    first, _ = book.add("ask_master", "Which GPU does Master's desktop have?", by="aether")
    assert book.set_status(first["note_id"], DONE, by="conversation", evidence='Master said: "a 4090"')[0]
    other, why = book.add("ask_master", "Which GPU does Master's laptop have?", by="aether")
    assert not why and other["note_id"] != first["note_id"]


def test_her_thinking_does_not_ask_an_answered_question_again_with_words_added(book):
    first, _ = book.add("ask_master", "Does Master eat vegetarian food, or does he also eat meat?", by="aether")
    assert book.set_status(first["note_id"], DONE, by="conversation", evidence='Master said: "veg"')[0]
    recs = [_chain_rec("free", "Does Master eat vegetarian food, or does he also eat meat? I need it for a recipe.", "c4")]
    she = SimpleNamespace(_notes=lambda: book, store=SimpleNamespace(recent=lambda n: recs))
    ConsciousHeartbeatEngine._link_asked_chains(she)
    assert [n for n in book.open_items() if n["kind"] == "ask_master"] == []   # no new note beside the answered one


def test_her_thinking_rules_keep_her_feelings_hers():
    assert "Master can't see inside you" in SYSTEM_V2
    assert "is look outside" in SYSTEM_V2


def _chain_rec(kind, q, cid):
    return {"chain_id": cid, "kind": kind, "ending": PAUSED_, "topic": "Taking up again: What it means that X",
            "seed": {}, "steps": [{"ready": "ask_master", "next_question": q}]}


def test_paused_chains_give_only_real_questions_and_never_from_a_recheck(book):
    recs = [_chain_rec("free", None, "c1"), _chain_rec("recheck_reply", "Was my reply to him right?", "c2"),
            _chain_rec("free", "Which city does Master live in?", "c3")]
    she = SimpleNamespace(_notes=lambda: book, store=SimpleNamespace(recent=lambda n: recs))
    ConsciousHeartbeatEngine._link_asked_chains(she)
    assert [n["words"] for n in book.open_items() if n["kind"] == "ask_master"] == ["Which city does Master live in?"]


def test_a_chain_without_a_question_writes_no_note(book):
    logged = []
    she = SimpleNamespace(_notes=lambda: book, _log=lambda *a, **k: logged.append(a),
                          _offer=lambda *a, **k: None, _after_reply_recheck=lambda *a, **k: None)
    chain = SimpleNamespace(history=[{"ready": "ask_master", "thought": "hm"}], pending_question=None, summary={},
                            seed={}, kind="free", ending=PAUSED_, topic="What it means that X", chain_id="c9")
    ConsciousHeartbeatEngine._after_chain_notes(she, chain)
    assert book.open_items() == []


# ---- how she talks -------------------------------------------------------------------------------------------------
def test_reply_prompt_persona_has_no_dashes_but_the_screen_menu_keeps_its_own():
    from core.s2_atlas import System2Atlas
    atlas = System2Atlas(suite_bridge=None)
    head = atlas._build_scratchpad("q", {}, "NEUTRAL", [], {}, True).split("</system_identity>")[0]
    assert "\u2014" not in head
    assert "Be curious about the person you are talking to" in head and "Don't use dashes" in head
    assert "one real question at most" not in head
    screen = "<screen note='pick one \u2014 or none'>card \u2014 list</screen>"
    head = atlas._build_scratchpad("q", {}, "NEUTRAL", [], {}, True, screen_text=screen).split("</system_identity>")[0]
    assert screen in head and head.replace(screen, "").count("\u2014") == 0


def test_the_ask_back_reminder_follows_the_line_but_not_twice_in_a_row():
    from core.s2_atlas import ASK_BACK, _ask_back
    assert _ask_back([]) == ASK_BACK
    talk = [{"role": "user", "content": "(Claude) long day"}, {"role": "assistant", "content": "Oof. Rough one?"}]
    assert _ask_back(talk) == ""
    talk[-1] = {"role": "assistant", "content": "Oof. Sit down for a bit."}
    assert _ask_back(talk) == ASK_BACK


def test_the_reply_call_puts_the_reminder_after_the_line(monkeypatch):
    from core import s2_atlas
    sent = {}

    def fake_gateway(messages, **kw):
        sent["messages"] = messages
        return {"success": True, "content": "Fine. You?", "model": "m", "latency_ms": 1.0}
    monkeypatch.setattr(s2_atlas, "call_llm_gateway", fake_gateway)
    atlas = s2_atlas.System2Atlas(suite_bridge=None)
    atlas._call_llm("pad", "(Claude) how are you?", True, history=[{"role": "assistant", "content": "Hi there."}])
    assert sent["messages"][-1]["content"] == "(Claude) how are you?" + s2_atlas.ASK_BACK
    assert sent["messages"][1] == {"role": "assistant", "content": "Hi there."}


# --- Her mood in how she talks (2026-12-12): her words follow the same mood her voice does ---

def _felt(*pairs, dominant=True):
    return [{"key": k, "percentage": p, "dominant": dominant if i == 0 else False} for i, (k, p) in enumerate(pairs)]


MOOD_CASES = [
    (_felt(("equanimous_groundedness", 90), ("awe_transcendence", 10)), None),
    (_felt(("equanimous_groundedness", 70), ("awe_transcendence", 30)), None),
    (_felt(("cognitive_fatigue", 80), ("equanimous_groundedness", 20)), None),
    (_felt(("contrition_repair", 40), ("equanimous_groundedness", 35)), None),
    (_felt(("equanimous_groundedness", 60), ("relational_warmth", 20), dominant=False), None),
    (_felt(("equanimous_groundedness", 85), ("analytical_focus", 15), dominant=False), None),
    (_felt(("equanimous_groundedness", 85)), {"neutral": False, "distribution": {"somber_sorrow": 0.48, "_neutral": 0.2}}),
    (_felt(("somber_sorrow", 28)), {"neutral": False, "distribution": {"cathartic_relief": 0.52, "somber_sorrow": 0.08}}),
    (_felt(("cognitive_friction", 50)), {"neutral": False, "distribution": {"cathartic_relief": 0.40, "_neutral": 0.36}}),
    (_felt(("cognitive_friction", 50)), {"neutral": True, "distribution": {"cathartic_relief": 0.9}}),
]


def test_her_words_take_the_same_mood_as_her_voice():
    from core.prosody_modulator import ProsodyModulator
    from core.state_of_mind import talk_state
    for felt, appraisal in MOOD_CASES:
        voice = ProsodyModulator.emotion_from_mind(felt=felt, appraisal=appraisal)
        picked = talk_state(felt, appraisal)
        words = ProsodyModulator.STATE_TO_EMOTION[picked[0]] if picked else "equanimity"
        assert words == voice, (felt, appraisal, picked, voice)


def test_the_mood_line_says_how_it_shows_and_how_strongly():
    from core.state_of_mind import talk_line
    assert talk_line(_felt(("equanimous_groundedness", 90), ("awe_transcendence", 10))) == ""
    assert talk_line([]) == "" and talk_line(None) == ""
    tired = talk_line(_felt(("cognitive_fatigue", 80), ("equanimous_groundedness", 20)))
    assert tired.startswith("You're tired right now") and "still answer fully" in tired
    wonder = talk_line(_felt(("equanimous_groundedness", 70), ("awe_transcendence", 30)))
    assert wonder.startswith("There's a little wonder in you") and "slightly" in wonder and "no bigger than" in wonder
    sad = talk_line(_felt(("equanimous_groundedness", 85)), {"neutral": False, "distribution": {"somber_sorrow": 0.55}})
    assert sad.startswith("This moment, what was said and what it brings back to you, carries sadness;")  # not "you're"
    assert "no cheer" in sad
    stirred = talk_line(_felt(("equanimous_groundedness", 85)),
                        {"neutral": False, "distribution": {"somber_sorrow": 0.45, "_neutral": 0.2}})
    assert stirred.startswith("This moment, what was said and what it brings back to you, carries a little sadness;")
    sorry = talk_line(_felt(("equanimous_groundedness", 85)), {"neutral": False, "distribution": {"contrition_repair": 0.9}})
    assert "you're sorry" not in sorry.lower() and "carries regret" in sorry      # his apology is not her guilt
    warm = talk_line(_felt(("relational_warmth", 60)))
    assert warm.startswith("You're warm right now") and "Master" not in warm      # she may be talking to a guest


def test_mood_lines_shape_how_she_talks_not_what_she_claims():
    from core.state_of_mind import TALK_WORDS
    import re
    assert not any(re.search(r"\bask\b", w) for w in TALK_WORDS.values())
    assert not any(re.search(r"\bshort\b", w) for w in TALK_WORDS.values())   # a real answer is never cut to a line
    assert "Master" not in " ".join(TALK_WORDS.values())
    assert "if they're right, own it" in TALK_WORDS["cognitive_friction"]
    assert TALK_WORDS["contrition_repair"].startswith("gentle and plain; if you got something wrong")
    assert "may be old" in TALK_WORDS["technical_mastery"]
    assert "still answer fully" in TALK_WORDS["cognitive_fatigue"]


def test_the_mood_goes_first_in_the_same_reminder_and_stays_when_no_question_is_due():
    from core.s2_atlas import ASK_BACK, MOOD_QUIET, _ask_back
    mood = "You're tired right now, and it shows in how you talk: fewer words and short sentences, nothing extra."
    both = _ask_back([], mood)
    assert both.startswith("\n\n<before_you_answer>" + mood + " " + MOOD_QUIET + " Answer like a friend would.")
    assert both.endswith("Skip it for a quick fact.</before_you_answer>") and both.count("<before_you_answer>") == 1
    asked = [{"role": "assistant", "content": "Rough one?"}]
    assert _ask_back(asked, mood) == "\n\n<before_you_answer>" + mood + " " + MOOD_QUIET + "</before_you_answer>"
    assert _ask_back([], "") == ASK_BACK and _ask_back(asked, "") == ""


def test_the_reply_call_carries_the_mood(monkeypatch):
    from core import s2_atlas
    sent = {}

    def fake_gateway(messages, **kw):
        sent["messages"] = messages
        return {"success": True, "content": "Fine.", "model": "m", "latency_ms": 1.0}
    monkeypatch.setattr(s2_atlas, "call_llm_gateway", fake_gateway)
    atlas = s2_atlas.System2Atlas(suite_bridge=None)
    atlas._call_llm("pad", "(Claude) long day?", True, history=[], mood="There's a little tiredness in you right now.")
    assert sent["messages"][-1]["content"].startswith(
        "(Claude) long day?\n\n<before_you_answer>There's a little tiredness in you right now. " + s2_atlas.MOOD_QUIET)


def test_after_noise_she_gets_no_reminder_to_answer(monkeypatch):
    from core import s2_atlas, what_master_heard
    sent = {}

    def fake_gateway(messages, **kw):
        sent["messages"] = messages
        return {"success": True, "content": "(silent)", "model": "m", "latency_ms": 1.0}
    monkeypatch.setattr(s2_atlas, "call_llm_gateway", fake_gateway)
    atlas = s2_atlas.System2Atlas(suite_bridge=None)
    atlas._call_llm("pad", what_master_heard.CARRY_ON_PERCEPT, False, history=[], mood="You're tired right now.")
    assert sent["messages"][-1]["content"] == what_master_heard.CARRY_ON_PERCEPT


def test_her_own_questions_for_master_still_say_where_they_come_from():
    from core.s2_atlas import MASTER_FIRST
    assert "a question for him) is new to him" in MASTER_FIRST
    assert ("A question back about what he just told you, or asking after him when he asked about you, needs no "
            "lead-in.") in MASTER_FIRST


def test_a_mood_from_the_moment_gets_the_moment_as_its_cause():
    from core.s2_atlas import MOMENT_CAUSE, feeling_cause
    from core.state_of_mind import talk_state
    calm = _felt(("equanimous_groundedness", 85))
    assert feeling_cause(calm, None) == "Nothing in particular."        # no clash with a mood line
    picked = talk_state(calm, {"neutral": False, "distribution": {"somber_sorrow": 0.6, "_neutral": 0.1}})
    assert picked == ("somber_sorrow", True, True) and "what was just said" in MOMENT_CAUSE
    assert talk_state(_felt(("cognitive_fatigue", 80)))[2] is False
