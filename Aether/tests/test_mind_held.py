"""What she just recalled stays in mind for a few turns of conversation, with its whole story, so follow-ups go deeper."""
import sys
from pathlib import Path

import pytest

AETHER_DIR = Path(__file__).resolve().parent.parent
if str(AETHER_DIR) not in sys.path:
    sys.path.insert(0, str(AETHER_DIR))

from mind.events import EventType, Origin
from mind.service import HELD_MAX_MEMORIES, HELD_MAX_TURNS, MindService


@pytest.fixture(scope="module")
def svc(tmp_path_factory):
    s = MindService(str(tmp_path_factory.mktemp("held") / "t.db"), llm=None)
    g, _ = s.tree.add_goal("Host the team farewell dinner", charge={"bonding": 0.4}, mass=3.0,
                           quotes=["the espresso tasted like fresh roast"])
    s.tree.add_action(g, "Tried a new rooftop place first", "FAILURE",
                      "The music was too loud and nobody could hear each other", "The team prefers quiet places")
    s.tree.add_action(g, "Moved to Cedar Bistro and asked for the quiet corner table", "SUCCESS",
                      "Everyone loved the espresso and talked for an hour about old builds in Riverdale",
                      "Quiet table, good espresso and time to talk matter more than a fancy place")
    s.tree.resolve_goal(g, "Quiet table, good espresso and time to talk matter more than a fancy place")
    s.dinner = g
    return s


def say(svc, text, reply=None):
    out = svc.surface(text, source=EventType.USER_SPEECH, origin=Origin.MASTER)
    if reply:
        svc.note(EventType.SPEECH, Origin.FOREBRAIN, reply)       # her reply is part of what keeps a topic alive
    return out


def ids(memories):
    return [m["memory_id"] for m in memories]


DINNER_REPLY = "Everyone loved the quiet corner table at Cedar Bistro and the espresso, Master."
FOLLOW_UP = "What did everyone talk about that evening?"
CRICKET = ("Who won the cricket match last night?", "India won the cricket match by six wickets in Sydney.")


def in_mind(out):
    return ids(out["memories"]) + ids(out["held"])


def recall_dinner(svc):
    first = say(svc, "The team farewell dinner is coming up, I want to host the team farewell dinner again", DINNER_REPLY)
    roots = {svc.tree.path_to_root(m)[0]["node_id"] for m in ids(first["memories"])}
    assert svc.dinner in roots and first["held"] == []         # just recalled: in memories, not held


def test_a_memory_stays_in_mind_for_as_long_as_the_talk_is_on_it(svc):
    recall_dinner(svc)
    for k in range(5):                                          # longer than any fixed few turns
        out = say(svc, FOLLOW_UP, DINNER_REPLY)
        assert svc.dinner in [svc.tree.path_to_root(m)[0]["node_id"] for m in in_mind(out)], f"lost on follow-up {k + 1}"
    held = [m for m in out["held"] if m["memory_id"] == svc.dinner]
    assert not held or (held[0]["still_in_mind"] is True and held[0]["on_topic"] >= 0.72)


def test_it_fades_after_two_turns_off_topic(svc):
    recall_dinner(svc)
    first_off = say(svc, *CRICKET)                             # her last reply was still about the dinner
    assert svc.dinner in ids(first_off["held"])
    say(svc, *CRICKET)
    assert svc.dinner not in ids(say(svc, *CRICKET)["held"])


def test_it_lasts_at_most_a_few_turns_past_its_last_recall_and_only_a_few_at_once(svc, monkeypatch):
    import mind.service as service
    monkeypatch.setattr(service, "HELD_ON_TOPIC_COSINE", -1.0)  # everything counts as on topic
    recall_dinner(svc)
    for _ in range(HELD_MAX_TURNS):
        assert svc.dinner in ids(say(svc, CRICKET[0], CRICKET[1])["held"])
    assert svc.dinner not in ids(say(svc, CRICKET[0], CRICKET[1])["held"])
    assert len(svc._held) <= HELD_MAX_MEMORIES


def test_a_held_memory_comes_back_whole(svc):
    say(svc, "The team farewell dinner is coming up, I want to host the team farewell dinner again")
    story = say(svc, "What did everyone talk about that evening?")
    m = (story["held"] or story["memories"])[0]
    s = m["story"]
    assert s.startswith("Host the team farewell dinner. How it went: ")
    assert "talked for an hour about old builds in Riverdale" in s and "too loud" in s
    assert 'Words from then: "the espresso tasted like fresh roast"' in s and "What you took from it: Quiet table" in s


def test_her_own_thoughts_do_not_count_as_turns_of_conversation(svc):
    say(svc, "The team farewell dinner is coming up, I want to host the team farewell dinner again")
    for _ in range(5):
        svc.surface("I should check the heartbeat logs later")            # a thought: no source
    assert ids(say(svc, "Anyway, what were we saying?")["held"]) == [svc.dinner]


def test_the_reply_prompt_marks_what_is_still_in_mind_and_tells_the_story():
    from core.s2_atlas import System2Atlas
    atlas = System2Atlas.__new__(System2Atlas)
    pad = atlas._build_scratchpad(query="q", affect={}, archetype="A", tool_data={}, is_owner=True, memories=[
        {"memory_id": "g1", "title": "Host farewell dinner", "affective_mass": 3.0, "when": "about 7 months ago, around March",
         "story": "Host farewell dinner | what happened: Moved to Cedar Bistro (they talked about Riverdale)",
         "still_in_mind": True}])
    assert ('<memory when="about 7 months ago, around March" still_in_mind="true">Still on your mind, from about 7 '
            'months ago, around March: Host farewell dinner | what happened: '
            'Moved to Cedar Bistro (they talked about Riverdale)</memory>') in pad
    assert "a follow-up question usually means that one" in pad
