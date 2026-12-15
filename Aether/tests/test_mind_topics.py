"""The thread of today's conversation: topics, their one-line summaries, held memories and topic-sized episodes."""
import json
import sys
import time
from pathlib import Path

import pytest

AETHER_DIR = Path(__file__).resolve().parent.parent
if str(AETHER_DIR) not in sys.path:
    sys.path.insert(0, str(AETHER_DIR))

from mind.events import EventType, Origin
from mind.topics import TopicLog, TopicTracker

DAY = 86400.0


class Scripted:
    def __init__(self, *answers):
        self.answers, self.prompts = list(answers), []

    def __call__(self, prompt):
        self.prompts.append(prompt)
        a = self.answers.pop(0)
        if isinstance(a, Exception):
            raise a
        return a if isinstance(a, str) else json.dumps(a)


def verdict(same, topic, summary, still=()):
    return {"same_topic": same, "topic": topic, "summary": summary, "still_about": list(still)}


def test_topics_open_extend_and_close_into_a_line_per_topic_for_today(tmp_path):
    log = TopicLog(str(tmp_path / "e.db"))
    llm = Scripted(verdict(False, "Hill trip", "Master wants a hill holiday with the hiking group."),
                   verdict(True, "Hill trip", "Planning a hill holiday; the group loved the narrow-gauge train at Hilltown."),
                   verdict(False, "capital of Peru", "Master asked the capital of Peru; it is Lima."))
    tr = TopicTracker(log, llm)
    now = time.time()
    v1 = tr.update("Sam wants a hill trip", "Lovely, Master.", [], 1, 2, now)
    assert not v1.same_topic and v1.closed is None
    v2 = tr.update("What did the group enjoy?", "The narrow-gauge train.", [], 3, 4, now + 60)
    assert v2.same_topic and "narrow-gauge train" in log.current()["summary"] and log.current()["turns"] == 2
    v3 = tr.update("Capital of Peru?", "Lima.", [], 5, 6, now + 120)
    assert not v3.same_topic and v3.closed["label"] == "Hill trip"
    day = log.today(now + 130)
    assert [t["summary"] for t in day] == ["Planning a hill holiday; the group loved the narrow-gauge train at Hilltown.",
                                          "Master asked the capital of Peru; it is Lima."]
    assert day[0]["ended"] is not None and day[1]["ended"] is None and day[1]["first_event_id"] == 5
    assert log.boundaries_after(2) == {5}
    assert 'Current topic: "Hill trip"' in llm.prompts[2] and "Master: Capital of Peru?" in llm.prompts[2]


def test_a_failed_or_garbled_judgement_changes_nothing(tmp_path):
    log = TopicLog(str(tmp_path / "e.db"))
    tr = TopicTracker(log, Scripted(RuntimeError("down"), "not json", verdict(True, "x", "")))
    for _ in range(3):
        assert tr.update("hi", "hello", []) is None
    assert log.today() == []


def test_a_new_day_starts_a_new_thread(tmp_path):
    log = TopicLog(str(tmp_path / "e.db"))
    tr = TopicTracker(log, Scripted(verdict(False, "a", "Talked about a."), verdict(True, "a", "Still a.")))
    yesterday = time.time() - DAY
    tr.update("a", "a", [], 1, 2, yesterday)
    v = tr.update("a again", "a", [], 3, 4)
    assert not v.same_topic and [t["summary"] for t in log.today()] == ["Still a."]


# ---- in the mind ------------------------------------------------------------------------------------------
@pytest.fixture()
def mind(tmp_path):
    from mind.service import MindService
    answers = []

    def llm(prompt):
        if prompt.startswith("You follow a conversation"):
            return json.dumps(answers.pop(0))
        if "Decide which recalled memories" in prompt:
            ids = [line.split("id=")[1].split(":")[0] for line in prompt.splitlines() if line.startswith("- id=")]
            return json.dumps({"keep": ids})
        raise RuntimeError("not scripted")
    s = MindService(str(tmp_path / "t.db"), llm=llm)
    g, _ = s.tree.add_goal("Host the team farewell dinner", charge={"bonding": 0.4}, mass=3.0)
    s.tree.add_action(g, "Moved to Cedar Bistro and asked for the quiet corner table", "SUCCESS",
                      "Everyone talked for an hour about old builds in Riverdale", "Quiet places suit the group")
    s.dinner, s.answers = g, answers
    return s


def turn(s, line, reply, judged):
    s.answers.append(judged)
    out = s.surface(line, source=EventType.USER_SPEECH, origin=Origin.MASTER)
    s.note(EventType.SPEECH, Origin.FOREBRAIN, reply)
    s.after_reply(line, reply)
    return out


def held_ids(out):
    return [m["memory_id"] for m in out["held"]]


def test_the_tracker_decides_what_stays_in_mind(mind, monkeypatch):
    import mind.service as service
    monkeypatch.setattr(service, "HELD_ON_TOPIC_COSINE", 2.0)      # word overlap alone would never keep it
    first = turn(mind, "The farewell dinner is coming up, I want to book that place again", "The quiet table, Master.",
                 verdict(False, "Team farewell dinner", "Planning the team farewell dinner.", [mind.dinner]))
    assert first["memories"]
    for k in range(4):
        out = turn(mind, "And what then?", "Everyone talked about Riverdale.",
                   verdict(True, "Team farewell dinner", "Everyone talked about Riverdale.", [mind.dinner]))
        assert mind.dinner in held_ids(out), f"lost on follow-up {k + 1}"
    out = turn(mind, "Who won the cricket?", "India.", verdict(False, "cricket", "India won the cricket.", []))
    assert mind.dinner in held_ids(out)                  # judged on her last reply, still about the dinner
    out = turn(mind, "By how many runs?", "Six wickets.", verdict(True, "cricket", "India won by six wickets.", []))
    assert mind.dinner not in held_ids(out)              # the tracker said the cricket exchange was not about the dinner
    assert [t["label"] for t in out["today"]] == ["Team farewell dinner", "cricket"]


def test_a_finished_topic_is_consolidated_as_its_own_episode(mind, monkeypatch):
    seen = []
    monkeypatch.setattr(mind.writer, "write",
                        lambda events, charge, hint="": seen.append([e.text for e in events]) or
                        type("R", (), {"status": "written"})())
    turn(mind, "The farewell dinner is coming up, where should we go?", "The quiet corner table.",
         verdict(False, "Team farewell dinner", "Team dinner.", []))
    turn(mind, "And did everyone like the coffee?", "Everyone loved the espresso.",
         verdict(True, "Team farewell dinner", "Team dinner and coffee.", []))
    turn(mind, "Who won the cricket last night?", "India won.", verdict(False, "cricket", "Cricket.", []))
    mind._tracking.join(5)
    assert mind.consolidate_pending() == "written"
    assert seen[0] == ["The farewell dinner is coming up, where should we go?", "The quiet corner table.",
                       "And did everyone like the coffee?", "Everyone loved the espresso."]


def test_the_reply_prompt_shows_today_oldest_first():
    from core.s2_atlas import System2Atlas
    atlas = System2Atlas.__new__(System2Atlas)
    t0 = time.mktime((2026, 10, 30, 9, 40, 0, 0, 0, -1))
    pad = atlas._build_scratchpad(query="q", affect={}, archetype="A", memories=[], tool_data={}, is_owner=True, today=[
        {"started": t0, "ended": t0 + 600, "label": "Hilltown", "summary": "Planning a hill trip; narrow-gauge train."},
        {"started": t0 + 900, "ended": None, "label": "Peru", "summary": "Master asked the capital of Peru: Lima."}])
    assert ('<earlier_today>\n  <topic at="09:40">Planning a hill trip; narrow-gauge train.</topic>\n'
            '  <topic at="09:55" now="true">Master asked the capital of Peru: Lima.</topic>\n</earlier_today>') in pad


def test_the_morning_is_remembered_by_name_once_the_day_gets_long():
    from core.s2_atlas import TODAY_IN_FULL, System2Atlas
    atlas = System2Atlas.__new__(System2Atlas)
    t0 = time.mktime((2026, 10, 30, 9, 0, 0, 0, 0, -1))
    day = [{"started": t0 + 60 * k, "ended": t0 + 60 * k + 30, "label": f"topic {k}", "summary": f"Long summary of topic {k}."}
           for k in range(TODAY_IN_FULL + 4)]
    pad = atlas._build_scratchpad(query="q", affect={}, archetype="A", memories=[], tool_data={}, is_owner=True, today=day)
    assert '<topic at="09:00">topic 0</topic>' in pad and "Long summary of topic 0." not in pad
    assert f"Long summary of topic {TODAY_IN_FULL + 3}." in pad and pad.count("<topic ") == TODAY_IN_FULL + 4
