"""The tool Instinct picks at /api/aether/reflex is the one the turn runs: picked once, kept on the server."""
from core import s2_atlas


class CountingInstinct:
    def __init__(self):
        self.picks = 0

    def pick(self, transcript, history=None):
        self.picks += 1
        return {"tool": "news_briefing", "query": transcript, "confidence": 0.7, "ms": 200.0}


def atlas():
    a = object.__new__(s2_atlas.System2Atlas)
    a.instinct, a._early_pick = CountingInstinct(), None
    return a


def test_the_turn_takes_the_early_pick_once_and_only_for_the_same_line():
    a = atlas()
    pick = a.early_pick("any news about free models")
    assert a._take_early_pick("something else") is None          # a different line picks again
    a.early_pick("any news about free models")
    assert a._take_early_pick("any news about free models") == pick
    assert a._take_early_pick("any news about free models") is None   # used once
    assert a.instinct.picks == 2


def test_a_stale_early_pick_is_not_used(monkeypatch):
    a = atlas()
    a.early_pick("any news")
    t = s2_atlas.time.time() + s2_atlas.EARLY_PICK_TTL_S + 1
    monkeypatch.setattr(s2_atlas.time, "time", lambda: t)
    assert a._take_early_pick("any news") is None


def test_personal_talk_picks_no_tool_early():
    a = atlas()
    assert a.early_pick("how are you feeling today") == {} and a.instinct.picks == 0
    assert a._take_early_pick("how are you feeling today") is None
