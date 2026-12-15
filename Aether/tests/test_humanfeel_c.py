"""Her turn on 2026-12-10: Needle may pick "just talk" and runs a lookup only when it is sure, the page waits a moment
before filling, a chuckle is a pause and not "well", and a preference is kept only on the overseer's yes."""
from pathlib import Path

from core import instinct as inst
from core import preferences as P
from core.preferences import PreferenceList
from core.prosody_modulator import ProsodyModulator

AETHER_DIR = Path(__file__).resolve().parent.parent


class FakeNeedle:
    def __init__(self, picks):
        self.picks = picks

    def complete(self, text, max_new_tokens=96):
        return self.picks.get(text, {"function_calls": [], "confidence": 0.9})


class FakeBridge:
    def get_news_briefing(self, max_items=5):
        return {"items": ["a"]}


def call(name, conf):
    return {"function_calls": [{"name": name, "arguments": {}}], "confidence": conf}


def her(picks, tmp_path):
    seen = []

    def factory(schemas):
        seen.extend(schemas)
        return FakeNeedle(picks)
    return inst.Instinct(suite_bridge=FakeBridge(), tools_dir=tmp_path, engine_factory=factory), seen


def test_just_talk_is_offered_to_needle_only_and_runs_nothing(tmp_path):
    i, seen = her({"how has your day been this morning?": call("just_talk", 0.9)}, tmp_path)
    p = i.pick("how has your day been this morning?")
    assert p["tool"] is None and p["considered"] == "just_talk"
    assert seen[0]["name"] == "just_talk" and [s["name"] for s in seen[1:]] == list(i.tools)
    # Never on the reply model's reach menu, and not a tool that can be run.
    assert "just_talk" not in i.menu() and "just_talk" not in i.all_tools()
    assert i.run("just_talk", "")["error"] == "I have no tool called just_talk"


def test_a_local_lookup_runs_only_when_needle_is_sure(tmp_path):
    i, _ = her({"Master has let go of the old questions": call("free_compute", 0.44),
                "what's in the AI news today?": call("news_briefing", 0.58)}, tmp_path)
    assert i.pick("Master has let go of the old questions")["tool"] is None
    assert i.pick("what's in the AI news today?")["tool"] == "news_briefing"


def test_the_page_waits_a_moment_before_the_holding_line():
    client = (AETHER_DIR / "static/js/aether_client.js").read_text(encoding="utf-8")
    assert "const HOLDING_MS = 2500;" in client


def test_a_chuckle_is_a_pause_not_a_well():
    spoken = ProsodyModulator().parse_actor_cues("[chuckle] That one got me.")["spoken_text"]
    assert spoken == "... That one got me." and "well" not in spoken.lower()


def make(tmp_path):
    return PreferenceList(tmp_path / "prefs.json", tmp_path / "log.jsonl")


def test_an_add_without_the_overseers_verdict_keeps_nothing_but_a_drop_stands(tmp_path):
    prefs = make(tmp_path)
    prefs.add("Keep replies short", "lasting", "keep it short")
    unknown = lambda said, kept, marks: {"verdict": "unknown", "reason": "Jev gave no verdict: timeout"}
    reply, done = P.take_marks("The news again, then. [[pref add lasting: Straight to the point]]",
                               "what's in the news?", True, prefs, judge=unknown)
    assert reply == "The news again, then."
    assert done[0]["ok"] is False and done[0]["reason"] == "the overseer gave no verdict, so nothing was kept"
    assert [i["text"] for i in prefs.items()] == ["Keep replies short"]
    assert prefs.log()[0]["op"] == "refused" and prefs.log()[0]["text"] == "Straight to the point"
    _, done = P.take_marks("Sure. [[pref drop 1]]", "talk as much as you like", True, prefs, judge=unknown)
    assert done[0]["ok"] and prefs.items() == []


def test_an_add_the_overseer_judged_for_now_or_lasting_is_kept(tmp_path):
    prefs = make(tmp_path)
    for verdict, text in (("for_now", "No small talk"), ("lasting", "Keep replies short")):
        judge = lambda said, kept, marks, v=verdict: {"verdict": v, "reason": v}
        _, done = P.take_marks(f"Okay. [[pref add today: {text}]]", "q", True, prefs, judge=judge)
        assert done[0]["ok"] and done[0]["text"] == text


def test_how_to_keep_asks_for_his_own_words_and_names_what_is_never_a_preference():
    assert P.HOW_TO_KEEP.startswith("When Master's own words in this turn tell you how he wants you to talk to him")
    assert "A repeated question, impatience or a topic is never a preference. When you are not sure" in P.HOW_TO_KEEP
