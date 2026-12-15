"""User preferences (design doc 08): the short list of how Master likes her to talk, which she keeps herself."""
from core import preferences as P
from core.preferences import PreferenceList


class Clock:
    def __init__(self, t=1_800_000_000.0):
        self.t = t

    def __call__(self):
        return self.t


def make(tmp_path, clock=None):
    return PreferenceList(tmp_path / "prefs.json", tmp_path / "log.jsonl", clock or Clock())


def test_a_mark_keeps_the_preference_with_masters_words_and_leaves_her_reply_clean(tmp_path):
    prefs = make(tmp_path)
    reply, done = P.take_marks("Got it, short from now on. [[pref add lasting: Keep replies short]]",
                               "keep things short, please", True, prefs)
    assert reply == "Got it, short from now on."
    assert done == [{"op": "add", "ok": True, "id": 1, "text": "Keep replies short", "reason": None}]
    item = prefs.items()[0]
    assert item["quote"] == "keep things short, please" and item["duration"] == "lasting" and item["expires_at"] is None
    assert [g["op"] for g in prefs.log()] == ["add"]


def test_the_list_is_in_her_instruction_from_then_on(tmp_path):
    prefs = make(tmp_path)
    prefs.add("Keep replies short", "lasting", "keep things short")
    block = P.prompt_block(True, prefs)
    assert '#1 Keep replies short. He said: "keep things short"' in block
    assert "never what is true" in block and "[[pref drop ID]]" in block
    assert prefs.items()[0]["last_used_at"] is not None
    # Not addressed to her: she still follows the list but is not told how to change it.
    assert "[[pref" not in P.prompt_block(False, prefs)
    assert P.prompt_block(False, make(tmp_path / "empty")) == ""


def test_marks_from_speech_not_addressed_to_her_are_removed_but_change_nothing(tmp_path):
    prefs = make(tmp_path)
    reply, done = P.take_marks("Sure. [[pref add lasting: Be brief]]", "be brief", False, prefs)
    assert reply == "Sure." and done == [] and prefs.items() == []


def test_only_master_speaking_to_her_counts():
    assert P.addressed(True, False, None)                                   # typed in the console
    assert P.addressed(True, False, {"target_address": "MASTER_DIRECT"})
    assert not P.addressed(True, False, {"target_address": "ROOM_OTHER"})   # overheard
    assert not P.addressed(False, False, None)                              # someone else
    assert not P.addressed(True, True, None)                                # her reply after noise


def test_a_one_off_leaves_it_and_a_change_of_mind_drops_or_changes_it(tmp_path):
    prefs = make(tmp_path)
    prefs.add("Keep replies short", "lasting", "keep it short")
    # "More detail on this one": she answers in detail and writes no mark, so the preference stays.
    reply, done = P.take_marks("Here is the longer version...", "more detail on this one", True, prefs)
    assert done == [] and len(prefs.items()) == 1
    _, done = P.take_marks("Okay. [[pref change 1: Short, but with the key numbers]]", "short but give numbers", True, prefs)
    assert done[0]["ok"] and prefs.items()[0]["text"] == "Short, but with the key numbers"
    _, done = P.take_marks("Understood. [[pref drop 1]]", "talk as much as you like from now", True, prefs)
    assert done[0]["ok"] and prefs.items() == []
    assert [g["op"] for g in prefs.log()] == ["drop", "change", "add"]


def test_today_items_reset_on_their_own(tmp_path):
    clock = Clock()
    prefs = make(tmp_path, clock)
    prefs.add("No small talk", "today", "no small talk today")
    clock.t += P.TODAY_S + 1
    assert prefs.items() == []
    assert prefs.log()[0]["op"] == "expire"


def test_the_console_purge_counts_at_once(tmp_path):
    prefs = make(tmp_path)
    prefs.add("Keep replies short", "lasting", "keep it short")
    assert prefs.remove(1, by="console")["text"] == "Keep replies short"
    assert "Keep replies short" not in P.prompt_block(True, prefs)
    assert prefs.log()[0]["by"] == "console"
    assert prefs.remove(1, by="console") is None


def test_the_list_stays_short_and_bad_marks_do_nothing(tmp_path):
    prefs = make(tmp_path)
    for k in range(P.MAX_ITEMS):
        assert prefs.add(f"Preference {k}", "lasting", "q")[0]
    item, why = prefs.add("One too many", "lasting", "q")
    assert item is None and why == "the list is full"
    _, done = P.take_marks("Ok [[pref add forever: x]] [[pref drop 99]]", "q", True, prefs)
    assert [d["ok"] for d in done] == [False, False]
    assert prefs.add("Preference 0", "lasting", "q")[1] == "already kept"


def test_her_reply_prompt_carries_the_list(tmp_path, monkeypatch):
    from core.s2_atlas import System2Atlas
    prefs = make(tmp_path)
    prefs.add("Keep replies short", "lasting", "keep things short")
    atlas = System2Atlas.__new__(System2Atlas)
    monkeypatch.setattr(atlas, "_curiosity_xml", lambda: "", raising=False)
    pad = atlas._build_scratchpad(query="hi", affect={}, archetype="X", memories=[], tool_data={}, is_owner=True,
                                  preferences_text=P.prompt_block(True, prefs))
    identity = pad.split("</system_identity>")[0]
    assert "How Master likes you to talk to him" in identity and "Keep replies short" in identity
