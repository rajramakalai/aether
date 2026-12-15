"""A tool she builds or installs in conversation becomes a memory of hers (2026-12-10: she built and installed
springfield_veg_deals, then said that evening she had built nothing today, because nothing was remembered)."""
import sys
import types
from pathlib import Path

AETHER_DIR = Path(__file__).resolve().parent.parent
if str(AETHER_DIR) not in sys.path:
    sys.path.insert(0, str(AETHER_DIR))

from core import tool_workshop
from core.s2_atlas import System2Atlas


class _Mind:
    def __init__(self):
        self.episodes = []
        self.noted = []

    def note(self, type, origin, text, ref=None, **meta):
        self.noted.append((type.value, origin.value, text))

    def record_episode(self, goal, action, status, outcome="", lesson="", source_ref=None):
        self.episodes.append({"goal": goal, "action": action, "status": status, "outcome": outcome, "lesson": lesson})
        return "a_test"


def _she(monkeypatch, mind):
    from mind import service as mind_service
    monkeypatch.setattr(mind_service, "enabled", lambda: True)
    monkeypatch.setattr(mind_service, "get_mind", lambda: mind)
    she = types.SimpleNamespace(goal_ledger=types.SimpleNamespace(db_path="unused.db"))
    she._remember_tool_work = System2Atlas._remember_tool_work
    she._remember_build = lambda brief, res, **k: System2Atlas._remember_build(she, brief, res, **k)
    she._build_now = lambda *a, **k: System2Atlas._build_now(she, *a, **k)
    return she


def test_a_build_waiting_for_master_is_remembered_with_its_real_test_count(monkeypatch):
    mind = _Mind()
    she = _she(monkeypatch, mind)
    System2Atlas._remember_build(she, "Wrap the deals app at /swiggy-deals/m2m/docs", {
        "status": "needs_owner_approval", "name": "veg_deals", "tests_passed": 2, "tests_total": 3,
        "uses": ["swiggy-deals"]})
    [ep] = mind.episodes
    assert ep["status"] == "SUCCESS" and "veg_deals" in ep["action"]
    assert "2 of 3" in ep["outcome"] and "swiggy-deals" in ep["outcome"] and "yes" in ep["outcome"]
    assert ep["lesson"] == ""            # not installed: she cannot do it yet


def test_a_failed_build_is_remembered_as_a_failure(monkeypatch):
    mind = _Mind()
    she = _she(monkeypatch, mind)
    System2Atlas._remember_build(she, "a tool", {"status": "build_failed", "name": "x", "why": "no test worked"})
    assert mind.episodes[0]["status"] == "FAILURE" and "no test worked" in mind.episodes[0]["outcome"]


def test_installing_after_master_says_yes_is_remembered_and_learned(monkeypatch):
    mind = _Mind()
    she = _she(monkeypatch, mind)
    monkeypatch.setattr(tool_workshop, "approve_pending_tool", lambda name, db_path=None: {
        "ok": True, "installed": True, "name": "veg_deals", "what": "find veg deals nearby",
        "output": "Installed my new tool `veg_deals`."})
    res = System2Atlas._install_built_tool(she, "veg_deals")
    assert res["installed"]
    [ep] = mind.episodes
    assert "Installed my tool veg_deals" in ep["action"] and ep["status"] == "SUCCESS"
    assert "find veg deals nearby" in ep["lesson"]


def test_a_refused_install_writes_no_memory(monkeypatch):
    mind = _Mind()
    she = _she(monkeypatch, mind)
    monkeypatch.setattr(tool_workshop, "approve_pending_tool", lambda name, db_path=None: {
        "ok": False, "installed": False, "error": "There is no passing pending tool waiting for approval."})
    System2Atlas._install_built_tool(she, "nothing")
    assert mind.episodes == []


def test_the_background_build_records_its_outcome(monkeypatch):
    mind = _Mind()
    she = _she(monkeypatch, mind)
    ran = {}

    class _Bg:
        def start_background(self, kind, query, fn, transcript="", tool_what="", for_whom="master"):
            ran["result"] = fn()
            return types.SimpleNamespace(lookup_id="bg-1")

    she.bg_lookups = _Bg()
    monkeypatch.setattr(tool_workshop, "build_tool_from_conversation",
                        lambda brief, db_path=None: {"status": "installed", "name": "k", "what": "do k",
                                                     "output": "built k"})
    out = System2Atlas._start_tool_build(she, "build k")
    assert out["started_in_background"] and ran["result"]["status"] == "installed"
    assert mind.episodes and mind.episodes[0]["lesson"].startswith("I can now do k")


def test_a_finished_build_goes_into_her_stream_so_she_cannot_lose_it(monkeypatch):
    """2026-12-11: the build finished while the talk had moved on; she let the one-time background note pass and,
    asked two turns later how it went, said it was still being built."""
    mind = _Mind()
    she = _she(monkeypatch, mind)
    System2Atlas._remember_build(she, "a weather tool", {"status": "installed", "name": "springfield_weather",
                                                         "what": "Find today's hourly rain chance"})
    [(kind, origin, text)] = mind.noted
    assert kind == "tool_result" and origin == "forebrain"
    assert "springfield_weather" in text and "installed" in text and "hourly rain chance" in text


def test_a_waiting_or_failed_build_is_told_as_it_is(monkeypatch):
    mind = _Mind()
    she = _she(monkeypatch, mind)
    System2Atlas._remember_build(she, "deals", {"status": "needs_owner_approval", "name": "veg_deals",
                                                "tests_passed": 2, "tests_total": 3, "uses": ["swiggy-deals"]})
    System2Atlas._remember_build(she, "x", {"status": "build_failed", "name": "x", "why": "no test worked"})
    waiting, failed = [n[2] for n in mind.noted]
    assert "not installed yet" in waiting and "2 of 3" in waiting and "yes" in waiting
    assert "could not build x" in failed and "no test worked" in failed


def test_installing_in_the_turn_adds_no_stream_line(monkeypatch):
    """She answers that turn from the install result itself; only background builds need the stream line."""
    mind = _Mind()
    she = _she(monkeypatch, mind)
    monkeypatch.setattr(tool_workshop, "approve_pending_tool", lambda name, db_path=None: {
        "ok": True, "installed": True, "name": "veg_deals", "what": "find veg deals nearby", "output": "ok"})
    System2Atlas._install_built_tool(she, "veg_deals")
    assert mind.noted == []


def test_the_started_build_says_what_she_is_building(monkeypatch):
    """2026-12-11: told only "this tool", she said she had not started the release checker she had just started."""
    mind = _Mind()
    she = _she(monkeypatch, mind)

    class _Bg:
        def start_background(self, kind, query, fn, transcript="", tool_what="", for_whom="master"):
            return types.SimpleNamespace(lookup_id="bg-2")

    she.bg_lookups = _Bg()
    out = System2Atlas._start_tool_build(she, "A keyless checker for anomalyco/opencode stable releases")
    assert out["started_in_background"] and "anomalyco/opencode stable releases" in out["building"]


def test_the_tool_judge_and_the_draft_know_todays_date(tmp_path):
    """2026-12-11: a judge without the date called a release of 2026-12-09 "a future date" and failed a working tool."""
    from explorer.explorer import Explorer
    seen = []

    def judge(prompt):
        seen.append(prompt)
        return {"useful": True, "why": "real release"}

    ex = Explorer.__new__(Explorer)
    ex.clock = lambda: 1796948900.0            # 2026-12-11
    ex.judge_json = judge
    ok, _ = Explorer._judge_output(ex, {"what": "latest release"}, "anomalyco/opencode", "v2.5.1 (2026-12-09)")
    assert ok and "11 December 2026" in seen[0]


def test_her_prompt_says_a_build_decided_now_starts_in_that_reply(monkeypatch):
    """2026-12-11: twice she said "Now" and "I'll fix it", wrote a task note, and no build started."""
    from core.s2_atlas import System2Atlas
    atlas = System2Atlas.__new__(System2Atlas)
    monkeypatch.setattr(atlas, "_curiosity_xml", lambda: "", raising=False)
    pad = atlas._build_scratchpad(query="hi", affect={}, archetype="X", memories=[], tool_data={}, is_owner=True)
    identity = pad.split("</system_identity>")[0]
    assert "now means starting it in that same reply with [[look: build_tool | what it should do]]" in identity
