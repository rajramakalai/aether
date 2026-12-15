"""Fixes from the 2026-12-10 review of the day's changes: install gating, delegate wording, honest hand-off, reach
second pass, her own findings labelled as hers, and stage directions that ate real words."""
import sys
import time
import types
from pathlib import Path

AETHER_DIR = Path(__file__).resolve().parent.parent
if str(AETHER_DIR) not in sys.path:
    sys.path.insert(0, str(AETHER_DIR))

from core import tool_workshop
from core.prosody_modulator import ProsodyModulator
from core.s1_reflex import System1Reflex
from core.s2_atlas import System2Atlas
from explorer import tools
from explorer.ledger import GoalLedger

CODE = '"""t"""\nUSES = ["demo-api"]\nDOMAINS = []\nPACKAGES = []\n\ndef run(query: str, keys: dict) -> str:\n    return "x"\n'


def _draft(ledger, name, status="needs_owner", note=tool_workshop.WORKSHOP_NOTE, created=None):
    spec = {"name": name, "what": f"do {name}", "uses": ["demo-api"], "domains": [], "packages": [], "code": CODE,
            "tests": [{"query": "a", "ok": True}], "runs_per_day": 10, "cost": "free"}
    pid = ledger.add_proposal(name, f"need {name}", spec, status, now=created or time.time())
    if note:
        ledger.set_proposal(pid, status, note=note)
    return pid


def test_a_background_proposal_is_never_installed_from_chat(tmp_path):
    db, tdir = str(tmp_path / "e.db"), tmp_path / "tools"
    ledger = GoalLedger(db)
    _draft(ledger, "explorer_keyed", status="unsent", note=None)
    _draft(ledger, "reviewed_keyed", status="needs_owner", note="labelled by the GitHub reviewer")
    for name in ("", "yes install it", "explorer_keyed", "reviewed_keyed"):
        assert not tool_workshop.approve_pending_tool(name, db_path=db, tools_dir=tdir)["installed"], name
    assert tools.installed(tdir) == []


def test_a_named_tool_must_match_exactly(tmp_path):
    db, tdir = str(tmp_path / "e.db"), tmp_path / "tools"
    ledger = GoalLedger(db)
    _draft(ledger, "veg_deals")
    _draft(ledger, "veg_deals_v2")
    out = tool_workshop.approve_pending_tool("deals", db_path=db, tools_dir=tdir)
    assert not out["installed"] and "veg_deals" in out["error"]
    out = tool_workshop.approve_pending_tool("my_tool:veg_deals_v2", db_path=db, tools_dir=tdir)
    assert out["installed"] and out["name"] == "veg_deals_v2"


def test_yes_without_a_name_installs_only_the_one_fresh_draft(tmp_path):
    db, tdir = str(tmp_path / "e.db"), tmp_path / "tools"
    ledger = GoalLedger(db)
    _draft(ledger, "old_one", created=time.time() - 3 * 86400)
    assert not tool_workshop.approve_pending_tool("yes, install it", db_path=db, tools_dir=tdir)["installed"]
    db2 = str(tmp_path / "e2.db")
    _draft(GoalLedger(db2), "fresh_one")
    assert not tool_workshop.approve_pending_tool("other_tool", db_path=db2, tools_dir=tdir)["installed"]
    assert tool_workshop.approve_pending_tool("yes, install it", db_path=db2, tools_dir=tdir)["name"] == "fresh_one"


def test_delegate_wording():
    r = System1Reflex()
    fire = ["ask the helper whether the repo is alive", "ask your workhorse whether Jina has limits",
            "get the helper to dig into the pricing page", "can you have your workhorse check PyPI?"]
    quiet = ["because you now have a workhorse to do your research", "do you have a workhorse to check this kind of stuff?"]
    for t in fire:
        assert r.evaluate(t, is_owner=True)["tool_intent"] == "DELEGATE_TASK", t
    for t in quiet:
        assert r.evaluate(t, is_owner=True)["tool_intent"] != "DELEGATE_TASK", t


def test_stage_directions_only_between_sentences():
    pm = ProsodyModulator()
    kept = "The stream (pauses every few seconds) because of the buffer."
    assert pm.parse_actor_cues(kept)["display_text"] == kept
    r = pm.parse_actor_cues("You'd *laugh* if you saw the bill.")
    assert r["display_text"] == "You'd *laugh* if you saw the bill." and r["spoken_text"] == "You'd laugh if you saw the bill."
    r = pm.parse_actor_cues("Nice catch. *smiles warmly* I see what you mean. (nods slowly)")
    assert "smiles" not in r["display_text"] and "nods" not in r["display_text"]


def test_a_failed_hand_off_reaches_her(tmp_path, monkeypatch):
    from explorer import briefing
    from explorer.society import SocietyClient, SocietyError
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from test_explorer import WordEmbedder

    class Refusing:
        def submit(self, brief):
            raise SocietyError("HTTP 429 daily limit of 8 tasks reached")

    started = []

    class Bg:
        def start_background(self, kind, query, fn, transcript="", tool_what=""):
            started.append((kind, fn()))

    monkeypatch.setattr(SocietyClient, "from_env", classmethod(lambda cls: Refusing()))
    monkeypatch.setattr("mind.embedder.get_embedder", lambda: WordEmbedder())
    monkeypatch.setattr("mind.service.enabled", lambda: False)
    monkeypatch.setattr(briefing, "_default_llm", lambda p: None)
    she = types.SimpleNamespace(goal_ledger=GoalLedger(str(tmp_path / "e.db")), bg_lookups=Bg())
    out = System2Atlas._delegate(she, "Can you ask a helper to check Jina's rate limits today?")
    assert out["pending"] is True and "not yet confirmed" in out["note"]
    assert time.time() < she._handoff_in_flight_until          # talk of it now is not a second task
    she._delegate_thread.join(timeout=5)
    assert she._handoff_in_flight_until == 0.0
    [(kind, res)] = started
    assert kind == "hand_to_helper" and res["handed_to_helper"] is False and "daily limit" in res["error"]


def test_talk_of_a_hand_off_being_sent_is_not_a_second_task(tmp_path):
    she = types.SimpleNamespace(goal_ledger=GoalLedger(str(tmp_path / "e.db")),
                                _handoff_in_flight_until=time.time() + 60)
    she._delegate = lambda *a, **k: (_ for _ in ()).throw(AssertionError("submitted twice"))
    said = "My workhorse is on it; I'll tell you what it finds."
    assert System2Atlas._keep_helper_promise(she, said, "thanks", [], {}, "")[0] == said


def test_a_reach_that_runs_nothing_gets_a_real_answer():
    calls = []
    she = types.SimpleNamespace(_call_llm=lambda sp, q, o, history=None, on_delta=None, max_tokens=0, mood="":
                                calls.append(sp) or ("Here is what I found earlier: X.", "m", 1.0))
    deltas = []
    out = System2Atlas._answer_without_lookup(she, "pad<reach/>", "<reach/>", "what did you do", True, [],
                                              deltas.append, 100, "nothing new ran")
    assert out[0] == "Here is what I found earlier: X." and deltas == [None]
    assert "<reach/>" not in calls[0] and "nothing new ran" in calls[0]


def test_her_own_findings_are_labelled_as_hers():
    she = types.SimpleNamespace(instinct=types.SimpleNamespace(menu=lambda: "- recent_findings: mine\n- web_search: web"))
    xml = System2Atlas._reach_xml(she, True, already_ran="recent_findings")
    assert "recent_findings first" not in xml and "recent_findings:" not in xml
    assert "recent_findings first" in System2Atlas._reach_xml(she, True, already_ran="web_search")


def test_tools_she_built_show_in_her_findings(tmp_path):
    from core.instinct import recent_findings
    db = str(tmp_path / "e.db")
    ledger = GoalLedger(db)
    pid = _draft(ledger, "veg_deals")
    ledger.set_proposal(pid, "installed", note="Approved by Master in conversation and installed.")
    _draft(ledger, "waiting_one")
    _draft(ledger, "retired_one", status="retired", note="retired")
    built = recent_findings("what did you do today", db_path=db)["tools_i_built"]
    assert [(b["tool"], b["state"].split(",")[0]) for b in built] == [("waiting_one", "built and tested"),
                                                                       ("veg_deals", "installed")]


def test_talk_of_a_finished_workhorse_task_is_not_a_new_one(tmp_path):
    from explorer.ledger import DONE
    ledger = GoalLedger(str(tmp_path / "e.db"))
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from test_explorer import WordEmbedder
    emb = WordEmbedder()
    gid, _ = ledger.add("latest stable pydantic version", emb.embed(["latest stable pydantic version"])[0], priority=0.9)
    ledger.hand_off(gid, "wh-1", "check pydantic")
    with ledger._conn() as c:
        c.execute("UPDATE goals SET status = ? WHERE goal_id = ?", (DONE, gid))
    she = types.SimpleNamespace(goal_ledger=ledger)
    she._delegate = lambda *a, **k: (_ for _ in ()).throw(AssertionError("sent a new task"))
    said = "I asked my workhorse to check the latest stable Pydantic version, and got back 2.14.4."
    assert System2Atlas._keep_helper_promise(she, said, "(Claude) what did you do today?", [], {}, "")[0] == said


def test_the_tool_lines_that_back_her_reply_survive_the_cut():
    from core.s2_atlas import _evidence_first
    body = "\n".join([f"{i}. Some Restaurant {i} - Mushroom Fried Rice: ₹{300 + i}, delivery 25-30 mins" for i in range(60)]
                     + ["61. Hotel Sunrise Pure Veg - Shelbyville, delivery 20-25 MINS", "   Mushroom Fried Rice: ₹199"])
    reply = "Hotel Sunrise Pure Veg in Shelbyville has mushroom fried rice for ₹199, delivered in 20–25 minutes."
    text, cut = _evidence_first(body, reply, 600)
    assert cut and len(text) <= 600
    assert "Hotel Sunrise Pure Veg" in text and "₹199" in text
    assert _evidence_first("short", reply, 600) == ("short", False)


def test_a_misspelled_name_never_reaches_a_tool_that_acts():
    from core.instinct import Instinct
    she = types.SimpleNamespace(all_tools=lambda: {k: None for k in (
        "web_search", "install_built_tool", "build_tool", "hand_to_helper", "my_tool:springfield_veg_deals")})
    resolve = lambda n: Instinct.resolve_name(she, n)
    for wrong in ("uninstall_built_tool", "discard_built_tool", "inspect_built_tool", "test_built_tool", "build_tools",
                  "hand_to_helpers"):
        assert resolve(wrong) is None, wrong
    assert resolve("install_built_tool") == "install_built_tool"
    assert resolve("web_searc") == "web_search"
    assert resolve("my_tool:sprinfgield_veg_deals") == "my_tool:springfield_veg_deals"


def test_her_marks_are_never_spoken_while_a_lookup_runs():
    from core.bg_lookups import think_aloud_lines
    opening, p1, p2 = think_aloud_lines("web_search", "jina limits",
                                        lead_in="Let me check that. [[note: promise | look into Jina]] [[pref: short]]")
    assert opening == "Let me check that." and "[[" not in p1 + p2
    assert "almost" not in (p1 + p2).lower()


def test_a_one_line_json_tool_output_still_gives_the_check_its_evidence():
    import json
    from core.s2_atlas import _evidence_first
    items = [{"question": f"Question {i} about something", "found": f"Finding number {i} with plenty of words " * 3}
             for i in range(40)]
    items.append({"question": "Australian breaches", "found": "Woolworths, Australia Post, Monash IVF and Megaport "
                                                              "reported breaches in one week."})
    body = json.dumps({"findings": items})
    text, cut = _evidence_first(body, "Woolworths and Megaport were both hit in the same week.", 1200)
    assert cut and text.strip() and len(text) <= 1200
    assert "Megaport" in text.split("\n")[0]
    one_line = "x " * 3000 + "Hotel Sunrise Pure Veg ₹199 " + "y " * 3000
    text, _ = _evidence_first(one_line, "Hotel Sunrise has it for ₹199.", 500)
    assert "₹199" in text and len(text) <= 500


def test_a_lead_in_never_says_the_hand_off_already_happened():
    from core.s2_atlas import _not_done_yet
    lead = ("I'm going to have the workhorse check the original reporting. I've handed it off. "
            "I want the answer grounded in what officials said.")
    assert _not_done_yet(lead) == ("I'm going to have the workhorse check the original reporting. "
                                   "I want the answer grounded in what officials said.")
    assert _not_done_yet("I asked my workhorse to look.") == ""


def test_claudes_test_lines_are_not_remembered_as_masters():
    from mind.events import Event, EventType, Origin
    from mind.writer import render_for_distiller
    from mind.topics import _speaker
    ev = lambda t, x: Event(type=t, text=x, origin=Origin.MASTER, ts=1.0)
    text = render_for_distiller([ev(EventType.USER_TEXT, "(Claude) Were those deals real?"),
                                 ev(EventType.USER_TEXT, "Good night")])
    assert "- Claude (an AI testing me, not Master) typed: (Claude) Were those deals real?" in text
    assert "- Master typed: Good night" in text
    assert _speaker("(Claude) hi") != "Master" and _speaker("hi") == "Master"
