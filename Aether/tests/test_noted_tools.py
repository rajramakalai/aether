"""2026-12-11, owner: a tool she tells Master she will build or fix later goes on her list for when she is free; when
he has stopped talking she takes it up herself, building it or handing it to her workhorse, and the note hears what
came of it."""
import sys
from pathlib import Path

AETHER_DIR = Path(__file__).resolve().parent.parent
if str(AETHER_DIR) not in sys.path:
    sys.path.insert(0, str(AETHER_DIR))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from mind.notes import DONE, OPEN, READY, NoteBook
from test_explorer import NOW, world  # noqa: F401  (fixture)
from test_workhorse_explorer import KEYLESS_CODE, FakeWorkhorseSociety, _make_explorer

HOUR = 3600.0
DELIVERABLE = {"name": "air_now", "what": "Current air quality for a place", "code": KEYLESS_CODE, "tests": ["fastapi"],
               "packages": [], "uses": [], "domains": ["pypi.org"], "runs_per_day": 10, "cost": "free"}


def _her(world, tmp_path, monkeypatch, answers):
    soc = FakeWorkhorseSociety()
    ex = _make_explorer(world, tmp_path, monkeypatch, answers, soc)
    ex.notes = NoteBook(world[2], clock=lambda: NOW)
    ex._workshop_at = NOW - 2 * HOUR          # she last sat down in her workshop two hours ago
    return ex, soc


def _write(ex, kind, words, by="aether", at=NOW - 60):
    ex.notes.clock = lambda: at
    n, why = ex.notes.add(kind, words, by=by, quote="Master: can you sort the air tool out?")
    assert n, why
    ex.notes.clock = lambda: NOW
    return n["note_id"]


def test_a_tool_she_noted_for_later_brings_her_to_her_workshop_once_she_is_free(world, tmp_path, monkeypatch):
    ex, soc = _her(world, tmp_path, monkeypatch, [])
    _write(ex, "task", "Remind Master about the electricity bill on Friday")          # not about a tool
    _write(ex, "idea", "Look at springfield_weather sometime", by="aha")             # not written in talk with him
    old = _write(ex, "task", "Fix the air tool so it keeps the current reading", at=NOW - 3 * HOUR)
    assert [n["note_id"] for n in ex.noted_tools()] == [old]
    assert not ex.noted_tool_waiting(NOW)      # noted before she last sat down: it waits for her next sitting
    new = _write(ex, "task", "Restore current conditions alongside the evening forecast in springfield_air_quality")
    assert [n["note_id"] for n in ex.noted_tools()] == [new, old]
    assert ex.noted_tool_waiting(NOW)


def test_she_hands_a_noted_tool_to_her_workhorse_and_a_task_becomes_ready_to_tell_master(world, tmp_path, monkeypatch):
    ex, soc = _her(world, tmp_path, monkeypatch, [{
        "build": True, "who": "workhorse", "need": "Current air quality and this evening's forecast for Springfield",
        "software": "", "spark": "", "note": "#{nid}", "why": "I told Master I would",
    }])
    nid = _write(ex, "task", "Restore current conditions alongside the evening forecast in springfield_air_quality")
    ex.llm_json.answers[0]["note"] = f"#{nid}"
    r = ex.cycle(NOW)                          # free, and a noted tool is waiting: the workshop comes first
    assert r["outcome"] == "handed_build" and r["workshop"]["note"] == nid
    prompt = ex.llm_json.prompts[0]
    assert "Notes you wrote in talk with Master that may be about a tool" in prompt and f"note #{nid} (task" in prompt
    spec = ex.ledger.proposals(("building",))[0]["spec"]
    assert spec["note_id"] == nid and f"note #{nid}" in spec["need"]
    n = ex.notes.get(nid)
    assert n["status"] == OPEN and n["last_checked_at"] == NOW and n["attempts"] == 0   # under way, not worn down
    assert ex.noted_tools() == [] and not ex.noted_tool_waiting(NOW + 60)      # it is being built
    soc.tasks[r["task_id"]].update(status="DONE", verified=True, answer="Built air_now.", deliverable=dict(DELIVERABLE))
    built = ex.check_builds(NOW + 600)
    assert built["outcome"] == "tool_built"
    n = ex.notes.get(nid)
    assert n["status"] == READY and "built and installed my tool air_now" in n["line"]   # Master hears, then it closes


def test_an_idea_built_from_her_notes_is_done_and_a_failed_build_leaves_it_open(world, tmp_path, monkeypatch):
    ex, soc = _her(world, tmp_path, monkeypatch, [
        {"build": True, "who": "workhorse", "need": "A Hugging Face trends tracker", "software": "", "spark": "",
         "note": "", "why": "noted it"},
        {"build": True, "who": "workhorse", "need": "A Hugging Face trends tracker", "software": "", "spark": "",
         "note": "", "why": "again"},
    ])
    nid = _write(ex, "idea", "Build a Hugging Face tracker that keeps last week's snapshot")
    ex.llm_json.answers[0]["note"] = ex.llm_json.answers[1]["note"] = str(nid)
    first = ex.workshop(NOW)
    soc.tasks[first["task_id"]].update(status="FAILED", error="sandbox crashed")
    failed = ex.check_builds(NOW + 600)
    assert failed["outcome"] == "build_failed"
    n = ex.notes.get(nid)
    assert n["status"] == OPEN and "build_failed" in n["line"] and "sandbox crashed" in n["line"]
    assert [x["note_id"] for x in ex.noted_tools()] == [nid]          # still on her list for the next sitting
    second = ex.workshop(NOW + HOUR)
    soc.tasks[second["task_id"]].update(status="DONE", verified=True, answer="ok", deliverable=dict(DELIVERABLE))
    assert ex.check_builds(NOW + HOUR + 600)["outcome"] == "tool_built"
    assert ex.notes.get(nid)["status"] == DONE                         # her own idea: the tool is the evidence


def test_her_prompt_says_a_tool_noted_for_later_is_on_her_free_time_list(monkeypatch):
    from core.s2_atlas import System2Atlas
    atlas = System2Atlas.__new__(System2Atlas)
    monkeypatch.setattr(atlas, "_curiosity_xml", lambda: "", raising=False)
    pad = atlas._build_scratchpad(query="hi", affect={}, archetype="X", memories=[], tool_data={}, is_owner=True)
    identity = pad.split("</system_identity>")[0]
    assert "is on your list for when you are free" in identity
    assert "build it yourself or hand it to your workhorse" in identity
    assert "nothing starts" not in identity


def test_a_tool_she_is_building_in_talk_comes_first_and_builds_in_flight_are_shown(world, tmp_path, monkeypatch):
    ex, soc = _her(world, tmp_path, monkeypatch, [{"build": False, "who": "", "need": "", "software": "", "spark": "",
                                                    "note": "", "why": "it is being built already"}])
    _write(ex, "task", "Add the hourly forecast to springfield_air_quality")
    running = ["Extend springfield_air_quality with tomorrow's hourly AQI"]
    monkeypatch.setattr(ex, "chat_builds", lambda: list(running))
    assert not ex.noted_tool_waiting(NOW)              # the build she started in talk may be this very tool
    ex.ledger.add_proposal("workhorse_build", "A Hugging Face trends tracker", {"task_id": "wh-1"}, "building", NOW)
    ex.workshop(NOW)
    prompt = ex.llm_json.prompts[0]
    assert "Tools being built for you right now (do not start these again):" in prompt
    assert "- A Hugging Face trends tracker" in prompt and "- Extend springfield_air_quality" in prompt
    running.clear()
    _write(ex, "task", "Fix the parser in springfield_weather", at=NOW + 10)
    assert ex.noted_tool_waiting(NOW + 20)            # the talk build is done; a newer note brings her back


def test_a_noted_tool_is_left_to_her_workshop_not_taken_up_by_her_idle_check(world, tmp_path, monkeypatch):
    ex, soc = _her(world, tmp_path, monkeypatch, [])
    tool = _write(ex, "task", "Fix the air tool so it keeps the current reading", at=NOW)
    assert ex.notes.due_for_check(NOW + 700) is None          # put off for her workshop, no attempt counted
    other = _write(ex, "task", "Fix the date in the summary I gave Master", at=NOW)
    assert [n["note_id"] for n in ex.noted_tools()] == [tool]  # a bare "fix" is not about a tool
    assert ex.notes.due_for_check(NOW + 700)["note_id"] == other
    assert ex.notes.get(tool)["attempts"] == 0


def test_a_tool_waiting_in_review_is_not_offered_again_and_its_note_says_what_happened(world, tmp_path, monkeypatch):
    ex, soc = _her(world, tmp_path, monkeypatch, [{"build": True, "who": "me", "need": "A Groq usage checker",
                                                    "software": "", "spark": "", "note": "", "why": "noted it"}])
    nid = _write(ex, "idea", "Build a Groq usage checker that reads my key's limits")
    ex.llm_json.answers[0]["note"] = str(nid)
    seen = {}

    def build(need, now, *, note_id=None):
        seen["note_id"] = note_id
        ex.ledger.add_proposal("groq_usage", need, {"name": "groq_usage", "note_id": note_id}, "proposed", now)
        return {"outcome": "proposed", "need": need, "name": "groq_usage", "issue": 9}

    monkeypatch.setattr(ex, "build", build)
    r = ex.workshop(NOW)
    assert r["outcome"] == "proposed" and seen["note_id"] == nid
    line = ex.notes.get(nid)["line"]
    assert "went to review as a proposal (issue #9)" in line and "Master's approval" not in line and "key" not in line
    assert ex.noted_tools() == []                              # waiting in review: not offered again
    ex._settle_note(nid, {"outcome": "proposal_rejected", "name": "groq_usage", "why": "it reads the key itself"})
    assert "groq_usage was turned down in review: it reads the key itself" in ex.notes.get(nid)["line"]


def test_after_a_restart_only_a_sitting_in_her_workshop_counts_as_one(world, tmp_path, monkeypatch):
    ex, soc = _her(world, tmp_path, monkeypatch, [])
    ex.ledger.log_cycle("handed_build", None, {"workshop": {"who": "workhorse"}}, NOW - 3600)
    ex.ledger.log_cycle("tool_built", None, {"name": "air_now", "built_by": "workhorse"}, NOW - 60)   # collected
    ex._workshop_at = None
    assert ex._last_workshop() == NOW - 3600


def test_pending_requirement_note_waits_for_clarity_then_wakes_workshop(world, tmp_path, monkeypatch):
    """Owner, 2026-12-11: a complex/unclear ask marked pending requirements (needs_detail) stays out of the
    free-time workshop and idle check until clarified in talk with Master; once promoted to open, the workshop
    wakes and passes the captured expectation to the workhorse."""
    from mind import notes as notes_mod
    ex, soc = _her(world, tmp_path, monkeypatch, [
        {"build": True, "who": "workhorse", "need": "Build a personal finance tracker tool",
         "software": "", "spark": "", "note": "", "why": "Master clarified what he wants"}
    ])
    ex._workshop_at = NOW  # she already had a workshop sitting at NOW

    # Turn 1: vague complex idea -> marked pending requirements with [[note clarify: ...]]
    clean, marks = notes_mod.take_marks(
        "Let's unpack what you'd actually want to track before I build anything. "
        "[[note clarify: build a personal finance tracker tool — still unclear which accounts and cadence Master wants]]",
        "maybe build me something for my finances, not sure what yet", True, ex.notes,
    )
    assert marks and marks[0]["ok"] and marks[0]["op"] == "clarify"
    nid = marks[0]["id"]
    n = ex.notes.get(nid)
    assert n["status"] == notes_mod.NEEDS_DETAIL
    assert n["node_id"] in ex.notes.open_node_ids()          # protected from memory decay
    assert ex.noted_tools() == []                            # NOT sent to workshop prematurely
    assert not ex.noted_tool_waiting(NOW + 120)              # does NOT wake workshop
    assert ex.notes.due_for_check(NOW + 86400) is None       # idle heartbeat leaves it alone too
    xml = notes_mod.prompt_block(ex.notes, True)
    assert f'id="{nid}"' in xml and 'status="needs_detail"' in xml and "Pending requirements" in xml

    # Turn 2: Master clarifies -> Aether promotes to open with full expectation
    ex.notes.clock = lambda: NOW + 300
    clean2, marks2 = notes_mod.take_marks(
        "Got it — weekly UPI + credit card CSV summary by category. "
        f"[[note open {nid}: weekly CSV expense tracker tool for UPI and credit card spend grouped by category]]",
        "just weekly CSV summaries of UPI and credit card spend by category", True, ex.notes,
    )
    assert marks2 and marks2[0]["ok"] and marks2[0]["op"] == "open"
    n2 = ex.notes.get(nid)
    assert n2["status"] == notes_mod.OPEN
    xml2 = notes_mod.prompt_block(ex.notes, True)
    assert "weekly CSV expense tracker tool" in xml2         # Latest progress visible on OPEN note in prompt
    assert [x["note_id"] for x in ex.noted_tools()] == [nid]
    assert ex.noted_tool_waiting(NOW + 360)                  # wakes workshop after clarification

    # Workshop runs once Master stops talking and passes the clarified expectation into the workhorse brief
    ex.llm_json.answers[0]["note"] = str(nid)
    res = ex.workshop(NOW + 400)
    assert res["outcome"] == "handed_build"
    assert "weekly CSV expense tracker tool" in res["need"]
    assert not ex.noted_tool_waiting(NOW + 420)              # does NOT loop after workshop sits down

    # Workshop progress (e.g., build_failed by="workshop") must never re-trigger noted_tool_waiting
    ex._settle_note(nid, {"outcome": "build_failed", "name": "finance_tracker", "why": "sandbox error"})
    ex.ledger.set_proposal(res["proposal_id"], "failed", note="sandbox error", now=NOW + 430)
    assert not ex.noted_tool_waiting(NOW + 440)


def test_open_note_can_be_marked_clarify_and_not_done_guard_blocks_premature_close(world, tmp_path, monkeypatch):
    from mind import notes as notes_mod
    ex, _ = _her(world, tmp_path, monkeypatch, [])
    nid = _write(ex, "task", "Build a smart reminder tool")
    # Existing open note moved into pending requirements
    _, m1 = notes_mod.take_marks(f"Still fuzzy on triggers. [[note clarify {nid}: need Master's trigger rules]]",
                                 "not sure how it should alert me", True, ex.notes)
    assert m1[0]["ok"] and ex.notes.get(nid)["status"] == notes_mod.NEEDS_DETAIL
    assert ex.noted_tools() == []

    # Open bug fix: a done mark whose own words say it did not happen stays open as progress
    _, m2 = notes_mod.take_marks(f"Skipped for now. [[note done {nid}: skipped because the daily limit was hit]]",
                                 "did it run?", True, ex.notes)
    assert m2[0]["op"] == "progress" and ex.notes.get(nid)["status"] == notes_mod.NEEDS_DETAIL
