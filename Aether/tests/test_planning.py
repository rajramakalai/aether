"""About once a day she looks at each aspiration as a whole and picks her own next moves for it."""
import sys
from dataclasses import replace
from pathlib import Path

AETHER_DIR = Path(__file__).resolve().parent.parent
if str(AETHER_DIR) not in sys.path:
    sys.path.insert(0, str(AETHER_DIR))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from explorer.aspirations import overview
from explorer.explorer import Explorer
from explorer.ledger import DONE, OPEN, PARKED, WAITING
from test_explorer import DAY, NOW, ScriptedLLM, world  # noqa: F401  (fixture)
from test_explorer_handoff import FakeSociety

SYSTEMS = {"key": "systems", "title": "Systems that run reliably at no cost",
           "why": "Keep Master's services running on free compute.", "topics": ["free LLM APIs and rate limits"]}
VOICE = {"key": "self", "title": "Grow into myself", "why": "Understand who I am becoming.",
         "topics": ["voice: text to speech"]}


def planner(world, llm, society=None, aspirations=(SYSTEMS,)):
    cfg, emb, tree, led = world
    cfg = replace(cfg, planning=True, aspirations=[dict(a) for a in aspirations])
    return Explorer(cfg, emb, tree, led, llm_json=llm, sources=[lambda c: []], clock=lambda: NOW,
                    fetch=lambda u, c: "", society=society)


def brief(headline="Should I fall back from Groq sooner?", needs=True, **kw):
    return {"needs_master": needs, "why_him": "It changes how your services call providers.", "headline": headline,
            "terms": [{"term": "Groq", "means": "a company serving open models fast, with a free tier"}],
            "background": "Groq's free tier allows 30 requests a minute.", "why_it_matters": "Replies stall at peak.",
            "options": [{"choice": "Accept", "means": "the router moves on after the first refusal"},
                        {"choice": "Reject", "means": "nothing changes"}],
            "recommendation": "Accept; it costs nothing.", "unknowns": "", **kw}


def filed(led, emb, question, status, key="systems", finding="", now=NOW):
    gid, _ = led.add(question, emb.embed([question])[0], 0.5, now=now)
    led.file_under(gid, key)
    if status != OPEN:
        led.close(gid, status, finding=finding, now=now)
    return gid


def test_she_plans_an_aspiration_from_what_she_found_and_only_grounded_moves_are_kept(world):
    cfg, emb, tree, led = world
    groq = filed(led, emb, "What is Groq's free tier limit?", DONE, finding="30 requests per minute.")
    stuck = filed(led, emb, "Can Cerebras serve Llama 70B for free?", PARKED)
    led.record_try(stuck, "search", "Cerebras free tier Llama 70B", NOW)
    filed(led, emb, "Pizza in Naples?", DONE, key="family", finding="Margherita.")
    llm = ScriptedLLM({"knows": "Groq allows 30 a minute.", "unknown": "Whether Cerebras is free for 70B.",
                       "moves": [
                           {"kind": "question", "text": "Which providers serve Llama 70B on a free tier?",
                            "why": "to replace Groq at peak", "based_on": [], "priority": 1.1},
                           {"kind": "proposal", "text": "Fall back from Groq after the first 429.",
                            "why": "it allows only 30 a minute", "based_on": [groq]},
                           {"kind": "missing", "text": "I cannot sign up to a provider to test its free tier.",
                            "why": "search did not say", "based_on": [stuck]},
                           {"kind": "proposal", "text": "Buy a GPU.", "why": "", "based_on": ["made-up"]}]},
                      brief(), brief("Could you sign me up to a provider so I can test it?"))
    ex = planner(world, llm)
    ex.cfg = replace(ex.cfg, plan_moves=4)
    r = ex.cycle(NOW)
    prompt = llm.prompts[0]
    assert r["outcome"] == "plan" and r["aspiration"] == "systems"
    assert f"id={groq}: What is Groq's free tier limit? -> 30 requests per minute." in prompt and "Pizza" not in prompt
    assert f'id={stuck}: Can Cerebras serve Llama 70B for free? (tried: search "Cerebras free tier Llama 70B")' in prompt
    assert "- experiment:" not in prompt                              # no helper: not a move open to her
    assert [m["kind"] for m in r["moves"]] == ["question", "proposal", "missing"]
    assert r["set_aside"] == [{"kind": "proposal", "text": "Buy a GPU.", "reason": "rests on nothing she found"}]
    q = next(g for g in led.goals((OPEN,)) if g["question"].startswith("Which providers"))
    assert q["aspiration"] == "systems" and q["priority"] == 1.1 and q["why"].startswith("from my plan for")
    waiting = led.moves("systems", ("for_master",))
    assert {m["kind"] for m in waiting} == {"proposal", "missing"} and waiting[0]["based_on"] in ([groq], [stuck])
    assert led.latest_plan("systems")["knows"] == "Groq allows 30 a minute."
    # a day's rest before she looks at it again
    assert ex.plan_due(NOW + 3600) is None and ex.plan_due(NOW + DAY)["key"] == "systems"


def test_the_aspiration_she_looked_at_least_recently_comes_first(world):
    cfg, emb, tree, led = world
    led.add_plan("systems", "a", "b", NOW - 2 * DAY)
    led.add_plan("self", "a", "b", NOW - 3 * DAY)
    assert planner(world, ScriptedLLM(), aspirations=(SYSTEMS, VOICE)).plan_due(NOW)["key"] == "self"


def test_an_experiment_goes_to_a_helper_and_a_repeated_proposal_is_not_put_to_master_twice(world):
    cfg, emb, tree, led = world
    groq = filed(led, emb, "What is Groq's free tier limit?", DONE, finding="30 requests per minute.")
    first = ScriptedLLM({"knows": "", "unknown": "", "moves": [
        {"kind": "proposal", "text": "Fall back from Groq after the first 429.", "based_on": [groq]}]}, brief())
    planner(world, first).cycle(NOW)
    society = FakeSociety()
    llm = ScriptedLLM({"knows": "", "unknown": "", "moves": [
        {"kind": "experiment", "text": "How fast does Groq answer at peak?", "task": "Time 5 Groq calls; report each.",
         "priority": 0.9},
        {"kind": "proposal", "text": "Fall back from Groq after the first 429.", "based_on": [groq]}]})
    r = planner(world, llm, society).cycle(NOW + DAY)
    assert "- experiment:" in llm.prompts[0] and "proposal: Fall back from Groq after the first 429. (for_master)" in llm.prompts[0]
    assert [m["kind"] for m in r["moves"]] == ["experiment"] and society.briefs[0].startswith("Time 5 Groq calls")
    assert r["set_aside"][0]["reason"] == "already waiting for Master"
    over = ScriptedLLM({"knows": "", "unknown": "", "moves": [
        {"kind": "question", "text": f"Question {k}?", "priority": 0.5} for k in range(4)]})
    r = planner(world, over).cycle(NOW + 2 * DAY)
    assert len(r["moves"]) == 3 and r["set_aside"] == [{"kind": "question", "text": "Question 3?",
                                                        "reason": "more moves than she may pick"}]
    exp = led.moves("systems", ("handed",))[0]
    assert led.get(exp["goal_id"])["status"] == WAITING


def test_a_failed_plan_stores_nothing_and_the_overview_shows_her_view(world):
    cfg, emb, tree, led = world
    r = planner(world, ScriptedLLM(None)).cycle(NOW)
    assert r["outcome"] == "llm_failed" and led.latest_plan("systems") is None
    groq = filed(led, emb, "What is Groq's free tier limit?", DONE, finding="30 requests per minute.")
    planner(world, ScriptedLLM({"knows": "Groq allows 30 a minute.", "unknown": "Peak latency.", "moves": [
        {"kind": "proposal", "text": "Fall back early.", "based_on": [groq]}]}, brief())).cycle(NOW + 60)
    view = next(a for a in overview(led, replace(cfg, aspirations=[SYSTEMS])) if a["key"] == "systems")
    assert view["plan"]["knows"] == "Groq allows 30 a minute." and view["plan"]["unknown"] == "Peak latency."
    assert [m["text"] for m in view["for_master"]] == ["Fall back early."]


def test_master_answers_a_proposal_and_it_goes_to_her_memory_and_her_next_plan(world):
    import pytest
    from explorer.aspirations import answer_move
    cfg, emb, tree, led = world
    groq = filed(led, emb, "What is Groq's free tier limit?", DONE, finding="30 requests per minute.")
    planner(world, ScriptedLLM({"knows": "", "unknown": "", "moves": [
        {"kind": "proposal", "text": "Fall back from Groq after the first 429.", "based_on": [groq]},
        {"kind": "missing", "text": "I cannot sign up to providers.", "based_on": [groq]}]},
        brief(), brief("Could you sign me up to providers?"))).cycle(NOW)
    proposal, missing = sorted(led.moves("systems", ("for_master",)), key=lambda m: m["move_id"])
    acfg = replace(cfg, aspirations=[SYSTEMS])
    with pytest.raises(ValueError):
        answer_move(led, tree, proposal["move_id"], "maybe", cfg=acfg)
    moved = answer_move(led, tree, proposal["move_id"], "accepted", "Do it in the OmniRoute client.", acfg)
    assert moved["status"] == "accepted" and moved["note"] == "Do it in the OmniRoute client."
    assert answer_move(led, tree, proposal["move_id"], "rejected", cfg=acfg) is None      # answered once
    answer_move(led, tree, missing["move_id"], "rejected", cfg=acfg)
    # her memory: what she put to him, what he said, and his words as the lesson
    goals = {g["text"]: g for g in tree.episodes()}
    g = goals["I proposed to Master: Fall back from Groq after the first 429."]
    act = tree.children(g["node_id"])[0]
    assert act["text"] == "Put it to Master, for: Systems that run reliably at no cost"
    assert act["outcome_status"] == "SUCCESS" and act["outcome_text"] == "He accepted it: Do it in the OmniRoute client."
    assert g["lesson"] == "Do it in the OmniRoute client."
    m = tree.children(goals["I told Master I lack the ability: I cannot sign up to providers."]["node_id"])[0]
    assert m["outcome_status"] == "FAILURE" and m["outcome_text"] == "He turned it down"
    # her next plan for it sees his answers
    llm = ScriptedLLM({"knows": "", "unknown": "", "moves": []})
    planner(world, llm).cycle(NOW + DAY)
    assert "proposal: Fall back from Groq after the first 429. (accepted: Do it in the OmniRoute client.)" in llm.prompts[0]
    assert "missing: I cannot sign up to providers. (rejected)" in llm.prompts[0]


def test_the_answer_endpoint_takes_only_accept_or_reject():
    from fastapi.testclient import TestClient
    from server import app
    r = TestClient(app).post("/api/aether/moves/1/answer", json={"decision": "maybe"})
    assert r.status_code == 400



def test_nothing_reaches_master_unexplained_or_when_she_could_settle_it_herself(world):
    from explorer.aspirations import for_master
    cfg, emb, tree, led = world
    groq = filed(led, emb, "What is Groq's free tier limit?", DONE, finding="30 requests per minute.")
    g, _ = tree.add_goal("What is Groq's free tier limit?")
    tree.add_action(g, 'Searched the web for "Groq free tier" and read https://groq.com/pricing', "SUCCESS", "30 a minute")
    with __import__("sqlite3").connect(led.db_path) as c:
        c.execute("UPDATE goals SET memory_node_id = ? WHERE goal_id = ?", (g, groq))
    llm = ScriptedLLM({"knows": "", "unknown": "", "moves": [
        {"kind": "proposal", "text": "Fall back from Groq after the first 429.", "based_on": [groq]},
        {"kind": "proposal", "text": "Check Groq's pricing page again.", "based_on": [groq]},
        {"kind": "missing", "text": "I cannot see the router's logs.", "based_on": [groq]}]},
        brief(),
        brief(needs=False, why_him="I can read the page myself."),
        {"needs_master": True, "headline": "Logs?", "background": "", "options": [], "recommendation": ""})
    r = planner(world, llm).cycle(NOW)
    # the brief is asked for with how she found it out, for someone who has read none of it
    assert 'how you found it: Searched the web for "Groq free tier" and read https://groq.com/pricing' in llm.prompts[1]
    assert "has read none of this" in llm.prompts[1] and "does it really need him" in llm.prompts[1]
    assert [m["text"] for m in r["moves"]] == ["Fall back from Groq after the first 429."]
    assert [s["reason"] for s in r["set_aside"]] == ["she can settle it herself: I can read the page myself.",
                                                     "the write-up for Master was incomplete"]
    # the page has the brief and what it rests on, with how she found it
    [m] = for_master(led, tree, replace(cfg, aspirations=[SYSTEMS]), ("for_master",))
    assert m["brief"]["headline"] == "Should I fall back from Groq sooner?" and m["brief"]["options"][0]["choice"] == "Accept"
    assert m["brief"]["terms"] == [{"term": "Groq", "means": "a company serving open models fast, with a free tier"}]
    assert m["aspiration_title"] == SYSTEMS["title"]
    assert m["rests_on"][0]["finding"] == "30 requests per minute."
    assert m["rests_on"][0]["how"] == ['Searched the web for "Groq free tier" and read https://groq.com/pricing']
    # in conversation she is given the write-up, not the bare line
    from explorer.asking import waiting_xml
    xml = waiting_xml([m], replace(cfg, aspirations=[SYSTEMS]))
    assert "Should I fall back from Groq sooner? Background: Groq&#x27;s free tier" in xml
    assert "Groq: a company serving open models fast" in xml and "You would: Accept; it costs nothing." in xml
    assert "For you page" in xml


def test_the_for_you_page_is_served():
    from fastapi.testclient import TestClient
    from server import app
    r = TestClient(app).get("/asks")
    assert r.status_code == 200 and "Waiting for your answer" in r.text
