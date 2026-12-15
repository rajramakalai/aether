"""Her mind does not idle: with nothing to take up she chooses what to do (go back to a question she left, think
over what she found, ...), tends a neglected aspiration, and only backs off while no model answers."""
from dataclasses import replace

from explorer.explorer import Explorer
from explorer.ledger import DONE, DORMANT, OPEN, PARKED
from test_explorer import DAY, NOW, ScriptedLLM, world  # noqa: F401  (world is a fixture)


def ex_for(world, *answers, **cfg_changes):
    cfg, emb, tree, led = world
    return Explorer(replace(cfg, **cfg_changes), emb, tree, led, llm_json=ScriptedLLM(*answers),
                    sources=[lambda c: []], clock=lambda: NOW)


def add(world, question, status=OPEN, parent=None, priority=0.5, aspiration="", finding="", node=None, now=NOW):
    cfg, emb, tree, led = world
    gid, _ = led.add(question, emb.embed([question])[0], priority, parent_id=parent, dedup_cosine=2.0, now=now)
    if status != OPEN or finding:
        led.close(gid, status, finding, "", node, now)
    if aspiration:
        led.file_under(gid, aspiration)
    return gid


def test_while_no_model_answers_she_backs_off_doubling_each_time(world):
    led = world[3]
    ex = ex_for(world, rest_after_failure_min=1.0, failure_backoff_max_min=30.0)
    led.log_cycle("llm_failed", now=NOW - 90)
    assert ex.should_explore(NOW)[0]                                  # one failure: 1 minute
    led.log_cycle("llm_failed", now=NOW - 90)
    led.log_cycle("llm_failed", now=NOW - 90)
    assert ex.should_explore(NOW) == (False, "resting after llm_failed")   # three in a row: 4 minutes
    assert ex.should_explore(NOW + 3 * 60)[0]
    for _ in range(10):
        led.log_cycle("llm_failed", now=NOW - 90)
    assert not ex.should_explore(NOW + 25 * 60)[0]                    # thirteen in a row: long ...
    assert ex.should_explore(NOW + 31 * 60)[0]                        # ... but never more than 30 minutes


def test_with_nothing_open_she_can_choose_to_take_up_a_question_she_left(world):
    add(world, "How does Kokoro stream audio chunks?", DORMANT, priority=0.4)
    want = add(world, "Which free GPUs can run Kokoro?", DORMANT, priority=0.9)
    led = world[3]
    ex = ex_for(world, {"do": "return", "goal": want, "why": "I most want to know it"}, {"how": "feeds", "with": ""},
                {"question": "Which free GPUs can run Kokoro?", "finding": "A T4 on Colab runs it.", "answered": True})
    r = ex.cycle(NOW)
    assert "Questions you left:" in ex.llm_json.prompts[0] and f"id={want}" in ex.llm_json.prompts[0]
    assert r["chose"]["do"] == "return" and r["goal_id"] == want and r["outcome"] == "finding"


def test_a_stalled_line_is_left_for_a_question_passed_by_higher_up_the_same_tree(world):
    led = world[3]
    root = add(world, "How can my memory last longer?", DONE, finding="Mass slows decay.", priority=1.0)
    passed_by = add(world, "Is resonance enough for retrieval?", DORMANT, parent=root, priority=0.6)
    elsewhere = add(world, "What are the NSE trading APIs?", DORMANT, priority=0.95)
    stuck1 = add(world, "Where is the memory writer?", PARKED, parent=root, priority=1.0)
    stuck2 = add(world, "Where is the handler for notes?", PARKED, parent=stuck1, priority=1.0)
    below = add(world, "Is there a dispatcher module?", DORMANT, parent=stuck2, priority=0.99)
    deeper = add(world, "Where is the dispatcher configured?", OPEN, parent=stuck2, priority=1.0)
    r = ex_for(world).cycle(NOW)
    assert r["outcome"] == "backtracked" and r["goal_id"] == passed_by           # same tree, above the stall
    assert led.get(passed_by)["priority"] > led.get(deeper)["priority"]          # it now leads ...
    assert led.get(deeper)["priority"] == 0.5 and led.get(deeper)["status"] == OPEN   # ... the stalled one waits
    assert led.get(below)["status"] == DORMANT and led.get(elsewhere)["status"] == DORMANT


def test_she_thinks_over_an_older_finding_and_keeps_only_what_it_really_gives(world):
    cfg, emb, tree, led = world
    node, _ = tree.add_goal("How does Kokoro stream audio?")
    old = add(world, "How does Kokoro stream audio?", DONE, finding="It sends 120 ms chunks.", node=node,
              now=NOW - 10 * DAY)
    later_node, _ = tree.add_goal("Can Groq stream replies?")
    later = add(world, "Can Groq stream replies?", DONE, finding="Groq streams tokens as they come.", node=later_node)
    led.log_cycle("reflected", later, now=NOW - 60)              # thought over just now, so not the one she takes up
    reply = {"connection": "Groq's 30 a minute limit means replies should stream too.",
             "revised_lesson": "Stream every voice reply in small chunks.",
             "question": "Can Groq replies be streamed into Kokoro chunk by chunk?"}
    ex = ex_for(world, {"do": "reflect", "why": "to see what it means now"}, reply)
    r = ex.cycle(NOW)
    assert r["outcome"] == "reflected" and r["goal_id"] == old and r["chose"]["do"] == "reflect"
    prompt = ex.llm_json.prompts[1]
    assert "You found: It sends 120 ms chunks." in prompt and "- Can Groq stream replies? -> Groq streams tokens" in prompt
    texts = [c["outcome_text"] for c in tree.children(node)]
    assert reply["connection"] in texts and f"Revised the lesson: {reply['revised_lesson']}" in texts
    assert tree.get(node)["lesson"].startswith("Stream every voice reply in small chunks. (Updated")
    assert led.get(old)["lesson"] == reply["revised_lesson"]
    [new] = [g for g in led.goals((OPEN,)) if g["parent_id"] == old]
    assert new["question"] == reply["question"]
    assert ex.reflect(NOW + 60) is None                               # not again within the week


def test_nothing_to_add_writes_nothing_and_a_failed_call_is_not_a_thought(world):
    cfg, emb, tree, led = world
    node, _ = tree.add_goal("How does Kokoro stream audio?")
    add(world, "How does Kokoro stream audio?", DONE, finding="It sends 120 ms chunks.", node=node)
    assert ex_for(world).reflect(NOW)["outcome"] == "llm_failed" and tree.children(node) == []
    r = ex_for(world, {"connection": "", "revised_lesson": "", "question": ""}).reflect(NOW)
    assert r["outcome"] == "nothing_to_add" and tree.children(node) == [] and led.goals((OPEN,)) == []


def test_an_aspiration_nothing_was_done_for_in_a_day_comes_to_the_top(world):
    led = world[3]
    add(world, "Which local voice model sounds most natural?", OPEN, priority=1.2, aspiration="self")
    family = add(world, "Which NSE trading APIs are reliable?", DORMANT, priority=0.3, aspiration="family",
                 now=NOW - 2 * DAY)
    ex = ex_for(world)
    r = ex.cycle(NOW)
    assert r == {"outcome": "tended", "aspiration": "family", "goal_id": family,
                 "question": "Which NSE trading APIs are reliable?"}
    assert led.get(family)["status"] == OPEN and led.get(family)["priority"] > 1.2
    assert ex.tend_neglected(NOW + 60) is None                        # tended: not again the same day
