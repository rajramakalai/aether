"""Handing a question she cannot read her way to over to a Society worker, and settling it from what its tools returned."""
import sys
from pathlib import Path

AETHER_DIR = Path(__file__).resolve().parent.parent
if str(AETHER_DIR) not in sys.path:
    sys.path.insert(0, str(AETHER_DIR))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from explorer.explorer import Explorer
from explorer.ledger import DONE, OPEN, PARKED, WAITING
from explorer.society import SocietyError
from test_explorer import KOKORO, NOW, ScriptedLLM, answer, world  # noqa: F401  (fixture)

HOUR = 3600.0
TRY = "Time Kokoro's first audio chunk with streaming on and off in a sandbox; report both times."


class FakeSociety:
    def __init__(self, status="RUNNING", fail_submit=None):
        self.briefs, self.status, self.fail_submit = [], status, fail_submit
        self.task = {"status": status, "answer": "", "evidence": [], "verified": False, "error": ""}

    def submit(self, brief):
        if self.fail_submit:
            raise SocietyError(self.fail_submit)
        self.briefs.append(brief)
        return "worker-1"

    def get(self, task_id):
        return dict(self.task)


def unanswered_with_task():
    return {**answer("How much does Kokoro streaming cut the first word?", finding="It streams, no timings given.",
                     answered=False), "try_it": TRY}


def explorer(world, llm, society):
    cfg, emb, tree, led = world
    return Explorer(cfg, emb, tree, led, llm_json=llm, sources=[lambda c: [KOKORO]], clock=lambda: NOW,
                    fetch=lambda u, c: "", society=society)


def test_without_a_society_she_is_never_asked_for_a_task(world):
    llm = ScriptedLLM(answer("Can Kokoro stream?"))
    explorer(world, llm, None).cycle(NOW)
    assert "try_it" not in llm.prompts[0]


def test_a_question_reading_cannot_answer_is_handed_to_a_worker_and_waits(world):
    society = FakeSociety()
    llm = ScriptedLLM(unanswered_with_task())
    r = explorer(world, llm, society).cycle(NOW)
    led = world[3]
    assert '"try_it"' in llm.prompts[0]
    assert r["outcome"] == "handed_off" and society.briefs[0].startswith(TRY)
    goal = led.get(r["goal_id"])
    assert goal["status"] == WAITING and goal["task_id"] == "worker-1"
    assert led.summary()["waiting"][0]["question"] == "How much does Kokoro streaming cut the first word?"


def test_when_the_vm_refuses_the_question_is_settled_as_usual(world):
    r = explorer(world, ScriptedLLM(unanswered_with_task()), FakeSociety(fail_submit="HTTP 429 daily limit")).cycle(NOW)
    assert r["outcome"] == "dead_end" and world[3].get(r["goal_id"])["status"] == PARKED


def test_a_finished_task_is_settled_from_its_tool_outputs(world):
    society = FakeSociety()
    ex = explorer(world, ScriptedLLM(unanswered_with_task()), society)
    gid = ex.cycle(NOW)["goal_id"]
    society.task = {"status": "DONE", "answer": "Streaming cuts it to 0.12 s.", "verified": True, "error": "",
                    "evidence": [{"tool": "e2b_sandbox_run", "ok": True, "output": "on 0.12 s / off 0.61 s", "error": ""}]}
    ex.llm_json = llm = ScriptedLLM(answer("ignored", finding="Streaming brought the first chunk from 0.61 s to 0.12 s.",
                                           lesson="Turn Kokoro streaming on for voice replies."))
    r = ex.cycle(NOW + HOUR)
    assert "on 0.12 s / off 0.61 s" in llm.prompts[0] and "not evidence" in llm.prompts[0]
    assert "none of your code" in llm.prompts[0] and "says nothing about your code" in llm.prompts[0]
    assert r["outcome"] == "finding" and r["task_id"] == "worker-1"
    led, tree = world[3], world[2]
    assert led.get(gid)["status"] == DONE
    node = tree.get(r["memory_node_id"])
    assert node["text"] == "How much does Kokoro streaming cut the first word?"
    assert "0.12 s" in node["lesson"]


def test_an_answer_no_tool_backs_is_not_a_finding(world):
    society = FakeSociety()
    ex = explorer(world, ScriptedLLM(unanswered_with_task()), society)
    gid = ex.cycle(NOW)["goal_id"]
    society.task = {"status": "DONE", "answer": "It is definitely 0.1 s.", "verified": False, "error": "", "evidence": []}
    ex.llm_json = ScriptedLLM(answer("ignored", finding="0.1 s", answered=True))
    r = ex.cycle(NOW + HOUR)
    assert r["outcome"] == "dead_end" and world[3].get(gid)["status"] == PARKED


def test_a_failed_or_silent_task_gives_the_question_back(world):
    society = FakeSociety()
    ex = explorer(world, ScriptedLLM(unanswered_with_task()), society)
    gid = ex.cycle(NOW)["goal_id"]
    assert ex.collect_handoffs(NOW + HOUR) is None                  # still running: nothing to do yet
    r = ex.collect_handoffs(NOW + 13 * HOUR)                        # past the timeout
    assert r["outcome"] == "handoff_failed"
    goal = world[3].get(gid)
    assert goal["status"] == OPEN and goal["attempts"] == 1
    assert world[3].track_record() == {"helper": {"tries": 1, "answered": 0}}


def test_she_can_choose_a_helper_for_an_open_question_and_its_answer_settles_that_try(world):
    cfg, emb, tree, led = world
    q = "How much does Kokoro streaming cut the first word?"
    gid, _ = led.add(q, emb.embed([q])[0], 0.5, now=NOW)
    led.mark_seen([KOKORO], NOW)
    society = FakeSociety()
    ex = explorer(world, ScriptedLLM({"how": "helper", "with": TRY, "why": "it has to be timed"}), society)
    r = ex.cycle(NOW)
    assert "- helper: hand this to my workhorse" in ex.llm_json.prompts[0]
    assert r["outcome"] == "handed_off" and r["how"]["how"] == "helper" and society.briefs[0].startswith(TRY)
    assert led.get(gid)["status"] == WAITING and led.track_record() == {}          # not settled while it runs
    society.task = {"status": "DONE", "answer": "", "verified": True, "error": "",
                    "evidence": [{"tool": "e2b_sandbox_run", "ok": True, "output": "on 0.12 s / off 0.61 s", "error": ""}]}
    ex.llm_json = ScriptedLLM(answer("ignored", finding="Streaming cut it from 0.61 s to 0.12 s."))
    ex.cycle(NOW + HOUR)
    assert led.track_record() == {"helper": {"tries": 1, "answered": 1}}


def test_a_question_her_own_code_could_not_answer_is_never_handed_to_a_helper(world, tmp_path):
    from dataclasses import replace
    cfg, emb, tree, led = world
    q = "How exactly is the mass value used in the decay calculation?"
    gid, _ = led.add(q, emb.embed([q])[0], 0.5, now=NOW)
    led.mark_seen([KOKORO], NOW)
    society = FakeSociety()
    (tmp_path / "me").mkdir()
    (tmp_path / "me" / "tree.py").write_text("def add_goal(text, mass=1.0):\n    pass\n")
    ex = explorer(world, ScriptedLLM({"how": "own_code", "with": "mass decay", "why": "it is about me"},
                                     {**answer(q, finding="Mass is stored, decay not shown.", answered=False),
                                      "try_it": "grep the repository for decay"}), society)
    ex.cfg = replace(ex.cfg, code_root=str(tmp_path / "me"), attempts_before_parking=3)
    r = ex.cycle(NOW)
    assert r["outcome"] == "dead_end" and society.briefs == []          # the offered helper task is not taken
    ex.llm_json = ScriptedLLM({"how": "helper", "with": "grep it", "why": "maybe"})
    r = ex.cycle(NOW + HOUR)
    assert "- helper:" not in ex.llm_json.prompts[0]                    # nor offered as a way for this question
    assert r["outcome"] == "left_for_later" and society.briefs == []    # and not taken if named anyway
