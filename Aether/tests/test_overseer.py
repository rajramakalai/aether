"""The overseer (design doc 01): Jev judges her chains, memory connections and how long Master meant a preference.
No fallback: when Jev does not answer the verdict is unknown, and nothing (no feeling, no list change) follows from it."""
import sqlite3
import time

import numpy as np
import pytest

from core import call_log, overseer
from core import preferences as P
from core.preferences import PreferenceList


class Reply:
    def __init__(self, status=200, body=None, bad_json=False):
        self.status_code, self._body, self._bad, self.headers = status, body or {}, bad_json, {}

    def json(self):
        if self._bad:
            raise ValueError("not json")
        return self._body


def poster(reply=None, raises=None):
    sent = []

    def post(url, headers=None, json=None, timeout=None):
        sent.append({"url": url, "json": json, "timeout": timeout})
        if raises:
            raise raises
        return reply
    post.sent = sent
    return post


def chain_answer(choice, conf=0.8, **nouls):
    a = {k: {"type": "noul", "noul": v} for k, v in nouls.items()}
    a["verdict"] = {"type": "choice", "choice": choice, "confidence": conf,
                    "probabilities": {choice: conf}}
    return Reply(body={"answers": a, "usage": {"input_tokens": 1300, "output_tokens": 110}})


@pytest.fixture(autouse=True)
def a_key(monkeypatch):
    monkeypatch.setenv("TYPESAFE_API_KEY", "test-key")


def rows(db):
    c = sqlite3.connect(str(db))
    return c.execute("SELECT provider, model, role, pool, result, tokens_in, tokens_out, http_status FROM calls").fetchall()


def test_a_chain_verdict_comes_with_its_reason_and_is_logged_as_mental(calls_are_logged_to_a_test_log):
    post = poster(chain_answer("no_progress", 0.9, already_known=0.93, rests_on_source=0.8, repeats_itself=0.7))
    v = overseer.judge_chain("<answer>X</answer>", "<memory>m</memory>", ["X again.", "Still X."], ref="c1", post=post)
    assert v["verdict"] == "no_progress" and v["confidence"] == 0.9
    assert "already known 0.93" in v["reason"] and v["reason"].startswith("no progress")
    sent = post.sent[0]["json"]
    assert sent["model"] == "jev-latest" and "narrows_question" not in sent["questions"]
    assert "Thought 2: Still X." in sent["state"]["train_of_thought"]
    assert rows(calls_are_logged_to_a_test_log) == [("jev", "jev-latest", "overseer", "mental", "answered", 1300, 110, 200)]


@pytest.mark.parametrize("post", [poster(Reply(500)), poster(Reply(bad_json=True)), poster(raises=TimeoutError()),
                                  poster(Reply(body={"answers": {"verdict": {"choice": "maybe"}}}))])
def test_when_jev_fails_there_is_no_verdict(post, calls_are_logged_to_a_test_log):
    v = overseer.judge_chain("f", "m", ["a thought"], post=post)
    assert v["verdict"] == "unknown" and v["confidence"] is None and "no verdict" in v["reason"]
    assert len(rows(calls_are_logged_to_a_test_log)) == 1          # the failed call is still in the log


def test_without_a_key_nothing_is_sent_and_the_verdict_is_unknown(monkeypatch, calls_are_logged_to_a_test_log):
    monkeypatch.setenv("TYPESAFE_API_KEY", "")
    post = poster(chain_answer("progress"))
    assert overseer.judge_chain("f", "m", ["t"], post=post)["verdict"] == "unknown"
    assert post.sent == [] and not calls_are_logged_to_a_test_log.exists()


def test_an_empty_memory_means_cannot_tell_not_progress():
    v = overseer.judge_chain("f", "", ["something new"], post=poster(chain_answer("progress")))
    assert v["verdict"] == "cannot_tell" and v["jev_said"] == "progress"


def test_switched_off_it_sends_nothing(monkeypatch):
    import config
    monkeypatch.setattr(config, "OVERSEER", False)
    post = poster(chain_answer("progress"))
    assert overseer.judge_chain("f", "m", ["t"], post=post)["verdict"] == "unknown" and post.sent == []


def test_listeners_hear_every_verdict_and_a_broken_one_breaks_nothing():
    heard = []

    def good(kind, verdict, context):
        heard.append((kind, verdict["verdict"], context.get("ref")))

    def bad(*a):
        raise RuntimeError("boom")
    overseer.listen(bad)
    overseer.listen(good)
    try:
        overseer.judge_chain("f", "m", ["t"], ref="c9", post=poster(Reply(503)))
        overseer.judge_connection("a", "b", ref="pair", post=poster(chain_answer("connects")))
    finally:
        overseer.unlisten(bad)
        overseer.unlisten(good)
    assert heard == [("chain", "unknown", "c9"), ("connection", "connects", "pair")]


def test_a_memory_connection_is_judged_on_its_own_questions():
    post = poster(chain_answer("no_connection", 0.7, same_thing=0.9, real_link=0.2))
    v = overseer.judge_connection("Kokoro streams in chunks.", "Kokoro sends audio in pieces.", post=post)
    assert v["verdict"] == "no_connection" and "says the same thing 0.90" in v["reason"]
    assert set(post.sent[0]["json"]["questions"]) == set(overseer.CONNECTION_QUESTIONS)
    assert overseer.judge_connection("", "b", post=post)["verdict"] == "unknown"


def scope(choice):
    return Reply(body={"answers": {"scope": {"type": "choice", "choice": choice, "confidence": 0.8}}})


def make_prefs(tmp_path):
    return PreferenceList(tmp_path / "prefs.json", tmp_path / "log.jsonl")


def test_a_one_off_request_leaves_the_list_alone_when_the_overseer_says_so(tmp_path):
    prefs = make_prefs(tmp_path)
    prefs.add("Keep replies short", "lasting", "keep it short")
    judge = lambda said, kept, marks: overseer.judge_preference(said, kept, marks, post=poster(scope("this_answer_only")))
    reply, done = P.take_marks("Here is all of it. [[pref drop 1]]", "more detail on this one", True, prefs, judge=judge)
    assert reply == "Here is all of it." and [i["text"] for i in prefs.items()] == ["Keep replies short"]
    assert done[0]["ok"] is False and done[0]["overseer"]["verdict"] == "this_answer_only"
    assert prefs.log()[0]["op"] == "refused" and prefs.log()[0]["by"] == "overseer"


def test_a_real_change_stands_and_no_verdict_keeps_no_add(tmp_path):
    prefs = make_prefs(tmp_path)
    for answer, stands in ((scope("lasting"), True), (Reply(500), False)):
        judge = lambda said, kept, marks, a=answer: overseer.judge_preference(said, kept, marks, post=poster(a))
        _, done = P.take_marks("Okay. [[pref add lasting: Be brief]]", "be brief from now on", True, prefs, judge=judge)
        prefs.remove(1, "test") if done[0]["ok"] else None
        assert done[0]["ok"] is stands and done[0]["overseer"]["verdict"] in ("lasting", "unknown")


def test_the_heartbeat_records_the_verdict_and_an_unknown_one_changes_no_feeling(tmp_path):
    from tests.test_heartbeat_reflection import Bus, Mind, scripted
    from core.conscious_heartbeat import ConsciousHeartbeatEngine
    from core.thought_trace_store import ThoughtTraceStore
    from explorer.ledger import DONE, GoalLedger

    class Basin:
        chemicals = {"curious": 0.5}
        impulses = []

        def step_time(self):
            pass

        def inject_impulse(self, impulse, weight=1.0):
            self.impulses.append(impulse)

    led = GoalLedger(str(tmp_path / "explorer.db"), "test")
    gid, _ = led.add("Can Kokoro stream?", np.ones(4, dtype=np.float32) / 2, 0.6, why="release notes")
    led.close(gid, DONE, finding="Kokoro 1.2 streams audio in 120 ms chunks.", lesson="Turn streaming on.")
    judged = []

    def judge(finding, memories, thoughts, ref=""):
        judged.append((finding, memories, thoughts))
        return {"verdict": "unknown", "reason": "Jev gave no verdict: HTTP 503"}
    results = {}
    for name, j in (("with", judge), ("without", lambda *a, **k: {"verdict": "progress", "reason": "progress"})):
        mind = Mind()
        mind.basin = Basin()
        mind.basin.impulses = []
        store = ThoughtTraceStore(tmp_path / f"{name}.db")
        hb = ConsciousHeartbeatEngine(Bus(), ledger=led, mind=mind, llm=scripted("A thought."), clock=time.time,
                                      trace_store=store, judge=j)
        hb.tick()
        results[name] = (mind.basin.impulses, hb.active_chain.history[0]["overseer"]["verdict"])
    assert "Kokoro 1.2 streams" in judged[0][0] and "Kokoro last week" in judged[0][1]
    assert judged[0][2] == ["A thought."]
    assert results["with"][1] == "unknown" and results["without"][1] == "progress"
    assert results["with"][0] == results["without"][0]                 # the verdict moves no feeling yet (doc 02)
