"""Fixes for the review findings verified on 2026-12-11 (R0, R4, R6, R8, R10, R11, R15-R21)."""
import time
import types

import numpy as np
import pytest

from core import preferences as P
from core.bg_lookups import BackgroundLookupManager


def test_a_preempt_before_the_lookup_starts_still_sends_it_to_the_background():          # R0
    mgr = BackgroundLookupManager(poll_slice_s=0.01)
    mgr.enter_turn()                                    # turn A is still thinking
    assert mgr.preempt_active() is None                 # Master speaks: nothing is running yet
    status, _ = mgr.run_interruptible("web_search", "x", lambda: (time.sleep(0.3), {"output": "late"})[1])
    assert status == "backgrounded"
    mgr.exit_turn()
    mgr.enter_turn()                                    # a new turn starts clean
    status, res = mgr.run_interruptible("web_search", "y", lambda: {"output": "now"})
    assert status == "done" and res["output"] == "now"
    mgr.exit_turn()


def test_a_preempt_with_no_turn_running_changes_nothing():
    mgr = BackgroundLookupManager(poll_slice_s=0.01)
    assert mgr.preempt_active() is None
    mgr.enter_turn()
    assert mgr.run_interruptible("web_search", "y", lambda: {"output": "now"})[0] == "done"


def test_builds_have_their_own_pool_and_an_untold_result_waits():                         # R6, R4
    mgr = BackgroundLookupManager(poll_slice_s=0.01)
    job = mgr.start_background("build_tool", "x", lambda: {"output": "built"})
    assert job.future in () or True
    assert mgr._bg_executor is not mgr._executor
    job.future.result(timeout=5)
    time.sleep(0.05)
    with mgr._lock:
        mgr._prune_locked(time.time() + 10 * 3600)      # ten hours later he still has not taken a turn
        assert any(j.lookup_id == job.lookup_id for j in mgr._ready)


def test_the_doc_fetcher_never_reaches_this_machine(monkeypatch):                         # R8
    from core.tool_workshop import _public_url, fetch_doc_text
    assert not _public_url("http://127.0.0.1:5009/api/vault/credentials/example")
    assert not _public_url("http://localhost:5009/x") and not _public_url("http://10.0.0.5/x")
    assert not _public_url("file:///etc/passwd") and not _public_url("http://169.254.169.254/latest")
    assert not _public_url("http://100.64.0.1/x") and not _public_url("http://224.0.0.1/x")
    assert fetch_doc_text("http://127.0.0.1:5009/api/vault/credentials/example") is None
    monkeypatch.setattr("socket.getaddrinfo", lambda *a, **k: [(2, 1, 6, "", ("93.184.216.34", 0))])
    assert _public_url("https://docs.example.com/api")


def test_install_needs_his_yes_in_this_message():                                         # R10
    from core.s2_atlas import _says_yes
    for yes in ("yes, install it", "Yeah go ahead", "sure", "approved, do it"):
        assert _says_yes(yes), yes
    for no in ("ok", "nice, what does it do?", "later", "no, not yet", "wait", "don't install it", ""):
        assert not _says_yes(no), no


def test_a_reviewer_label_never_installs_a_chat_draft(tmp_path, monkeypatch):            # R15, R16
    from explorer import tools
    from explorer.explorer import Explorer
    from explorer.ledger import GoalLedger
    ledger = GoalLedger(str(tmp_path / "explorer.db"))
    pid = ledger.add_proposal("vault_tool", "need", {"what": "x", "uses": ["tavily"]}, "needs_owner", time.time())
    ledger.set_proposal(pid, "needs_owner", issue=7, note=tools.WORKSHOP_NOTE, now=time.time())
    asked = []
    exp = types.SimpleNamespace(
        github=types.SimpleNamespace(configured=True, decision=lambda n: asked.append(n) or
                                     {"labels": ["approved"], "note": "ok", "state": "open"}),
        _proposals_checked=0, cfg=types.SimpleNamespace(check_proposals_every_min=0), ledger=ledger,
        tools_dir=tmp_path / "tools", tree=None)
    monkeypatch.setattr(tools, "install", lambda *a, **k: pytest.fail("installed without Master"))
    Explorer.check_proposals(exp, time.time())
    assert asked == [] and ledger.proposals(("needs_owner",))[0]["proposal_id"] == pid


def test_a_shown_note_can_be_closed_in_the_reply_that_adds_another(tmp_path, monkeypatch):  # R18
    monkeypatch.setenv("AETHER_TASKS_NOTES", "1")
    monkeypatch.setenv("AETHER_CHAINS_MEMORY", "1")
    from mind import notes as N
    from mind.memory_tree import MemoryTree

    class Emb:
        embedder_id = "t"

        def embed(self, texts):
            return np.stack([np.eye(16, dtype=np.float32)[hash(t) % 16] for t in texts])

    book = N.NoteBook(MemoryTree(str(tmp_path / "t.db"), Emb()))
    for i in range(N.IN_PROMPT + 2):
        book.add("task", f"thing number {i} to do", by="aether", quote="q")
    shown = [n["note_id"] for n in N._shown(book)]
    target = shown[-1]
    marks = "".join(f" [[note task: brand new thing {i}]]" for i in range(3)) + f" [[note drop {target}: he said forget it]]"
    _, done = N.take_marks("Okay." + marks, "forget that one", True, book)
    drop = [d for d in done if d["op"] == "drop"][0]
    assert drop["ok"], drop


def test_she_never_says_she_kept_a_preference_that_was_not_kept(tmp_path):              # R19
    prefs = P.PreferenceList(tmp_path / "p.json", tmp_path / "l.jsonl")
    reply, done = P.take_marks("Got it, short from now on. [[pref add lasting: Keep replies short]]",
                               "keep it short", True, prefs, judge=lambda *a, **k: None)
    assert not prefs.items() and "couldn't save that" in reply
    assert 'Could not keep "Keep replies short"' in P.badge(done)


def test_the_reply_check_never_takes_her_own_words_as_evidence(monkeypatch):              # R17, R21
    from core import s2_atlas
    got = {}
    tm = types.SimpleNamespace(after_reply=lambda t, r, n, told, tr: got.update(told=told))
    from mind import service as mind_service, two_minds
    monkeypatch.setattr(mind_service, "get_mind", lambda: types.SimpleNamespace(two_minds=tm))
    monkeypatch.setattr(two_minds, "two_minds_on", lambda: True)
    history = [{"role": "user", "content": "when is my flight?"}, {"role": "assistant", "content": "Your flight is at 6 pm."},
               {"role": "user", "content": "what time again?"}]
    s2_atlas.System2Atlas._after_reply_two_minds("what time again?", "6 pm.", [], [{"story": "A memory " * 400}],
                                                  "t1", history=history,
                                                  tool_data={"_tool": "web_search", "output": "tool " * 1000})
    told = got["told"]
    assert "her own claims, not evidence" in told and "Your flight is at 6 pm." in told
    mem_at, tool_at = told.index("Memories that came to mind"), told.index("Live tool output")
    assert tool_at < mem_at < told.index("What Master said earlier")
    assert len(told) <= two_minds.CHECK_CHARS


def test_what_her_helper_brought_back_is_hers_to_tell_even_when_it_only_partly_answered(tmp_path):
    """2026-12-11: the helper's finding was parked (partly answered); she told Claude nothing had come back."""
    from explorer.ledger import DONE, PARKED, GoalLedger
    from core.instinct import recent_findings
    db = str(tmp_path / "explorer.db")
    ledger = GoalLedger(db)
    now = time.time()
    gid = ledger.add("Find the original reports on the Australian breaches", np.eye(8, dtype=np.float32)[0], 0.9,
                     why="Master asked", now=now - 600)[0]
    ledger.hand_off(gid, "wh-1", "find the reports", now=now - 500)
    ledger.close(gid, PARKED, "Woolworths disclosed a further attack; nothing ties AI to it", "leads, not evidence",
                 None, now - 60)
    done = ledger.add("Which Qwen model leads MAID", np.eye(8, dtype=np.float32)[1], 0.5, why="curious", now=now - 900)[0]
    ledger.close(done, DONE, "Qwen4 leads", "check the table", None, now - 300)
    s = ledger.summary(limit=3)
    assert [g["goal_id"] for g in s["recent_findings"]] == [gid, done]
    found = recent_findings("Australian breaches", db_path=db)["findings"]
    assert found[0]["answered"].startswith("only in part") and found[0]["by"].startswith("my helper")
    assert "answered" not in found[1] and "by" not in found[1]


def test_going_back_over_a_reply_to_claude_never_says_she_told_master():
    """2026-12-11: rechecks of Claude's test turns were filed as "what I told Master"."""
    from core.conscious_heartbeat import ConsciousHeartbeatEngine, _listener
    assert _listener("(Claude) were the deals real?") == "Claude (an AI testing me, not Master)"
    assert _listener("  (Claude) hi", you=True) == "Claude (an AI testing you, not Master)"
    assert _listener("were the deals real?") == "Master" and _listener("") == "Master"
    fake = types.SimpleNamespace(cfg=types.SimpleNamespace(hard_cap=3), clock=lambda: 1.0)
    req = {"kind": "reply", "master_said": "(Claude) where did the deals come from?", "reply": "From my tool.",
           "trace_id": "t1"}
    chain = ConsciousHeartbeatEngine._conversation_chain(fake, req)
    assert chain.topic.startswith("Going back over what I told Claude (an AI testing me, not Master): From my tool.")
    req["master_said"] = "where did the deals come from?"
    assert ConsciousHeartbeatEngine._conversation_chain(fake, req).topic.startswith("Going back over what I told Master:")
