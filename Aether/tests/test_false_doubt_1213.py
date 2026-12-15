"""2026-12-13: she told Master he is an enterprise architect with 14 years behind him. That is in who she is told she
is, but the reply check saw only her memories, doubted it, and a chain went round in circles over where she got it.
Also: the page printed "Thinking over (3/8): null" for a chain with no finding."""
import json
import re
import shutil
import subprocess
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _told(monkeypatch, **kw):
    from core import s2_atlas
    from mind import service as mind_service, two_minds
    got = {}
    tm = types.SimpleNamespace(after_reply=lambda t, r, n, told, tr: got.update(told=told))
    monkeypatch.setattr(mind_service, "get_mind", lambda: types.SimpleNamespace(two_minds=tm))
    monkeypatch.setattr(two_minds, "two_minds_on", lambda: True)
    s2_atlas.System2Atlas._after_reply_two_minds("do you know who I am?", "You're Master, an enterprise architect "
                                                 "with fourteen years under your belt.", [],
                                                 [{"story": "A memory " * 400}], "t1", **kw)
    return got.get("told", "")


def test_the_reply_check_knows_who_she_and_master_are(monkeypatch):
    from core import s2_atlas
    told = _told(monkeypatch, history=[{"role": "user", "content": "morning"},
                                       {"role": "assistant", "content": "Morning!"},
                                       {"role": "user", "content": "do you know who I am?"}])
    assert "senior enterprise architect with 14 years" in told and s2_atlas.GROUNDING in told
    mem_at, who_at = told.index("Memories that came to mind"), told.index("Who Aether is and who Master is")
    assert mem_at < who_at < told.index("What Master said earlier")


def test_nothing_is_cut_when_every_part_of_the_check_is_full(monkeypatch):     # R21 still holds with her grounding
    from mind import two_minds
    history = [{"role": "user", "content": "x" * 400}, {"role": "user", "content": "y" * 400},
               {"role": "user", "content": "z" * 400}, {"role": "user", "content": "w" * 400},
               {"role": "user", "content": "do you know who I am?"}]
    told = _told(monkeypatch, history=history, tool_data={"_tool": "web_search", "output": "tool " * 1000},
                 bg_xml='<lookup status="finished">' + "b" * 3000 + "</lookup>")
    assert "What Master said earlier" in told and told.rstrip().endswith("w" * 240)
    assert len(told) <= two_minds.CHECK_CHARS


def test_no_memories_and_no_tool_output_still_means_no_check(monkeypatch):
    from core import s2_atlas
    from mind import service as mind_service, two_minds
    got = {}
    tm = types.SimpleNamespace(after_reply=lambda t, r, n, told, tr: got.update(told=told))
    monkeypatch.setattr(mind_service, "get_mind", lambda: types.SimpleNamespace(two_minds=tm))
    monkeypatch.setattr(two_minds, "two_minds_on", lambda: True)
    s2_atlas.System2Atlas._after_reply_two_minds("hi", "Hey.", [], [], "t1")
    assert got["told"] == ""


def test_her_reply_prompt_and_the_check_share_one_text():
    src = (ROOT / "core" / "s2_atlas.py").read_text(encoding="utf-8")
    assert src.count("senior enterprise architect with 14 years") == 1
    assert "identity = GROUNDING" in src


def test_going_back_over_a_reply_treats_who_she_is_as_what_she_had(monkeypatch):
    from core import s2_atlas
    from core.conscious_heartbeat import ConsciousHeartbeatEngine, ThoughtChain
    told = _told(monkeypatch)
    seed = {"conversation": True, "master_said": "do you know who I am?", "reply": "You're Master, an enterprise "
            "architect with fourteen years under your belt.", "memories": told, "evidence": "unsupported"}
    chain = ThoughtChain(None, None, kind="recheck_reply", topic_key="reply-t1",
                         topic="Going back over what I told Master: You're Master", seed=seed, total_steps=8)
    fake = types.SimpleNamespace(mind=types.SimpleNamespace(surface=lambda *a, **k: {}),
                                 _seed_text=lambda c: c.topic, _walk=lambda c: "")
    prompt = ConsciousHeartbeatEngine._prompt_v2(fake, chain)[0]
    came = re.search(r"<what_came_to_mind_then>(.*)</what_came_to_mind_then>", prompt, re.S).group(1)
    assert s2_atlas.GROUNDING in came
    assert "who you and Master are included, is what you had, not something to check" in prompt



def test_every_later_step_of_going_back_over_a_reply_keeps_the_reminder(monkeypatch):
    from core.conscious_heartbeat import ConsciousHeartbeatEngine, RECHECK_REPLY_HOLDS, RECHECK_WRONG, ThoughtChain
    seed = {"conversation": True, "master_said": "do you know who I am?", "reply": "You built me.",
            "memories": _told(monkeypatch)}
    chain = ThoughtChain(None, None, kind="recheck_reply", topic_key="reply-t1",
                         topic="Going back over what I told Master: You built me.", seed=seed, total_steps=8)
    chain.step = 2
    chain.history = [{"thought": "I said he built me."}, {"thought": "Nothing in my memories says when."}]
    fake = types.SimpleNamespace(mind=types.SimpleNamespace(surface=lambda *a, **k: {}),
                                 _seed_text=lambda c: c.topic, _walk=lambda c: "")
    prompt = ConsciousHeartbeatEngine._prompt_v2(fake, chain)[0]
    assert prompt.rstrip().endswith(RECHECK_WRONG) and RECHECK_REPLY_HOLDS in prompt
    other = ThoughtChain(None, None, kind="recheck", topic_key="k", topic="Re-checking: x",
                         seed={"concluded": "x"}, total_steps=8)
    other.step, other.history = 1, [{"thought": "x"}]
    assert RECHECK_REPLY_HOLDS not in ConsciousHeartbeatEngine._prompt_v2(fake, other)[0]

# ---- the page: a chain without a finding is shown by its topic -----------------------------------------------
NODE = shutil.which("node")
CHAIN = {"topic": "Going back over what I told Master: Of course I do", "finding": None, "step": 2,
         "total_steps": 8, "aspiration": "", "next_question": None}


def _run(fn_src: str, data: dict) -> dict:
    js = ("const DATA = %s;\nconst fetch = async () => ({json: async () => DATA});\nconst els = {};\n"
          "const document = {getElementById: id => (els[id] = els[id] || {textContent: '', title: '', innerHTML: ''})};\n"
          "const escapeHtml = s => String(s); const esc = escapeHtml;\n%s\n"
          "(async () => { await refreshNow(); console.log(JSON.stringify(els)); })();" % (json.dumps(data), fn_src))
    out = subprocess.run([NODE, "-e", js], capture_output=True, text=True, timeout=30)
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout)


def _fn(path: str, start: str, end: str) -> str:
    src = (ROOT / path).read_text(encoding="utf-8")
    i = src.index(start)
    return src[i:src.index(end, i) + len(end)]


@pytest.mark.skipif(NODE is None, reason="node is not installed here")
@pytest.mark.parametrize("done", [False, True])
def test_the_chat_page_shows_the_topic_never_null(done):
    fn = _fn("static/js/aether_client.js", "    async function refreshNow() {", "\n    }\n")
    els = _run(fn, {"chain": dict(CHAIN, is_completed=done), "resting": "a short rest"})
    html = els["nowThinking"]["innerHTML"]
    assert "null" not in html and "Going back over what I told Master" in html
    if not done:
        assert "null" not in els["neuralStatusText"]["title"]
        assert els["neuralStatusText"]["title"].startswith("Thinking over (3/8): Going back over")
        assert "what she found" not in html


@pytest.mark.skipif(NODE is None, reason="node is not installed here")
def test_the_chat_page_still_shows_a_finding_when_there_is_one():
    fn = _fn("static/js/aether_client.js", "    async function refreshNow() {", "\n    }\n")
    els = _run(fn, {"chain": dict(CHAIN, finding="Kokoro runs on CPU", is_completed=False)})
    assert "Thinking over what she found" in els["nowThinking"]["innerHTML"]
    assert els["neuralStatusText"]["title"].endswith("Kokoro runs on CPU")


@pytest.mark.skipif(NODE is None, reason="node is not installed here")
def test_the_mind_page_shows_the_topic_instead_of_throwing():
    fn = _fn("templates/mind.html", "async function refreshNow() {", "\n}\n")
    els = _run(fn, {"chain": dict(CHAIN, is_completed=False), "feeling": {"felt": []}})
    assert "Going back over what I told Master" in els["now"]["innerHTML"]
