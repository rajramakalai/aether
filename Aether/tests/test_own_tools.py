"""She writes her own tools: each is tried in a sandbox on her own queries, proposed as a GitHub issue, and an approved
one becomes a way of finding things out. Nothing she writes runs outside a sandbox, and no key is written down."""
import json

import pytest

from explorer import self_knowledge, tools
from explorer.explorer import Explorer
from test_explorer import NOW, ScriptedLLM, answer, world  # noqa: F401  (world is a fixture)

CODE = '''"""Today's headlines about a topic."""
USES = ["tavily"]
DOMAINS = ["api.tavily.com"]

def run(query: str, keys: dict) -> str:
    return "headlines about " + query
'''


def draft(name="todays_news", code=CODE, uses=("tavily",), tests=("Indian markets today",)):
    return {"name": name, "what": "today's headlines about a topic", "uses": list(uses), "domains": ["api.tavily.com"],
            "runs_per_day": 10, "cost": "one Tavily credit a run", "tests": list(tests), "code": code}


class FakeGitHub:
    configured = True

    def __init__(self, decisions=None):
        self.opened, self.decisions = [], decisions or {}

    def open_issue(self, title, body, labels):
        self.opened.append({"title": title, "body": body, "labels": labels})
        return 7

    def decision(self, number):
        return self.decisions.get(number, {"labels": ["proposal"], "state": "open", "note": ""})


@pytest.fixture()
def her(world, tmp_path, monkeypatch):
    monkeypatch.setattr(self_knowledge, "vault_slugs", lambda: ["apify", "tavily"])

    def make(*answers, runs=None, github=None):
        cfg, emb, tree, led = world
        ex = Explorer(cfg, emb, tree, led, llm_json=ScriptedLLM(*answers), sources=[lambda c: []], clock=lambda: NOW)
        ex.github, ex.tools_dir = github or FakeGitHub(), tmp_path / "tools"
        ex.ran, ex.packages = [], []

        def run_tool(code, query, uses, packages=None):
            ex.ran.append((query, uses))
            ex.packages.append(packages or [])
            return (runs or {}).get(query, (True, f"headlines about {query}"))
        ex.run_tool = run_tool
        return ex
    return make


def test_a_tool_that_works_in_the_sandbox_is_proposed_as_an_issue(her, world):
    ex = her(draft())
    r = ex.build("to know what is happening in the world today", NOW)
    assert r["outcome"] == "proposed" and r["issue"] == 7
    assert ex.ran == [("Indian markets today", ["tavily"])]
    issue = ex.github.opened[0]
    assert issue["labels"] == ["proposal"] and issue["title"].startswith("Tool: todays_news")
    body = issue["body"]
    assert "to know what is happening in the world today" in body and "def run(query: str, keys: dict)" in body
    assert "### worked: `Indian markets today`" in body and "headlines about Indian markets today" in body
    meta = json.loads(body.split("<!-- aether-proposal ")[1].split(" -->")[0])
    assert meta == {"name": "todays_news", "uses": ["tavily"], "domains": ["api.tavily.com"], "runs_per_day": 10}
    [p] = world[3].proposals(("proposed",))
    assert p["issue"] == 7 and world[2].get(p["spec"]["memory_node_id"])


def test_what_failed_is_shown_to_her_and_she_gets_one_more_go(her):
    ex = her(draft(tests=["bad"]), draft(tests=["good"]), runs={"bad": (False, "KeyError: 'api_token'")})
    r = ex.build("today's news", NOW)
    assert "KeyError: 'api_token'" in ex.llm_json.prompts[1] and r["outcome"] == "proposed"


def test_a_tool_that_never_works_is_not_proposed(her, world):
    ex = her(draft(tests=["bad"]), draft(tests=["bad"]), runs={"bad": (False, "ConnectionError")})
    r = ex.build("today's news", NOW)
    assert r["outcome"] == "build_failed" and ex.github.opened == []
    assert world[3].proposals(("failed",))[0]["note"] == "no test worked"


def test_a_tool_naming_a_service_the_vault_does_not_hold_is_never_run(her):
    ex = her(draft(uses=["openai"]), draft(uses=["openai"]))
    r = ex.build("today's news", NOW)
    assert r["outcome"] == "build_failed" and "the vault does not hold" in r["why"] and ex.ran == []


def test_an_approved_tool_becomes_a_way_of_finding_things_out(her, world):
    cfg, emb, tree, led = world
    gh = FakeGitHub({7: {"labels": ["proposal", "approved"], "state": "open", "note": "Approved: read-only, in budget."}})
    ex = her(draft(), github=gh)
    ex.build("today's news", NOW)
    r = ex.check_proposals(NOW + 3600)
    assert r["outcome"] == "tool_installed" and (ex.tools_dir / "todays_news.py").read_text() == CODE
    assert ex.ways(NOW)["tool:todays_news"] == "my own tool: today's headlines about a topic; give exactly what that takes"
    q = "What moved the Nifty today?"
    led.add(q, emb.embed([q])[0], 1.0, now=NOW)
    ex.llm_json = ScriptedLLM({"how": "tool:todays_news", "with": "Nifty today", "why": "my tool reads the news"},
                              answer(q, finding="Banks pulled it down."))
    out = ex.cycle(NOW + 3700)
    assert ex.ran[-1] == ("Nifty today", ["tavily"]) and "headlines about Nifty today" in ex.llm_json.prompts[1]
    assert out["outcome"] == "finding" and led.tries_of(out["goal_id"])[0]["method"] == "tool:todays_news"


def test_a_rejected_tool_is_a_lesson_and_is_not_installed(her, world):
    gh = FakeGitHub({7: {"labels": ["proposal", "rejected"], "state": "closed", "note": "It sends the key to a "
                                                                                        "second host."}})
    ex = her(draft(), github=gh)
    ex.build("today's news", NOW)
    r = ex.check_proposals(NOW + 3600)
    assert r["outcome"] == "proposal_rejected" and not (ex.tools_dir / "todays_news.py").exists()
    node = world[3].proposals(("rejected",))[0]["spec"]["memory_node_id"]
    assert any("sends the key to a second host" in (c["lesson"] or "") for c in world[2].children(node))


def test_she_builds_only_as_many_as_a_day_allows(her, world, monkeypatch):
    from dataclasses import replace
    from explorer import config
    monkeypatch.setattr(config, "CAPS_OFF_THROUGH", "2000-01-01")      # the owner's testing days are over
    ex = her(draft(), draft(name="second_tool"))
    ex.cfg = replace(ex.cfg, builds_per_day=1)
    ex.build("today's news", NOW)
    assert ex.build("another", NOW + 60)["outcome"] == "build_skipped"


def test_keys_are_scrubbed_and_the_program_calls_run_once():
    keys = {"tavily": {"api_token": "tvly-SECRET123", "secondary_secret": "", "base_url": ""}}
    assert tools.scrub("got tvly-SECRET123 back", keys) == "got [key] back"
    prog = tools.program(CODE, 'it\'s "quoted"', keys)
    ns = {}
    import contextlib
    import io
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec(prog, ns)                                  # noqa: S102  (the test's own tool, as the sandbox runs it)
    assert buf.getvalue().strip() == 'headlines about it\'s "quoted"'


def test_in_free_time_she_can_choose_to_build_a_tool(her, world):
    cfg, emb, tree, led = world
    q = "What does decay do to charge_floor?"
    gid, _ = led.add(q, emb.embed([q])[0], 2.4, now=NOW)
    for k in range(8):
        led.log_cycle("dead_end", gid, now=NOW - 600 + k)
    ex = her({"do": "build", "need": "to read what is happening in the world today", "why": "I only read AI news"},
             draft())
    r = ex.cycle(NOW)
    assert "or build a tool of your own" in ex.llm_json.prompts[0] and '"build"' in ex.llm_json.prompts[0]
    assert r["outcome"] == "proposed" and r["chose"]["do"] == "build"
    assert "Tools you proposed, waiting on a decision:\n- todays_news (issue #7)" in ex._tools_state(NOW)


# ---- Master's order (2026-11-23): she builds and adopts tools on her own, and leaves her own code alone ---------
FREE = '''"""Readable text of a web page."""
USES = []
DOMAINS = ["*"]
PACKAGES = ["trafilatura"]

def run(query: str, keys: dict) -> str:
    return "text of " + query
'''


def keyless(name="page_text", tests=("https://example.com",), packages=("trafilatura",)):
    return {"name": name, "what": "the readable text of a web page", "uses": [], "domains": ["*"],
            "packages": list(packages), "runs_per_day": 10, "cost": "nothing", "tests": list(tests), "code": FREE}


def test_a_keyless_tool_that_works_is_hers_at_once_and_recorded(her, world):
    ex = her(keyless())
    r = ex.build("to read any page in full", NOW)
    assert r["outcome"] == "tool_built" and r["issue"] == 7
    assert ex.packages == [["trafilatura"]]                          # its packages go into the sandbox
    issue = ex.github.opened[0]
    assert issue["labels"] == ["proposal", "installed"] and "Label this issue `rejected`" in issue["body"]
    assert "open-source packages installed in its sandbox: trafilatura" in issue["body"]
    assert json.loads((ex.tools_dir / "page_text.json").read_text())["packages"] == ["trafilatura"]
    assert "tool:page_text" in ex.ways(NOW)
    [p] = world[3].proposals(("installed",))
    assert p["spec"]["autonomous"] and world[2].get(p["spec"]["memory_node_id"])


def test_a_keyless_tool_is_hers_even_without_a_proposals_repo(her):
    class NoRepo(FakeGitHub):
        configured = False
    ex = her(keyless(), github=NoRepo())
    r = ex.build("to read any page in full", NOW)
    assert r["outcome"] == "tool_built" and r["issue"] is None and (ex.tools_dir / "page_text.py").exists()


def test_a_tool_that_uses_a_key_still_waits_for_review(her):
    class NoRepo(FakeGitHub):
        configured = False
    ex = her(draft(), github=NoRepo())
    r = ex.build("today's news", NOW)
    assert r["outcome"] == "build_held" and not (ex.tools_dir / "todays_news.py").exists()


def test_labelling_her_installed_tool_rejected_takes_it_away(her, world):
    gh = FakeGitHub()
    ex = her(keyless(), github=gh)
    ex.build("to read any page in full", NOW)
    gh.decisions[7] = {"labels": ["proposal", "installed", "rejected"], "state": "open", "note": "It reads any host."}
    r = ex.check_proposals(NOW + 3600)
    assert r["outcome"] == "tool_taken_away" and not (ex.tools_dir / "page_text.py").exists()
    assert "tool:page_text" not in ex.ways(NOW + 3600)


def test_a_package_that_is_not_pypi_or_github_is_refused():
    assert "not a PyPI name" in tools.check_draft(keyless(packages=["https://evil.example/x.tar.gz"]), [])
    assert tools.check_draft(keyless(packages=["git+https://github.com/adbar/trafilatura"]), []) is None
    prog = tools.program(FREE, "q", {}, ["trafilatura"])
    assert prog.startswith("import subprocess") and "'install', '-q', *[\"trafilatura\"]" in prog


def test_her_workshop_comes_round_and_she_builds(her, world, monkeypatch):
    from explorer import config
    monkeypatch.setattr(config, "CAPS_OFF_THROUGH", "2000-01-01")      # the owner's testing days are over
    from dataclasses import replace
    ex = her({"build": True, "need": "to read any page in full", "software": "trafilatura", "why": "I keep "
              "getting only snippets"}, keyless())
    ex.cfg = replace(ex.cfg, build_every_h=6.0)
    r = ex.cycle(NOW)
    assert r["outcome"] == "tool_built" and r["workshop"]["software"] == "trafilatura"
    workshop = ex.llm_json.prompts[0]
    assert "This is your workshop" in workshop and "Build your own tools" in workshop
    assert "putting trafilatura to work" in ex.llm_json.prompts[1]
    assert not ex.workshop_due(NOW + 3600) and ex.workshop_due(NOW + 6 * 3600 + 1)   # every 6 h, 3 builds a day
    ex.cfg = replace(ex.cfg, builds_per_day=1)
    assert not ex.workshop_due(NOW + 6 * 3600 + 1)                                    # the day's builds are made


# ---- 2026-12-07: her tools answered 0 of ~144 uses; they are judged, retired, and shown to Master -------------
def judge(*answers):
    return ScriptedLLM(*answers)


LOCAL_OK = {"needs_local_files": False, "why": "it fetches the page"}


def test_a_tool_that_answered_nothing_in_use_is_retired_and_not_built_again(her, world):
    cfg, emb, tree, led = world
    ex = her(keyless())
    ex.build("to read any page in full", NOW)
    q = "What is in the page?"
    gid, _ = led.add(q, emb.embed([q])[0], 1.0, now=NOW)
    for k in range(9):
        led.settle_try(led.record_try(gid, "tool:page_text", "https://a.org", NOW + k), False)
    assert ex.retire_failing(NOW + 60) is None                       # nine uses: not yet
    led.settle_try(led.record_try(gid, "tool:page_text", "https://a.org", NOW + 10), False)
    out = ex.cycle(NOW + 3600)
    assert out["outcome"] == "tool_retired" and out["uses"] == 10
    assert not (ex.tools_dir / "page_text.py").exists() and "tool:page_text" not in ex.ways(NOW + 3600)
    [p] = led.proposals(("retired",))
    assert p["name"] == "page_text" and "answered none of its 10 uses" in p["note"]
    assert any("building it again would not help" in (c["lesson"] or "") for c in tree.children(p["spec"]["memory_node_id"]))
    assert "retired because they answered nothing in use" in ex._tools_state(NOW + 3600)
    ex.llm_json, ex.ran = ScriptedLLM(keyless(), keyless()), []
    r = ex.build("to read any page in full", NOW + 3 * 86400)
    assert r["outcome"] == "build_failed" and "was retired" in r["why"] and ex.ran == []


def test_building_a_tool_again_does_not_wipe_its_record(her, world):
    cfg, emb, tree, led = world
    q = "What is in the page?"
    gid, _ = led.add(q, emb.embed([q])[0], 1.0, now=NOW)
    for k in range(10):                                              # the earlier build of the same name
        led.settle_try(led.record_try(gid, "tool:page_text", "https://a.org", NOW - 5000 + k), False)
    ex = her(keyless())
    ex.build("to read any page in full", NOW)
    assert ex.retire_failing(NOW + 60)["outcome"] == "tool_retired"


def test_a_tool_that_answered_once_is_kept(her, world):
    cfg, emb, tree, led = world
    ex = her(keyless())
    ex.build("to read any page in full", NOW)
    q = "What is in the page?"
    gid, _ = led.add(q, emb.embed([q])[0], 1.0, now=NOW)
    for k in range(12):
        led.settle_try(led.record_try(gid, "tool:page_text", "https://a.org", NOW + k), k == 5)
    assert ex.retire_failing(NOW + 60) is None and (ex.tools_dir / "page_text.py").exists()


def test_a_test_run_judged_of_no_use_does_not_count_as_worked(her, world):
    ex = her(keyless(tests=["path/to/x"]), keyless(tests=["https://docs.python.org/3/library/ast.html"]),
             runs={"path/to/x": (True, "0 files found")})
    ex.judge_json = judge(LOCAL_OK, {"useful": False, "why": "it found nothing for a placeholder path"},
                          LOCAL_OK, {"useful": True, "why": "the page's own text"})
    r = ex.build("to read any page in full", NOW)
    assert "(ran, but it is of no use: it found nothing for a placeholder path)" in ex.llm_json.prompts[1]
    assert r["outcome"] == "tool_built"
    assert "0 files found" in ex.judge_json.prompts[1] and "What it was given: path/to/x" in ex.judge_json.prompts[1]


def test_a_test_no_model_could_judge_does_not_count(her, world):
    ex = her(keyless(), keyless())
    ex.judge_json = judge(LOCAL_OK, None, LOCAL_OK, None)
    r = ex.build("to read any page in full", NOW)
    assert r["outcome"] == "build_failed" and world[3].proposals(("failed",))[0]["note"] == "no test worked"
    assert not (ex.tools_dir / "page_text.py").exists()


def test_a_tool_that_reads_files_the_sandbox_lacks_is_never_run(her, world):
    ex = her(keyless(name="code_reader"), keyless(name="code_reader"))
    walks = {"needs_local_files": True, "why": "it walks a local codebase directory"}
    ex.judge_json = judge(walks, walks)
    r = ex.build("to read the logic in mind/chemistry.py", NOW)
    assert r["outcome"] == "build_failed" and "sandbox holds none" in r["why"] and ex.ran == []
    assert "it walks a local codebase directory" in ex.llm_json.prompts[1]


def test_her_workshop_leaves_out_questions_about_her_own_code(her, world):
    cfg, emb, tree, led = world
    mine, news = "What is the curiosity floor in my chemistry?", "Who leads the new FBI inquiry?"
    for q, method in ((mine, "own_code"), (news, "search")):
        gid, _ = led.add(q, emb.embed([q])[0], 1.0, now=NOW)
        led.settle_try(led.record_try(gid, method, q, NOW), False)
        led.close(gid, "parked", now=NOW)
    ex = her({"build": False, "why": "nothing is worth it"})
    ex.workshop(NOW)
    assert news in ex.llm_json.prompts[0] and mine not in ex.llm_json.prompts[0]


def test_masters_page_sees_her_tools_and_each_build(her, world):
    cfg, emb, tree, led = world
    ex = her(keyless(), draft(tests=["bad"]), draft(tests=["bad"]), runs={"bad": (False, "ConnectionError")})
    ex.build("to read any page in full", NOW)
    ex.build("today's news", NOW + 60)
    q = "What is in the page?"
    gid, _ = led.add(q, emb.embed([q])[0], 1.0, now=NOW)
    led.settle_try(led.record_try(gid, "tool:page_text", "https://a.org", NOW + 1), True)
    led.settle_try(led.record_try(gid, "tool:page_text", "https://b.org", NOW + 2), False)
    view = tools.overview(led, ex.tools_dir, now=NOW + 120)
    [have] = view["installed"]
    assert have["name"] == "page_text" and (have["uses"], have["answered"]) == (2, 1)
    assert [(b["name"], b["status"]) for b in view["builds"]] == [("todays_news", "failed"), ("page_text", "installed")]
    assert view["builds"][0]["note"] == "no test worked"


def test_her_own_code_is_not_a_way_by_default(world):
    from explorer.config import DEFAULT, MASTER_ORDERS
    assert DEFAULT.own_code_way is False and DEFAULT.build_every_h > 0 and DEFAULT.autonomous_tools
    assert any("own code" in o["order"] for o in MASTER_ORDERS)
    cfg, emb, tree, led = world
    from dataclasses import replace
    ex = Explorer(replace(cfg, own_code_way=False), emb, tree, led, llm_json=ScriptedLLM(), sources=[lambda c: []],
                  clock=lambda: NOW)
    assert "own_code" not in ex.ways(NOW)



def test_a_tool_rebuilt_under_its_name_is_told_to_keep_what_it_did(her):
    """2026-12-11: rebuilt under the same name, her weather tool went from today to tomorrow morning only, and her air
    tool from now to this evening only: the draft was never told it replaces the old one."""
    ex = her(draft(), draft())
    tools.install(draft(), ex.tools_dir, NOW)
    ex.build("tomorrow's headlines as well", NOW)
    p = ex.llm_json.prompts[0]
    assert "- todays_news: today's headlines about a topic" in p
    assert "replaces that tool, so it must still do everything that tool does" in p


def test_with_no_tools_yet_nothing_is_said_about_replacing(her):
    ex = her(draft())
    ex.build("today's news", NOW)
    assert "Your tools now:" not in ex.llm_json.prompts[0]


# ---- 2026-12-11: the owner lifted the daily build and hand-off caps while her tool building is tested -----------
def test_the_daily_caps_are_off_through_the_testing_days_and_back_after():
    from datetime import datetime, timedelta, timezone
    from explorer import config
    ist = timezone(timedelta(hours=5, minutes=30))
    last = datetime(2026, 12, 18, 23, 59, tzinfo=ist).timestamp()
    after = datetime(2026, 12, 19, 0, 1, tzinfo=ist).timestamp()
    assert config.CAPS_OFF_THROUGH == "2026-12-18"
    assert config.caps_off(last) and not config.caps_off(after)
    cfg = config.ExplorerConfig()
    assert cfg.daily(cfg.builds_per_day, last) == float("inf") and cfg.daily(cfg.builds_per_day, after) == 3


def test_while_the_caps_are_off_a_build_past_the_days_count_still_starts(her, world, monkeypatch):
    from dataclasses import replace
    from explorer import config
    monkeypatch.setattr(config, "CAPS_OFF_THROUGH", "2999-12-31")
    ex = her(draft(), draft(name="second_tool"))
    ex.cfg = replace(ex.cfg, builds_per_day=1, handoffs_per_day=0)
    ex.build("today's news", NOW)
    assert ex.build("another", NOW + 60)["outcome"] != "build_skipped"
    assert "no daily limit on building tools" in self_knowledge.body(ex.cfg, {})
    monkeypatch.setattr(config, "CAPS_OFF_THROUGH", "2000-01-01")
    assert ex.build("a third", NOW + 120)["outcome"] == "build_skipped"
    assert "0 tasks for helpers a day" in self_knowledge.body(ex.cfg, {})
