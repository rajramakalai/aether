"""Sparks Master saves in SparkVault for Aether become real work: she reads what each really is (a repo's README; for
a video, the GitHub links in YTDigest's copy of it), keeps its links with her question and every follow-up, does not
park it after one reading, and says what it can become for her (a tool for her workshop, a brief for Master, or
nothing, with why). What came of each is recorded and shown on the For you page."""
import json
import sqlite3
from dataclasses import replace

from explorer import feeds
from explorer.explorer import Explorer
from explorer.ledger import DONE, OPEN
from test_explorer import NOW, ScriptedLLM, answer, world  # noqa: F401  (world is a fixture)
from test_own_tools import FakeGitHub, keyless

OPENUI = "OpenUI (thesysdev/openui)"
VIDEO = "https://www.youtube.com/watch?v=KNaiEGPfzhc"
SKILL = "https://github.com/DannyMac180/skills/tree/main/be-delusional"


def make_vault(tmp_path):
    cfg_paths = {"sparkvault_db": str(tmp_path / "sparkvault.db"), "ytdigest_db": str(tmp_path / "yt.db")}
    with sqlite3.connect(cfg_paths["sparkvault_db"]) as c:
        c.execute("CREATE TABLE sparks (title TEXT, url TEXT, github_repo TEXT, user_thought TEXT, experience_vibe TEXT, "
                  "where_to_use TEXT, target_projects_json TEXT, status TEXT, updated_at TEXT)")
        c.executemany("INSERT INTO sparks VALUES (?,?,?,?,?,?,?,?,?)", [
            (OPENUI, "https://github.com/thesysdev/openui", "thesysdev/openui", "Generative UI for her replies",
             "", "Aether chat", json.dumps(["Aether", "AgentTrader"]), "NEW", "2026-12-03T08:00:00"),
            ("Delusional AI Prompts Skill", VIDEO, None, "A prompt that dreams big", "", "", json.dumps(["Aether"]),
             "NEW", "2026-12-03T10:00:00"),
            ("Trading bot idea", "https://example.com/bot", None, "For trading", "", "", json.dumps(["AgentTrader"]),
             "NEW", "2026-12-04T10:00:00"),
            ("Old one", "https://example.com/old", None, "Done with", "", "", json.dumps(["Aether"]), "PARKED",
             "2026-12-05T10:00:00")])
    with sqlite3.connect(cfg_paths["ytdigest_db"]) as c:
        c.executescript("CREATE TABLE videos (id INTEGER PRIMARY KEY, video_id TEXT, title TEXT, author TEXT, link TEXT, "
                        "description TEXT);"
                        "CREATE TABLE video_summaries (id INTEGER PRIMARY KEY, video_id INTEGER, summary_text TEXT);")
        c.execute("INSERT INTO videos VALUES (1, 'KNaiEGPfzhc', 'Be delusional', 'Danny', ?, ?)",
                  (VIDEO, f"Get the skill: {SKILL}. Follow me at https://x.com/danny"))
    return cfg_paths


def test_only_sparks_for_aether_are_read_with_their_real_sources(tmp_path, world):
    cfg = replace(world[0], **make_vault(tmp_path))
    sparks = feeds.sparks_for_me(cfg)
    assert [s["title"] for s in sparks] == ["Delusional AI Prompts Skill", OPENUI]       # newest first, Aether only
    delusional, openui = sparks
    assert openui["links"] == ["https://github.com/thesysdev/openui"] and openui["notes"] == ""
    assert delusional["links"] == [SKILL]                       # the video's own page cannot be read here
    assert "Get the skill" in delusional["notes"] and "no summary" in delusional["notes"]
    assert openui["item_id"] == feeds._item("SparkVault", "inspiration", OPENUI, "")["item_id"]   # same as the feed's


def test_a_link_to_a_folder_in_a_repo_reads_that_folders_readme_first(monkeypatch):
    asked = []

    class Resp:
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def read(self, n=-1): return b"# be-delusional\n\nA skill."

    def fake_open(req, timeout=0, **kw):
        asked.append(req.full_url)
        if req.full_url.endswith("/be-delusional/README.md"):
            raise OSError("404")
        return Resp()
    monkeypatch.setattr(feeds, "check_public", lambda url: None)
    monkeypatch.setattr(feeds._opener, "open", fake_open)
    assert feeds.page_text(SKILL) == "# be-delusional A skill."
    assert asked == ["https://raw.githubusercontent.com/DannyMac180/skills/main/be-delusional/README.md",
                     "https://raw.githubusercontent.com/DannyMac180/skills/main/be-delusional/SKILL.md"]


def spark(title=OPENUI, url="https://github.com/thesysdev/openui", links=None, notes=""):
    s = feeds._item("SparkVault", "inspiration", title, "Generative UI for her replies | Targets: Aether", url)
    return {**s, "links": links if links is not None else [url], "notes": notes}


def reading(question="What does OpenUI Lang look like?", becomes="tool", what="a tool that renders OpenUI Lang",
            **kw):
    return {**answer(question, **kw), "becomes": becomes, "becomes_what": what}


def explorer(world, llm, sparks, fetched):
    cfg, emb, tree, led = world
    return Explorer(cfg, emb, tree, led, llm_json=llm, sources=[lambda c: []], clock=lambda: NOW, sparks=sparks,
                    fetch=lambda url, c: fetched.append(url) or f"README of {url}: root = Stack([header])")


def test_a_spark_is_read_from_its_source_stays_open_and_becomes_a_tool_idea(world):
    led, fetched = world[3], []
    llm = ScriptedLLM(reading(answered=False, finding="It is a UI language, but the README does not show streaming."))
    ex = explorer(world, llm, lambda c: [spark()], fetched)
    r = ex.cycle(NOW)
    assert fetched == ["https://github.com/thesysdev/openui"]
    assert "HIS NOTE: Generative UI for her replies" in llm.prompts[0]
    assert "README of https://github.com/thesysdev/openui" in llm.prompts[0] and '"becomes"' in llm.prompts[0]
    goal = led.get(r["goal_id"])
    assert goal["status"] == OPEN                                     # not parked after one reading
    assert "https://github.com/thesysdev/openui" in goal["why"]      # the link goes with the question
    [s] = led.sparks()
    assert s["status"] == "explored" and s["becomes"] == "tool" and s["note"] == "a tool that renders OpenUI Lang"
    assert s["read"] == ["https://github.com/thesysdev/openui"] and s["question"] == goal["question"]
    assert r["for_me"].startswith("A tool to put OpenUI")             # in her ideas, for her free time
    assert ex.take_up_spark(NOW + 60) is None                         # read once, not again


def test_the_links_go_with_every_follow_up(world):
    led, fetched = world[3], []
    llm = ScriptedLLM(reading(becomes="nothing", what="I already reply in plain text and have no page to draw on",
                              follow_ups=["Does OpenUI stream partial components?"]))
    r = explorer(world, llm, lambda c: [spark()], fetched).cycle(NOW)
    assert led.get(r["goal_id"])["status"] == DONE
    [f] = r["follow_ups"]
    assert led.get(f["goal_id"])["why"].endswith("(sources: https://github.com/thesysdev/openui)")
    [s] = led.sparks()
    assert s["status"] == "nothing_fits" and "plain text" in s["note"]


def test_a_video_spark_reads_the_project_its_description_links(world, tmp_path):
    cfg = replace(world[0], **make_vault(tmp_path))
    world = (cfg, *world[1:])
    fetched = []
    llm = ScriptedLLM(reading("What does be-delusional tell a model to do?", becomes="nothing", what="not for me"),
                      reading(becomes="nothing", what="not for me"))
    ex = explorer(world, llm, feeds.sparks_for_me, fetched)
    ex.cycle(NOW)
    assert fetched == [SKILL] and "What YTDigest keeps of the video" in llm.prompts[0]
    assert f"LINK: {VIDEO}" in llm.prompts[0]
    ex.cycle(NOW + 60)                                                # then the older spark
    assert fetched == [SKILL, "https://github.com/thesysdev/openui"]
    assert {s["title"] for s in world[3].sparks()} == {"Delusional AI Prompts Skill", OPENUI}


def brief():
    return {"needs_master": True, "why_him": "Only Master can change my page.",
            "headline": "Should my replies show cards and charts?", "terms": [],
            "background": "OpenUI is a language for UI a model writes.", "why_it_matters": "Clearer answers.",
            "options": [{"choice": "Build it", "means": "A session adds it."}, {"choice": "Not now", "means": "Nothing."}],
            "recommendation": "Build it.", "unknowns": ""}


def test_a_change_only_master_can_make_is_written_up_for_him(world):
    led, fetched = world[3], []
    llm = ScriptedLLM(reading(becomes="brief", what="Show OpenUI cards in my replies"), brief())
    explorer(world, llm, lambda c: [spark()], fetched).cycle(NOW)
    assert "You are about to put a proposal to Master" in llm.prompts[1]
    [m] = led.moves(statuses=("for_master",))
    [s] = led.sparks()
    assert s["status"] == "for_master" and s["move_id"] == m["move_id"] and m["based_on"] == [s["goal_id"]]
    assert m["brief"]["headline"] == "Should my replies show cards and charts?"


def test_a_spark_no_model_reads_is_tried_a_few_times_then_left_unread(world):
    led, fetched = world[3], []
    ex = explorer(world, ScriptedLLM(), lambda c: [spark()], fetched)
    assert [ex.take_up_spark(NOW)["outcome"] for _ in range(Explorer.SPARK_TRIES)] == ["llm_failed"] * 3
    assert ex.take_up_spark(NOW) is None
    [s] = led.sparks()
    assert s["status"] == "unread" and s["tries"] == 3 and not led.seen_ids()


def test_her_workshop_sees_a_spark_idea_and_records_the_tool_built_from_it(world, tmp_path, monkeypatch):
    from explorer import self_knowledge
    monkeypatch.setattr(self_knowledge, "vault_slugs", lambda: [])
    cfg, emb, tree, led = world
    s = spark()
    led.spark_tried(s, NOW)
    led.settle_spark(s["item_id"], "explored", NOW, becomes="tool", note="a tool that renders OpenUI Lang")
    llm = ScriptedLLM({"build": True, "need": "to check OpenUI Lang I write", "software": "", "spark": OPENUI,
                       "why": "Master saved it for me"}, keyless())
    ex = Explorer(replace(cfg, build_every_h=6.0), emb, tree, led, llm_json=llm, sources=[lambda c: []],
                  clock=lambda: NOW)
    ex.github, ex.tools_dir = FakeGitHub(), tmp_path / "tools"
    ex.run_tool = lambda code, query, uses, packages=None: (True, "ok")
    r = ex.workshop(NOW)
    assert "Sparks Master saved for you" in llm.prompts[0] and "a tool that renders OpenUI Lang" in llm.prompts[0]
    assert "https://github.com/thesysdev/openui" in llm.prompts[1]          # the build knows where it came from
    assert r["outcome"] == "tool_built" and r["workshop"]["spark"] == OPENUI
    [row] = led.sparks()
    assert row["status"] == "tool_built" and row["tool"] == "page_text"


def test_the_sparks_endpoint_lists_unread_ones_first_then_what_she_made_of_each(world, tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from explorer import config
    from server import app
    cfg = replace(world[0], **make_vault(tmp_path))
    led = world[3]
    s = spark()
    led.spark_tried(s, NOW)
    led.settle_spark(s["item_id"], "nothing_fits", NOW, becomes="nothing", note="not for me", read=[s["url"]])
    monkeypatch.setattr(config, "DEFAULT", cfg)
    got = TestClient(app).get("/api/aether/sparks").json()["sparks"]
    assert [(g["title"], g["status"]) for g in got] == [("Delusional AI Prompts Skill", "unread"),
                                                       (OPENUI, "nothing_fits")]
    assert got[0]["links"] == [SKILL] and got[1]["read"] == ["https://github.com/thesysdev/openui"]
