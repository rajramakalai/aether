"""The explorer: feeds, her own question list, what counts as interesting, and one exploration cycle end to end."""
import hashlib
import re
import sqlite3
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

AETHER_DIR = Path(__file__).resolve().parent.parent
if str(AETHER_DIR) not in sys.path:
    sys.path.insert(0, str(AETHER_DIR))

from explorer import feeds
from explorer.config import ExplorerConfig
from explorer.curiosity import score_items
from explorer.explorer import Explorer
from explorer.ledger import DONE, DORMANT, DROPPED, OPEN, PARKED, GoalLedger
from mind.memory_tree import MemoryTree

DAY = 86400.0
NOW = time.time()


class WordEmbedder:
    """Bag of words hashed into 512 dims: texts sharing words are close, deterministic and fast."""
    embedder_id = "test:words"
    dim = 512

    def embed(self, texts):
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for k, t in enumerate(texts):
            for w in re.findall(r"[a-z0-9]+", t.lower()):
                if len(w) > 2:
                    out[k, int(hashlib.md5(w.encode()).hexdigest(), 16) % self.dim] += 1.0
            n = np.linalg.norm(out[k])
            out[k] = out[k] / n if n else out[k]
        return out


def cfg_for(tmp_path, **kw) -> ExplorerConfig:
    base = ExplorerConfig(db_path=str(tmp_path / "explorer.db"), settings_path=str(tmp_path / "explorer_settings.json"), mind_db_path=str(tmp_path / "mind.db"),
                          events_db_path=str(tmp_path / "events.db"), news_dir=str(tmp_path / "news"),
                          ytdigest_db=str(tmp_path / "yt.db"), toolscout_db=str(tmp_path / "ts.db"), release_repos=[], calibrated=True, review_min_open=10**6, planning=False, build_every_h=0.0, own_code_way=True,
                          interests=["groq free tier rate limits for llm api", "kokoro voice text to speech"],
                          known_cosine=0.80, connected_low=0.15, connected_high=0.45, familiar_from=0.70,
                          lesson_touch_cosine=0.35, min_interest=0.10, cooldown_cosine=0.70, goal_dedup_cosine=0.85)
    return replace(base, **kw)


def item(title, body, kind="news", published_at=None, source="Test"):
    return feeds._item(source, kind, title, body, "", published_at if published_at is not None else NOW - DAY)


class ScriptedLLM:
    def __init__(self, *answers):
        self.answers, self.prompts = list(answers), []

    def __call__(self, prompt):
        self.prompts.append(prompt)
        return self.answers.pop(0) if self.answers else None


def way(how="feeds", with_="", why="it is the likeliest place"):
    return {"how": how, "with": with_, "why": why}


def answer(question, finding="It says so.", lesson="", answered=True, contradicts="", follow_ups=(), matters=0.6):
    return {"question": question, "finding": finding, "lesson": lesson, "answered": answered, "matters": matters,
            "contradicts": contradicts, "follow_ups": list(follow_ups)}


@pytest.fixture()
def world(tmp_path):
    cfg = cfg_for(tmp_path)
    emb = WordEmbedder()
    tree = MemoryTree(cfg.mind_db_path, emb)
    g, _ = tree.add_goal("Stop Groq 429 rate limit errors in the reply path", charge={"friction": 0.4})
    tree.add_action(g, "Retried the same Groq model with backoff", "FAILURE", "Still throttled",
                    "Retrying one model does not help; fall back to another provider")
    tree.add_action(g, "Fell back to Gemini after the first 429", "SUCCESS", "Replies kept flowing",
                    "Groq free tier allows 30 requests per minute, so fall back early")
    tree.resolve_goal(g, "Groq free tier allows 30 requests per minute, so fall back early")
    return cfg, emb, tree, GoalLedger(cfg.db_path)


# ---- feeds ---------------------------------------------------------------------------------
def test_news_timeline_entries_become_items(tmp_path):
    cfg = cfg_for(tmp_path)
    (tmp_path / "news" / "entities").mkdir(parents=True)
    (tmp_path / "news" / "entities" / "groq.okf.md").write_text(
        "# Groq\n## Timeline\n"
        "- **[2026-10-20]** **Groq Raises Free Tier Limits**: [[Groq]] now allows 60 requests per minute "
        "on the free tier. ([Source](https://example.com/groq))\n"
        "- not a timeline line\n", encoding="utf-8")
    items = feeds.news_items(cfg)
    assert len(items) == 1
    it = items[0]
    assert it["title"] == "Groq Raises Free Tier Limits" and it["kind"] == "news"
    assert "Groq now allows 60 requests per minute" in it["body"] and "[[" not in it["body"] and "Source" not in it["body"]
    assert it["url"] == "https://example.com/groq" and it["published_at"] is not None


def test_ytdigest_and_toolscout_are_read_from_their_databases(tmp_path):
    cfg = cfg_for(tmp_path)
    with sqlite3.connect(cfg.ytdigest_db) as c:
        c.executescript("CREATE TABLE videos (id INTEGER PRIMARY KEY, title TEXT, author TEXT, link TEXT);"
                        "CREATE TABLE video_summaries (id INTEGER PRIMARY KEY, video_id INTEGER, summary_text TEXT, created_at TEXT);"
                        "INSERT INTO videos VALUES (1, 'Kokoro v2 explained', 'VoiceLab', 'https://yt/1');"
                        "INSERT INTO video_summaries VALUES (1, 1, '## Executive Summary: Kokoro 2 adds streaming.', '2026-10-20 10:00:00');")
    with sqlite3.connect(cfg.toolscout_db) as c:
        c.executescript("CREATE TABLE videos (video_id TEXT, parsed_at TEXT);"
                        "CREATE TABLE tools (id INTEGER PRIMARY KEY, video_id TEXT, name TEXT, description TEXT, category TEXT, github_repo TEXT, url TEXT);"
                        "INSERT INTO videos VALUES ('v1', '2026-10-21T09:00:00');"
                        "INSERT INTO tools VALUES (1, 'v1', 'llm-router', 'Routes prompts across free LLM APIs', 'ai', 'https://github.com/x/llm-router', NULL);")
    yt, ts = feeds.ytdigest_items(cfg), feeds.toolscout_items(cfg)
    assert yt[0]["title"] == "Kokoro v2 explained" and yt[0]["body"].startswith("VoiceLab: Kokoro 2 adds streaming")
    assert ts[0]["kind"] == "tool" and ts[0]["url"] == "https://github.com/x/llm-router"


def test_gather_skips_old_and_broken_sources(tmp_path):
    cfg = cfg_for(tmp_path, feed_days=30)
    def ok(_):
        return [item("fresh", "x", published_at=NOW - DAY), item("stale", "x", published_at=NOW - 90 * DAY),
                item("undated", "x", published_at=None) | {"published_at": None}]
    def broken(_):
        raise RuntimeError("down")
    titles = [i["title"] for i in feeds.gather(cfg, [broken, ok], NOW)]
    assert titles == ["fresh", "undated"]


# ---- her question list -----------------------------------------------------------------------
def test_a_close_question_strengthens_the_open_one_and_old_ones_go_dormant(tmp_path):
    led, emb = GoalLedger(str(tmp_path / "g.db")), WordEmbedder()
    v = emb.embed(["does kokoro streaming cut voice latency"])[0]
    a, created = led.add("Does Kokoro streaming cut voice latency?", v, priority=0.4, expires_in_days=1, now=NOW)
    b, created2 = led.add("Does Kokoro's streaming cut voice latency?", v, priority=0.3, now=NOW)
    assert created and not created2 and a == b and led.get(a)["priority"] == pytest.approx(0.45)
    assert led.expire(NOW + 2 * DAY) == 1 and led.get(a)["status"] == DORMANT


def test_asking_a_dormant_question_again_wakes_it(tmp_path):
    led, emb = GoalLedger(str(tmp_path / "g.db")), WordEmbedder()
    v = emb.embed(["does kokoro streaming cut voice latency"])[0]
    a, _ = led.add("Does Kokoro streaming cut voice latency?", v, priority=0.4, expires_in_days=1, now=NOW)
    led.expire(NOW + 2 * DAY)
    b, created = led.add("Does Kokoro's streaming cut voice latency?", v, priority=0.3, expires_in_days=1, now=NOW + 3 * DAY)
    g = led.get(a)
    assert a == b and not created and g["status"] == OPEN and g["expires_at"] > NOW + 3 * DAY
    assert g["priority"] == pytest.approx(0.45)


def test_questions_dropped_without_a_decision_become_dormant_on_upgrade(tmp_path):
    led, emb = GoalLedger(str(tmp_path / "g.db")), WordEmbedder()
    old, _ = led.add("alpha question", emb.embed(["alpha"])[0], priority=0.5, now=NOW)
    decided, _ = led.add("bravo question", emb.embed(["bravo"])[0], priority=0.5, now=NOW)
    led.close(old, DROPPED, now=NOW)                                   # what expiry and the cap used to do
    led.close(decided, DROPPED, finding="dropped in review", now=NOW)
    led = GoalLedger(str(tmp_path / "g.db"))
    assert led.get(old)["status"] == DORMANT and led.get(decided)["status"] == DROPPED


def test_summary_lists_open_questions_and_recent_findings_without_vectors(tmp_path):
    led, emb = GoalLedger(str(tmp_path / "g.db")), WordEmbedder()
    a, _ = led.add("q1", emb.embed(["q one"])[0], 0.5, now=NOW)
    b, _ = led.add("q2", emb.embed(["q two other"])[0], 0.5, now=NOW)
    led.close(b, DONE, finding="found it", now=NOW)
    s = led.summary()
    assert [g["question"] for g in s["open"]] == ["q1"] and s["recent_findings"][0]["finding"] == "found it"
    assert "embedding" not in s["open"][0]


# ---- what is interesting -------------------------------------------------------------------------
def test_new_and_connected_beats_known_and_unconnected(world):
    cfg, emb, tree, led = world
    items = [
        item("Groq 429 errors",                                                                   # what she already knows
             "Stop Groq rate limit errors in the reply path. Groq free tier allows 30 requests per minute, so fall back early"),
        item("Cricket final", "India won the cricket final in Mumbai on Sunday evening"),         # not connected
        item("Kokoro voice adds streaming", "Kokoro text to speech voice now streams audio chunks"),  # new, connected
    ]
    anchors = emb.embed(cfg.interests)
    scored = score_items(items, emb.embed([f"{i['title']}. {i['body']}" for i in items]), tree, led, anchors, cfg, NOW)
    by = {s["title"]: s for s in scored}
    assert scored[0]["title"] == "Kokoro voice adds streaming" and scored[0]["interest"] >= cfg.min_interest
    assert by["Groq 429 errors"]["why"] == "already known"
    assert by["Cricket final"]["interest"] < cfg.min_interest


def test_release_notes_come_before_the_same_news_and_a_lesson_it_touches_rides_along(world):
    cfg, emb, tree, led = world
    text = "Groq free tier limit raised to 60 requests per minute"
    items = [item("Groq news", text, kind="news"), item("Groq release", text, kind="release")]
    scored = score_items(items, emb.embed([f"{i['title']}. {i['body']}" for i in items]), tree, led,
                         emb.embed(cfg.interests), cfg, NOW)
    assert scored[0]["title"] == "Groq release" and scored[0]["interest"] > scored[1]["interest"]
    assert scored[0]["touches_lesson"] and "30 requests per minute" in scored[0]["touches_lesson"]["lesson"]


def test_a_topic_explored_in_the_last_days_rests(world):
    cfg, emb, tree, led = world
    q = "Does Kokoro streaming cut voice latency?"
    gid, _ = led.add(q, emb.embed([q])[0], 0.5, now=NOW - DAY)
    led.close(gid, DONE, now=NOW - DAY)
    it = item("Kokoro streaming cuts voice latency", "Does Kokoro streaming cut voice latency? Yes, by half")
    scored = score_items([it], emb.embed([f"{it['title']}. {it['body']}"]), tree, led, emb.embed(cfg.interests), cfg, NOW)
    assert scored[0]["why"].startswith("explored recently") and scored[0]["interest"] == 0.0


def test_the_same_story_from_another_source_rests_after_she_read_it(world):
    cfg, emb, tree, led = world
    release = item("Kokoro 1.2 adds streaming", "Kokoro text to speech 1.2 adds streaming synthesis audio", kind="release")
    echo = item("Kokoro TTS streaming arrives", "Kokoro text to speech 1.2 adds streaming synthesis audio chunks")
    led.mark_seen([{**release, "picked": 1, "vec": emb.embed([f"{release['title']}. {release['body']}"])[0]}], NOW - DAY)
    scored = score_items([echo], emb.embed([f"{echo['title']}. {echo['body']}"]), tree, led, emb.embed(cfg.interests),
                         cfg, NOW)
    assert scored[0]["why"] == "the same story as one read lately" and scored[0]["interest"] == 0.0
    later = score_items([echo], emb.embed([f"{echo['title']}. {echo['body']}"]), tree, led, emb.embed(cfg.interests),
                        cfg, NOW + cfg.cooldown_days * DAY)
    assert later[0]["interest"] > 0


# ---- when she explores -----------------------------------------------------------------------------
def _events(cfg, master_ts):
    with sqlite3.connect(cfg.events_db_path) as c:
        c.execute("CREATE TABLE IF NOT EXISTS events (id INTEGER PRIMARY KEY, ts REAL, type TEXT, origin TEXT, text TEXT, ref TEXT, meta TEXT)")
        c.execute("INSERT INTO events (ts, type, origin, text) VALUES (?, 'user_speech', 'master', 'hi')", (master_ts,))


def test_she_waits_while_master_is_around_and_rests_after_a_finding(world):
    cfg, emb, tree, led = world
    ex = Explorer(cfg, emb, tree, led, llm_json=ScriptedLLM(), sources=[lambda c: []], clock=lambda: NOW)
    _events(cfg, NOW - 60)
    assert ex.should_explore(NOW) == (False, "Master is around")
    _events(cfg, NOW - 3600)
    with sqlite3.connect(cfg.events_db_path) as c:
        c.execute("DELETE FROM events WHERE ts > ?", (NOW - 120,))
    assert ex.should_explore(NOW)[0]
    led.log_cycle("finding", now=NOW - 30)
    assert ex.should_explore(NOW) == (False, "resting after finding")
    assert ex.should_explore(NOW + cfg.rest_after_finding_min * 60 + 1)[0]


def test_the_daily_budget_stops_her_until_the_next_day(world):
    cfg, emb, tree, led = world
    noon = time.mktime(time.localtime(NOW)[:3] + (12, 0, 0, 0, 0, -1))
    ex = Explorer(replace(cfg, max_cycles_per_day=2, rest_after_finding_min=0), emb, tree, led,
                  llm_json=ScriptedLLM(), sources=[lambda c: []], clock=lambda: noon)
    led.log_cycle("dead_end", now=noon - 30)
    led.log_cycle("finding", now=noon - 20)
    assert ex.should_explore(noon) == (False, "today's budget is spent")
    assert ex.should_explore(noon + DAY)[0]


def test_a_saved_limit_replaces_the_default_without_a_restart(world):
    cfg, emb, tree, led = world
    noon = time.mktime(time.localtime(NOW)[:3] + (12, 0, 0, 0, 0, -1))
    ex = Explorer(replace(cfg, max_cycles_per_day=2, rest_after_finding_min=0), emb, tree, led,
                  llm_json=ScriptedLLM(), sources=[lambda c: []], clock=lambda: noon)
    led.log_cycle("dead_end", now=noon - 90)
    led.log_cycle("finding", now=noon - 80)
    assert ex.should_explore(noon) == (False, "today's budget is spent")
    Path(cfg.settings_path).write_text('{"max_cycles_per_day": 3, "min_gap_seconds": 0}')
    assert ex.should_explore(noon)[0]
    led.log_cycle("finding", now=noon - 70)
    assert ex.should_explore(noon) == (False, "today's budget is spent")


def test_a_saved_gap_holds_her_back_until_it_has_passed(world):
    cfg, emb, tree, led = world
    noon = time.mktime(time.localtime(NOW)[:3] + (12, 0, 0, 0, 0, -1))
    ex = Explorer(replace(cfg, rest_after_finding_min=0), emb, tree, led, llm_json=ScriptedLLM(), sources=[lambda c: []], clock=lambda: noon)
    led.log_cycle("finding", now=noon - 30)
    assert ex.should_explore(noon)[0]
    Path(cfg.settings_path).write_text('{"max_cycles_per_day": 1200, "min_gap_seconds": 72}')
    assert ex.should_explore(noon) == (False, "keeping the pace set for her day")
    assert ex.should_explore(noon + 42)[0]


def test_an_unreadable_settings_file_leaves_the_defaults(world):
    cfg, emb, tree, led = world
    noon = time.mktime(time.localtime(NOW)[:3] + (12, 0, 0, 0, 0, -1))
    ex = Explorer(replace(cfg, max_cycles_per_day=1, rest_after_finding_min=0), emb, tree, led,
                  llm_json=ScriptedLLM(), sources=[lambda c: []], clock=lambda: noon)
    led.log_cycle("finding", now=noon - 90)
    for broken in ("{not json", "[1]", '{"max_cycles_per_day": "lots", "min_gap_seconds": -5}'):
        Path(cfg.settings_path).write_text(broken)
        assert ex.should_explore(noon) == (False, "today's budget is spent")


def test_a_cycle_no_model_answered_does_not_use_up_her_day(world):
    cfg, emb, tree, led = world
    noon = time.mktime(time.localtime(NOW)[:3] + (12, 0, 0, 0, 0, -1))
    ex = Explorer(replace(cfg, max_cycles_per_day=2, rest_after_failure_min=0), emb, tree, led,
                  llm_json=ScriptedLLM(), sources=[lambda c: []], clock=lambda: noon)
    led.log_cycle("dead_end", now=noon - 40)
    for k in range(5):
        led.log_cycle("llm_failed", now=noon - 30 + k)
    assert ex.should_explore(noon)[0]


# ---- one cycle, end to end ---------------------------------------------------------------------------
KOKORO = item("Kokoro voice adds streaming", "Kokoro text to speech voice now streams audio chunks", kind="release",
              source="GitHub")
CRICKET = item("Cricket final", "India won the cricket final in Mumbai on Sunday evening")


def test_a_cycle_reads_the_best_item_remembers_it_and_opens_follow_ups(world):
    cfg, emb, tree, led = world
    llm = ScriptedLLM(answer("Can Kokoro stream so Aether starts speaking sooner?",
                             finding="Kokoro now streams audio in chunks as it synthesises.",
                             lesson="Switch the TTS player to Kokoro streaming to cut first-word latency.",
                             follow_ups=["How much does Kokoro streaming cut first-word latency on Windows?"]))
    ex = Explorer(cfg, emb, tree, led, llm_json=llm, sources=[lambda c: [CRICKET, KOKORO]], clock=lambda: NOW)
    nodes_before = tree.count()
    r = ex.cycle(NOW)
    assert r["outcome"] == "finding" and r["answered"]
    assert "Kokoro voice adds streaming" in llm.prompts[0] and "Cricket" not in llm.prompts[0]
    # the memory: a goal with what she did, what she found and the lesson
    goal = tree.get(r["memory_node_id"])
    assert goal["text"] == "Can Kokoro stream so Aether starts speaking sooner?" and "Kokoro streaming" in goal["lesson"]
    kid = tree.children(goal["node_id"])[0]
    assert kid["outcome_status"] == "SUCCESS" and kid["text"].startswith("Read GitHub release: Kokoro voice adds streaming")
    assert tree.count() == nodes_before + 2
    # her list: the question is done, the follow-up is open and expires
    assert led.get(r["goal_id"])["status"] == DONE
    fu = led.goals((OPEN,))
    assert [g["question"] for g in fu] == ["How much does Kokoro streaming cut first-word latency on Windows?"]
    assert fu[0]["expires_at"] and fu[0]["parent_id"] == r["goal_id"]
    # the unconnected headline was glanced at once; the read one is not picked again
    assert {CRICKET["item_id"], KOKORO["item_id"]} <= led.seen_ids()


def test_a_contradiction_updates_the_old_memory_too(world):
    cfg, emb, tree, led = world
    groq = item("Groq raises free tier", "Groq free tier limit raised to 60 requests per minute", kind="news")
    llm = ScriptedLLM(answer("Is the Groq free tier still 30 requests per minute?",
                             finding="Groq raised the free tier to 60 requests per minute.",
                             lesson="Groq allows 60 requests per minute now; fall back later than before.",
                             contradicts="I remembered 30 requests per minute; it is now 60."))
    ex = Explorer(cfg, emb, tree, led, llm_json=llm, sources=[lambda c: [groq]], clock=lambda: NOW)
    r = ex.cycle(NOW)
    assert "confirm or contradict" in llm.prompts[0] and "30 requests per minute" in llm.prompts[0]
    old_goal = [n for n in tree.children(tree.get(r["memory_node_id"])["node_id"])]   # new memory exists
    assert old_goal
    updates = [k for g in _goals(tree) for k in tree.children(g["node_id"]) if "Contradicts what I learned" in (k["outcome_text"] or "")]
    assert updates and "now 60" in updates[0]["outcome_text"]
    old = next(g for g in _goals(tree) if g["text"].startswith("Stop Groq 429"))
    assert old["lesson"].startswith("Groq allows 60 requests per minute now") and "I used to think" in old["lesson"]


def _goals(tree):
    with sqlite3.connect(tree.db_path) as c:
        c.row_factory = sqlite3.Row
        return [dict(r) for r in c.execute("SELECT * FROM nodes WHERE kind = 'goal'")]


def test_a_failed_llm_call_leaves_the_item_for_later(world):
    cfg, emb, tree, led = world
    ex = Explorer(cfg, emb, tree, led, llm_json=ScriptedLLM(None), sources=[lambda c: [KOKORO]], clock=lambda: NOW)
    assert ex.cycle(NOW)["outcome"] == "llm_failed"
    assert KOKORO["item_id"] not in led.seen_ids() and led.goals((OPEN, DONE)) == []


def test_with_nothing_new_she_follows_up_an_open_question_and_parks_it_if_unanswerable(world):
    cfg, emb, tree, led = world
    q = "Does Kokoro streaming work on Windows audio?"
    gid, _ = led.add(q, emb.embed([q])[0], 0.5, now=NOW)
    led.mark_seen([KOKORO], NOW)
    unanswered = answer(q, finding="", answered=False)
    ex = Explorer(replace(cfg, attempts_before_parking=2), emb, tree, led, llm_json=ScriptedLLM(way(), unanswered, way(), dict(unanswered)),
                  sources=[lambda c: [KOKORO]], clock=lambda: NOW)
    r1 = ex.cycle(NOW)
    assert r1["outcome"] == "dead_end" and led.get(gid)["status"] == OPEN and "Kokoro voice adds streaming" in ex.llm_json.prompts[1]
    assert r1["how"] == way() and "feeds: look through" in ex.llm_json.prompts[0]
    r2 = ex.cycle(NOW + 600)
    assert r2["outcome"] == "dead_end" and led.get(gid)["status"] == PARKED
    kid = tree.children(r2["memory_node_id"])[0]
    assert kid["outcome_status"] == "FAILURE"


def test_a_follow_up_does_not_reread_what_raised_it(world):
    cfg, emb, tree, led = world
    q = "Does Kokoro streaming work on Windows audio?"
    led.add(q, emb.embed([q])[0], 0.5, now=NOW)
    led.mark_seen([{**KOKORO, "picked": 1, "vec": emb.embed(["kokoro"])[0]}], NOW - DAY)
    llm = ScriptedLLM(way(), answer(q, finding="", answered=False))
    Explorer(cfg, emb, tree, led, llm_json=llm, sources=[lambda c: [KOKORO]], clock=lambda: NOW).cycle(NOW)
    assert "Kokoro voice adds streaming" not in llm.prompts[1] and "(nothing related)" in llm.prompts[1]


def test_a_follow_up_carries_the_pull_of_its_line_and_is_followed_before_a_weaker_item(world):
    cfg, emb, tree, led = world
    video = item("Voices compared", "Text to speech voices compared side by side", kind="video")
    follow = "How much does Kokoro streaming cut first-word latency on Windows?"
    llm = ScriptedLLM(answer("Can Kokoro stream?", follow_ups=[follow]),
                      way(), answer(follow, finding="", answered=False))
    feed = [KOKORO]
    ex = Explorer(cfg, emb, tree, led, llm_json=llm, sources=[lambda c: list(feed)], clock=lambda: NOW,
                  fetch=lambda u, c: "")
    r1 = ex.cycle(NOW)
    fu = led.goals((OPEN,))[0]
    assert fu["question"] == follow and fu["priority"] == pytest.approx(r1["considered"][0]["interest"])
    feed.append(video)
    r2 = ex.cycle(NOW + 600)
    weaker = next(c for c in r2["considered"] if c["title"] == "Voices compared")
    assert weaker["interest"] < fu["priority"] and r2["goal_id"] == fu["goal_id"]
    assert follow in llm.prompts[1] and r2["how"] == way()


def test_something_new_about_a_dormant_or_unanswered_question_opens_it_again(world):
    cfg, emb, tree, led = world
    q = "Does Kokoro voice streaming send audio chunks?"
    gid, _ = led.add(q, emb.embed([q])[0], priority=0.5, expires_in_days=1, now=NOW - 3 * DAY)
    led.expire(NOW)
    assert led.get(gid)["status"] == DORMANT
    llm = ScriptedLLM(way(), answer(q, finding="It streams audio chunks."))
    ex = Explorer(cfg, emb, tree, led, llm_json=llm, sources=[lambda c: [KOKORO, CRICKET]], clock=lambda: NOW,
                  fetch=lambda u, c: "")
    r = ex.cycle(NOW)
    assert r["woken"] == [{"goal_id": gid, "question": q, "was": DORMANT, "item_id": KOKORO["item_id"],
                           "by": KOKORO["title"]}]
    # the item went to the question as something to read for it, not as a new spark
    assert r["goal_id"] == gid and "Kokoro voice adds streaming" in llm.prompts[1] and q in llm.prompts[1]
    assert led.get(gid)["status"] == DONE and KOKORO["title"] not in [c["title"] for c in r["considered"]]
    # a dead end comes back the same way, with fresh tries
    led.close(gid, PARKED, now=NOW)
    fresh = item("Kokoro voice streaming chunks", "Kokoro voice streaming now sends smaller audio chunks", kind="release")
    ex.sources = [lambda c: [fresh]]
    llm.answers += [way(), answer(q, finding="", answered=False)]
    r2 = ex.cycle(NOW + 600)
    assert r2["woken"][0]["was"] == PARKED and led.get(gid)["attempts"] == 1 and led.get(gid)["status"] == OPEN


def test_she_picks_a_web_search_and_reads_the_best_page(world):
    cfg, emb, tree, led = world
    q = "What GPU memory does VoiceStudio need?"
    gid, _ = led.add(q, emb.embed([q])[0], 0.5, now=NOW)
    searched, fetched = [], []

    def search(query, c):
        searched.append(query)
        return [{"title": "VoiceStudio", "url": "https://example.org/vs", "content": "Runs on 6 GB of VRAM."}]

    def fetch(url, c):
        fetched.append(url)
        return "Requirements: an NVIDIA GPU with 6 GB VRAM."
    llm = ScriptedLLM(way("search", "VoiceStudio VRAM requirements"),
                      answer(q, finding="VoiceStudio needs 6 GB of VRAM.", lesson="It fits my GPU."))
    ex = Explorer(cfg, emb, tree, led, llm_json=llm, sources=[lambda c: []], clock=lambda: NOW, fetch=fetch,
                  search=search)
    r = ex.cycle(NOW)
    assert "- search: search the web" in llm.prompts[0] and "(not tried yet)" in llm.prompts[0]
    assert searched == ["VoiceStudio VRAM requirements"] and fetched == ["https://example.org/vs"]
    assert "Runs on 6 GB of VRAM." in llm.prompts[1] and "6 GB VRAM" in llm.prompts[1]
    assert r["outcome"] == "finding" and led.get(gid)["status"] == DONE
    kid = tree.children(r["memory_node_id"])[0]
    assert kid["text"] == 'Searched the web for "VoiceStudio VRAM requirements" and read https://example.org/vs'
    assert led.track_record() == {"search": {"tries": 1, "answered": 1}}
    assert [t["arg"] for t in led.tries_of(gid)] == ["VoiceStudio VRAM requirements"]


def test_a_failed_search_is_read_as_failed_and_counts_against_the_way(world):
    from explorer.methods import MethodError
    cfg, emb, tree, led = world
    q = "What GPU memory does VoiceStudio need?"
    gid, _ = led.add(q, emb.embed([q])[0], 0.5, now=NOW)

    def search(query, c):
        raise MethodError("search failed: HTTP 432")
    llm = ScriptedLLM(way("search", "VoiceStudio VRAM"), answer(q, finding="", answered=False))
    Explorer(cfg, emb, tree, led, llm_json=llm, sources=[lambda c: []], clock=lambda: NOW, search=search).cycle(NOW)
    assert "(the search failed: search failed: HTTP 432)" in llm.prompts[1]
    assert led.track_record() == {"search": {"tries": 1, "answered": 0}}
    # what she tried for this question, and how the way has done, is shown the next time she chooses
    llm.answers += [way("feeds"), answer(q, finding="", answered=False)]
    Explorer(cfg, emb, tree, led, llm_json=llm, sources=[lambda c: []], clock=lambda: NOW + 600, search=search).cycle(NOW + 600)
    assert '- search with "VoiceStudio VRAM": no answer' in llm.prompts[2] and "tried 1x before, answered 0" in llm.prompts[2]


def test_ways_she_cannot_use_are_not_offered_and_an_unknown_choice_is_not_acted_on(world):
    cfg, emb, tree, led = world
    q = "What GPU memory does VoiceStudio need?"
    led.add(q, emb.embed([q])[0], 0.5, now=NOW)
    llm = ScriptedLLM(way("search", "VoiceStudio VRAM"))
    r = Explorer(cfg, emb, tree, led, llm_json=llm, sources=[lambda c: []], clock=lambda: NOW).cycle(NOW)
    assert "- search:" not in llm.prompts[0] and "- helper:" not in llm.prompts[0] and "- own_code:" in llm.prompts[0]
    assert r["outcome"] == "left_for_later" and len(llm.prompts) == 1 and led.track_record() == {}
    # the daily allowance of searches spent: search is not offered either
    for k in range(2):
        led.record_try("x", "search", "", NOW - 60)
    llm2 = ScriptedLLM()
    Explorer(replace(cfg, searches_per_day=2), emb, tree, led, llm_json=llm2, sources=[lambda c: []], clock=lambda: NOW,
             search=lambda q, c: []).cycle(NOW)
    assert "- search:" not in llm2.prompts[0]


def test_she_can_read_her_own_code_for_questions_about_herself(world, tmp_path):
    cfg, emb, tree, led = world
    root = tmp_path / "me"
    (root / "mind").mkdir(parents=True)
    (root / "venv").mkdir()
    (root / "mind" / "recall.py").write_text("def recall():\n    # resonance between embeddings decides recall\n    pass\n")
    (root / "venv" / "noise.py").write_text("resonance embeddings recall\n")
    (root / "notes.md").write_text("Nothing about it here.\n")
    q = "How does my recall decide what comes back?"
    gid, _ = led.add(q, emb.embed([q])[0], 0.5, now=NOW)
    llm = ScriptedLLM(way("own_code", "recall resonance embeddings"),
                      answer(q, finding="Recall is decided by resonance between embeddings."))
    r = Explorer(replace(cfg, code_root=str(root)), emb, tree, led, llm_json=llm, sources=[lambda c: []],
                 clock=lambda: NOW).cycle(NOW)
    assert "resonance between embeddings decides recall" in llm.prompts[1] and "noise" not in llm.prompts[1]
    assert r["outcome"] == "finding" and "mind" in tree.children(r["memory_node_id"])[0]["text"]


def test_exact_names_show_every_place_they_appear_and_where_they_do_not(tmp_path):
    from explorer.methods import own_code
    (tmp_path / "core").mkdir()
    (tmp_path / "core" / "decide.py").write_text(
        'ACTIONS = {"SPEAK", "NOTE"}\n\n\ndef pick(a):\n    return a if a in ACTIONS else "SPEAK"\n\n\n'
        'def decide(text):\n    return pick("NOTE")\n')
    (tmp_path / "server.py").write_text("from core.decide import decide\n\nanswer = decide('hi')\n")
    # how she phrases it: an instruction around the names
    found = own_code("search for the identifier `ACTIONS` across the repository, then trace where it is used and "
                     "look for an action_executor", str(tmp_path))
    index = found[0]["text"]
    assert found[0]["path"] == "where these names appear"
    assert "`ACTIONS` appears 2 time(s) in 1 file(s): core/decide.py:1 (defined here), core/decide.py:5" \
        in index.replace("\\", "/")
    assert "nothing else in my code mentions it" in index
    assert "`action_executor` appears nowhere in my code or docs." in index
    assert found[1]["path"].replace("\\", "/") == "core/decide.py:1" and "ACTIONS = " in found[1]["text"]
    across = own_code("decide what to pick", str(tmp_path))   # plain words: still the passage search
    assert across and across[0]["path"] != "where these names appear"
    used = own_code("`decide`", str(tmp_path))[0]["text"]
    assert "core/decide.py:8 (defined here)" in used.replace("\\", "/") and "server.py:1" in used


def test_a_lone_word_that_names_a_function_finds_it_not_reports_that_mention_it(tmp_path):
    """From her tries on the VM: "recall" and "def recall" gave benchmark reports about a mountain trip, never the code."""
    from explorer.methods import own_code
    (tmp_path / "mind").mkdir()
    (tmp_path / "mind" / "memory_tree.py").write_text("class MemoryTree:\n    def recall(self):\n"
                                                      "        self.mass += 0.35\n")
    reports = tmp_path / "benchmarks" / "memory_recall" / "results" / "run1"
    reports.mkdir(parents=True)
    (reports / "report.md").write_text("recall recall recall: a summer trip, recalled in passing\n")
    for words in ("recall", "def recall"):
        found = own_code(words, str(tmp_path))
        assert "mind/memory_tree.py:2 (defined here)" in found[0]["text"].replace("\\", "/")
        assert "self.mass += 0.35" in found[1]["text"]
        assert all("report" not in f["text"] for f in found)          # generated reports are not her docs
    assert own_code("holiday", str(tmp_path)) == []                     # a word nothing defines is not a name


def test_she_reads_the_browser_code_that_acts_on_her_decisions(tmp_path):
    """She searched 'SPEAK' again and again and never saw that the browser carries it out."""
    from explorer.methods import own_code
    (tmp_path / "static" / "js").mkdir(parents=True)
    (tmp_path / "static" / "vendor").mkdir(parents=True)
    (tmp_path / "static" / "js" / "client.js").write_text(
        'async function handle(decision) {\n    if (decision.action === "SPEAK") speak();\n}\n')
    (tmp_path / "static" / "vendor" / "lib.js").write_text('const SPEAK = 1;\n')
    for k in range(8):                                                   # many mentions earlier in path order
        (tmp_path / f"a{k:02}.py").write_text('ACTION = "SPEAK"\nOTHER = "SPEAK"\n')
    index = own_code("`SPEAK`", str(tmp_path))[0]["text"].replace("\\", "/")
    assert "static/js/client.js:2" in index and "vendor" not in index
    assert "static/js/client.js:1 (defined here)" in own_code("handle", str(tmp_path))[0]["text"].replace("\\", "/")


def test_a_near_miss_of_a_function_in_a_named_file_finds_it(tmp_path):
    """'memory_tree.py retrieval and similarity search' gave her only the outline; the method is similarities."""
    from explorer.methods import own_code
    (tmp_path / "mind").mkdir()
    (tmp_path / "mind" / "memory_tree.py").write_text(
        "class MemoryTree:\n    def similarities(self, q):\n        return self.mat @ q\n")
    found = own_code("memory_tree.py retrieval and similarity search", str(tmp_path))
    assert any("return self.mat @ q" in f["text"] for f in found)


def test_she_is_told_a_helper_has_none_of_her_code():
    from explorer.explorer import TRY_IT, Explorer
    from explorer.methods import HELPER_SCOPE, WAYS
    assert "none of my code" in WAYS["helper"]
    assert HELPER_SCOPE in TRY_IT and HELPER_SCOPE in Explorer.MOVE_KINDS["experiment"]
    assert TRY_IT.endswith('"}')                         # still closes the answer format


def test_a_file_she_names_is_opened_not_searched_for_where_its_name_appears(tmp_path):
    from explorer.methods import own_code
    (tmp_path / "mind").mkdir()
    (tmp_path / "mind" / "memory_tree.py").write_text(
        '_SCHEMA = """\nCREATE TABLE IF NOT EXISTS nodes (mass REAL);\n"""\n\n\nclass MemoryTree:\n'
        '    def decay(self, hours):\n        self.mass *= 0.9 ** hours\n\n    def recall(self):\n'
        '        self.mass = min(10.0, self.mass + 0.35)\n')
    (tmp_path / "README.md").write_text("mind/memory_tree.py handles decay.\n")
    found = own_code("mind\\memory_tree.py: locate the function that updates mass over time", str(tmp_path))
    assert found[0]["path"].replace("\\", "/") == "mind/memory_tree.py (the whole file, outlined)"
    outline = found[0]["text"]
    assert "2: CREATE TABLE IF NOT EXISTS nodes" in outline and "6: class MemoryTree:" in outline
    assert "7: def decay(self, hours):" in outline and "10: def recall(self):" in outline
    assert all("README" not in f["path"] for f in found)              # only the file she named, not its mentions
    assert "self.mass = min(10.0" in found[1]["text"]


def test_a_quoted_phrase_is_looked_for_exactly(tmp_path):
    from explorer.methods import own_code
    (tmp_path / "store.py").write_text('SQL = "CREATE TABLE IF NOT EXISTS nodes (id TEXT)"\n')
    (tmp_path / "notes.md").write_text("We create a table when needed.\n")
    index = own_code('search for "CREATE TABLE" and "memory_nodes"', str(tmp_path))[0]["text"]
    assert "`CREATE TABLE` appears 1 time(s) in 1 file(s): store.py:1" in index
    assert "`memory_nodes` appears nowhere in my code or docs." in index


def test_with_nothing_to_take_up_she_chooses_and_a_choice_no_model_made_is_a_failure(world):
    cfg, emb, tree, led = world
    ex = Explorer(cfg, emb, tree, led, llm_json=ScriptedLLM(), sources=[lambda c: [CRICKET]], clock=lambda: NOW)
    assert ex.cycle(NOW)["outcome"] == "llm_failed"
    assert ex.llm_json.prompts and "Your mind is free" in ex.llm_json.prompts[0]
    assert ex.should_explore(NOW + 30)[1] == "resting after llm_failed"


# ---- the rest of Aether sees it ---------------------------------------------------------------------------
def test_memories_written_by_another_process_are_seen(tmp_path):
    emb = WordEmbedder()
    server_tree = MemoryTree(str(tmp_path / "m.db"), emb)
    explorer_tree = MemoryTree(str(tmp_path / "m.db"), emb)
    explorer_tree.add_goal("Kokoro streaming cuts first word latency")
    ids, sims = server_tree.similarities(emb.embed(["kokoro streaming latency"])[0])
    assert len(ids) == 1 and sims[0] > 0.5


def test_the_reply_prompt_shows_her_questions_and_what_she_learned(tmp_path):
    from core.s2_atlas import System2Atlas
    led, emb = GoalLedger(str(tmp_path / "g.db")), WordEmbedder()
    a, _ = led.add("How fast is Kokoro streaming on Windows?", emb.embed(["kokoro windows"])[0], 0.6)
    b, _ = led.add("Did Groq raise the free tier?", emb.embed(["groq free tier"])[0], 0.5)
    led.close(b, DONE, finding="Yes, to 60 requests per minute.")
    atlas = System2Atlas.__new__(System2Atlas)
    atlas.goal_ledger = led
    xml = atlas._curiosity_xml()
    assert "<open_question>How fast is Kokoro streaming on Windows?</open_question>" in xml
    assert '<recently_learned when="earlier today">Did Groq raise the free tier? — Yes, to 60 requests per minute.' in xml


# ---- any embedder ------------------------------------------------------------------------------------------
def test_thresholds_follow_each_embedders_own_scale(tmp_path):
    from explorer.calibration import measure, to_cosine
    from explorer.config import calibrated
    emb = WordEmbedder()
    cfg = ExplorerConfig(calibration_path=str(tmp_path / "cal.json"))
    levels = measure(emb)
    assert levels["unrelated"] < levels["related"] < levels["same"]
    cal = calibrated(cfg, emb)
    assert cal.calibrated and cal.known_cosine == pytest.approx(
        to_cosine(cfg.known_cosine, levels["unrelated"], levels["same"]), abs=1e-4)
    assert cal.connected_low < cal.connected_high < cal.known_cosine
    assert calibrated(cal, emb) is cal                                   # converted once
    assert "test:words" in (tmp_path / "cal.json").read_text()           # measured once per embedder, cached


def test_vectors_from_another_embedder_are_never_compared(tmp_path):
    emb = WordEmbedder()
    old = GoalLedger(str(tmp_path / "g.db"), "old:model")
    v = emb.embed(["kokoro streaming latency"])[0]
    old.add("Does Kokoro streaming cut latency?", v, 0.5, now=NOW)
    old.mark_seen([{**KOKORO, "picked": 1, "vec": v}], NOW)
    new = GoalLedger(str(tmp_path / "g.db"), emb.embedder_id)
    assert new.nearest(v) is None and len(new.read_since(NOW - DAY)) == 0
    gid, created = new.add("Does Kokoro streaming cut latency?", v, 0.5, now=NOW)
    assert created                                                       # not merged into the other model's twin
    assert [g["question"] for g in new.goals((OPEN,))] == ["Does Kokoro streaming cut latency?"] * 2


# ---- reading deeper, keeping the list short --------------------------------------------------------------------
def test_a_thin_item_gets_its_page_read_and_the_finding_is_remembered(world):
    cfg, emb, tree, led = world
    thin = feeds._item("ToolScout", "tool", "llm-router", "Routes prompts across free LLM APIs (ai)",
                       "https://github.com/x/llm-router", NOW - DAY)
    llm = ScriptedLLM(answer("Which free providers does llm-router route to?",
                             finding="It routes to Groq, Cerebras and Gemini with automatic failover.",
                             lesson="Try llm-router before writing another fallback chain."))
    fetched = []
    ex = Explorer(cfg, emb, tree, led, llm_json=llm, sources=[lambda c: [thin]], clock=lambda: NOW,
                  fetch=lambda url, c: fetched.append(url) or "README: supports Groq, Cerebras, Gemini; voice-safe failover.")
    r = ex.cycle(NOW)
    assert fetched == ["https://github.com/x/llm-router"] and "PAGE: README: supports Groq" in llm.prompts[0]
    goal = tree.get(r["memory_node_id"])
    assert goal["lesson"] == ("It routes to Groq, Cerebras and Gemini with automatic failover. "
                              "So: Try llm-router before writing another fallback chain.")


def test_the_weakest_open_questions_go_dormant_beyond_the_cap(world):
    cfg, emb, tree, led = world
    for k, word in enumerate(["alpha", "bravo", "charlie", "delta"]):
        led.add(f"{word} question", emb.embed([f"{word} zulu{k}"])[0], priority=0.1 * (k + 1), now=NOW)
    llm = ScriptedLLM(answer("Can Kokoro stream?", follow_ups=["Kokoro streaming on Windows?"]))
    ex = Explorer(replace(cfg, max_open_questions=3), emb, tree, led, llm_json=llm, sources=[lambda c: [KOKORO]],
                  clock=lambda: NOW, fetch=lambda u, c: "")
    ex.cycle(NOW)
    open_q = [g["question"] for g in led.goals((OPEN,), limit=100)]
    assert len(open_q) == 3 and "alpha question" not in open_q and "bravo question" not in open_q
    assert {g["question"] for g in led.goals((DORMANT,), limit=100)} == {"alpha question", "bravo question"}


def test_page_text_reads_a_github_readme_and_skips_videos(monkeypatch):
    seen = {}

    class Resp:
        def __init__(self, body): self.body = body
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def read(self, n=-1): return self.body

    def fake_open(req, timeout=0, **kw):
        seen["url"], seen["accept"] = req.full_url, req.headers.get("Accept")
        return Resp(b"# llm-router\n\nRoutes   prompts.")
    monkeypatch.setattr(feeds, "check_public", lambda url: None)
    monkeypatch.setattr(feeds._opener, "open", fake_open)
    assert feeds.page_text("https://github.com/x/llm-router") == "# llm-router Routes prompts."
    assert seen["url"] == "https://raw.githubusercontent.com/x/llm-router/HEAD/README.md"   # no API rate limit
    monkeypatch.setattr(feeds._opener, "open",
                        lambda req, timeout=0, **kw: Resp(b"<html><script>x()</script><p>Hello <b>there</b></p></html>"))
    assert feeds.page_text("https://example.com/post") == "Hello there"
    assert feeds.page_text("https://www.youtube.com/watch?v=1") == ""


def test_page_text_only_from_the_public_web(monkeypatch):
    import urllib.request
    from core import public_web
    opened = []
    monkeypatch.setattr(feeds._opener, "open", lambda req, timeout=0, **kw: opened.append(req.full_url))
    blocked = (
        "http://127.0.0.1:5009/",
        "http://127.0.0.1:5009/api/vault/credentials/example",
        "http://localhost/x",
        "http://169.254.169.254/latest",
        "http://10.0.0.5/",
        "http://100.64.0.1/",
        "http://0.0.0.0/",
        "http://224.0.0.1/",
        "http://[::1]/",
        "http://[::ffff:127.0.0.1]/",
        "file:///etc/passwd",
    )
    for url in blocked:
        assert feeds.page_text(url) == "", url
        with pytest.raises(ValueError):
            public_web.check_public(url)
    assert opened == []
    monkeypatch.setattr(public_web.socket, "getaddrinfo",
                        lambda h, p: [(2, 1, 6, "", ("93.184.216.34", p)), (2, 1, 6, "", ("127.0.0.1", p))])
    assert feeds.page_text("https://rebind.example/") == "" and opened == []
    monkeypatch.setattr(public_web.socket, "getaddrinfo",
                        lambda h, p: [(2, 1, 6, "", ("127.0.0.1" if h == "127.0.0.1" else "93.184.216.34", p))])
    handler = public_web.PublicRedirectHandler()
    req = urllib.request.Request("https://api.github.com/repos/a/b/readme",
                                 headers={"Authorization": "Bearer secret", "Cookie": "sid=1"})
    with pytest.raises(ValueError):
        handler.redirect_request(req, None, 302, "", {}, "http://127.0.0.1:5009/")
    with pytest.raises(ValueError):
        handler.redirect_request(req, None, 302, "", {}, "file:///etc/passwd")
    pub_req = handler.redirect_request(req, None, 302, "", {}, "https://other.example/x")
    assert not pub_req.has_header("Authorization") and not pub_req.has_header("Cookie")


# ---- looking over her own questions --------------------------------------------------------------------------
def test_about_once_a_day_she_merges_drops_and_reweighs_her_questions(world):
    cfg, emb, tree, led = world
    q = {}
    for name, text in [("a", "Does Kokoro streaming cut first-word latency?"),
                       ("b", "How much does Kokoro streaming reduce latency before the first word?"),
                       ("c", "What is the best pizza topping in Naples?"),
                       ("d", "Which providers does FreeLLMAPI route to?")]:
        q[name], _ = led.add(text, emb.embed([text])[0], priority=0.5, now=NOW)
    llm = ScriptedLLM({"merge": [{"keep": q["a"], "drop": [q["b"]], "question": "How much does Kokoro streaming cut first-word latency?"}],
                       "drop": [q["c"]], "priority": {q["d"]: 0.9, q["a"]: 0.7, "made-up": 1.0},
                       "new": ["Could FreeLLMAPI replace part of my own router?"]})
    ex = Explorer(replace(cfg, review_min_open=3), emb, tree, led, llm_json=llm, sources=[lambda c: [KOKORO]],
                  clock=lambda: NOW, fetch=lambda u, c: "")
    r = ex.cycle(NOW)
    assert r["outcome"] == "review" and set(r["dropped"]) == {q["b"], q["c"]} and r["merged"] == [q["a"]]
    assert led.get(q["a"])["question"] == "How much does Kokoro streaming cut first-word latency?"
    assert led.get(q["a"])["priority"] == pytest.approx(0.7) and led.get(q["d"])["priority"] == pytest.approx(0.9)
    assert led.get(q["b"])["status"] == DROPPED and led.get(q["c"])["status"] == DROPPED
    assert "Could FreeLLMAPI replace part of my own router?" in [g["question"] for g in led.goals((OPEN,))]
    assert "Open questions:" in llm.prompts[0] and "What is the best pizza topping" in llm.prompts[0]
    # the next cycle explores instead of reviewing again the same day
    llm.answers.append(answer("Can Kokoro stream?"))
    assert ex.cycle(NOW + 600)["outcome"] in ("finding", "dead_end")


def test_a_failed_review_changes_nothing_and_waits_a_day(world):
    cfg, emb, tree, led = world
    for k in range(3):
        led.add(f"question number {k} about zebras{k}", emb.embed([f"zebras{k} question"])[0], 0.5, now=NOW)
    ex = Explorer(replace(cfg, review_min_open=3), emb, tree, led, llm_json=ScriptedLLM(None), sources=[lambda c: []],
                  clock=lambda: NOW, fetch=lambda u, c: "")
    assert ex.cycle(NOW) == {"outcome": "review", "changed": False}
    assert len(led.goals((OPEN,))) == 3 and not ex._review_due(NOW + 3600) and ex._review_due(NOW + 21 * 3600)


# ---- feelings set the pace --------------------------------------------------------------------------------
def _feel(cfg, key, ts):
    with sqlite3.connect(cfg.events_db_path) as c:
        c.execute("CREATE TABLE IF NOT EXISTS events (id INTEGER PRIMARY KEY, ts REAL, type TEXT, origin TEXT, text TEXT, ref TEXT, meta TEXT)")
        c.execute("INSERT INTO events (ts, type, origin, text, ref) VALUES (?, 'feeling', 'hindbrain', ?, ?)", (ts, key, key))


def test_eagerness_sends_her_off_sooner_and_fatigue_makes_her_rest(world):
    cfg, emb, tree, led = world
    cfg = replace(cfg, idle_minutes=10.0, rest_after_finding_min=20.0)     # how feelings scale these, not their values
    ex = Explorer(cfg, emb, tree, led, llm_json=ScriptedLLM(), sources=[lambda c: []], clock=lambda: NOW)
    _events(cfg, NOW - 6 * 60)                                       # Master spoke 6 minutes ago (idle needs 10)
    assert ex.should_explore(NOW) == (False, "Master is around")
    _feel(cfg, "eager_anticipation", NOW - 60)
    ok, why = ex.should_explore(NOW)
    assert ok and why == "free and idle (eager: eager_anticipation)"   # eager: 5 minutes is enough
    _feel(cfg, "cognitive_fatigue", NOW - 30)
    assert ex.should_explore(NOW) == (False, "Master is around (tired: cognitive_fatigue)")   # tired: waits 20 minutes
    with sqlite3.connect(cfg.events_db_path) as c:
        c.execute("DELETE FROM events WHERE origin = 'master'")
    led.log_cycle("finding", now=NOW - 30 * 60)                      # rest after a finding is 20 minutes ...
    assert ex.should_explore(NOW) == (False, "resting after finding (tired: cognitive_fatigue)")   # ... tired: 60
    _feel(cfg, "cognitive_fatigue", NOW - 7 * 3600)                  # an old feeling no longer sets the pace
    with sqlite3.connect(cfg.events_db_path) as c:
        c.execute("DELETE FROM events WHERE type = 'feeling' AND ts > ?", (NOW - 3600,))
    assert ex.drive(NOW)["pace"] is None


def test_a_run_of_empty_cycles_leaves_her_bored_and_she_wanders_further(world):
    cfg, emb, tree, led = world
    faint = item("Speech gadgets roundup", "assorted speech gadgets for the desk")
    ex = Explorer(replace(cfg, min_interest=0.5), emb, tree, led, llm_json=ScriptedLLM(answer("What is Kokoro?")),
                  sources=[lambda c: [faint]], clock=lambda: NOW, fetch=lambda u, c: "")
    from explorer.curiosity import score_items as score
    s = score([faint], emb.embed([f"{faint['title']}. {faint['body']}"]), tree, led, ex._anchors(), ex.cfg, NOW)[0]
    assert 0.25 <= s["interest"] < 0.5, s                             # too faint normally, enough when bored
    for k in range(cfg.bored_after):
        led.log_cycle("nothing_new", now=NOW - 3600 + k)
    assert ex.drive(NOW)["bored"] and ex.should_explore(NOW + 7200)[1].startswith("bored, wandering further")
    assert ex.cycle(NOW)["outcome"] in ("finding", "dead_end")


def test_toolscout_repos_become_links_and_releases_are_fetched_at_most_every_few_hours(tmp_path, monkeypatch):
    assert feeds._repo_url("NVIDIA/OpenShell") == "https://github.com/NVIDIA/OpenShell"
    assert feeds._repo_url("https://example.com/x") == "https://example.com/x" and feeds._repo_url(None) == ""
    calls = []

    class Resp:
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def read(self, n=-1): return b'[{"name": "v1", "body": "new", "html_url": "u", "published_at": "2026-10-29T00:00:00Z"}]'
    monkeypatch.setattr(feeds, "check_public", lambda url: None)
    monkeypatch.setattr(feeds._opener, "open", lambda req, timeout=0, **kw: calls.append(req.full_url) or Resp())
    monkeypatch.setattr(feeds, "_release_cache", {"at": 0.0, "repos": None, "items": []})
    cfg = cfg_for(tmp_path, release_repos=["a/b"])
    assert [i["title"] for i in feeds.release_items(cfg)] == ["a/b v1"] and len(calls) == 1
    assert [i["title"] for i in feeds.release_items(cfg)] == ["a/b v1"] and len(calls) == 1      # cached


def test_the_search_key_is_read_from_the_vault_when_run_from_aether_itself():
    import subprocess
    out = subprocess.run([sys.executable, "-c", "from explorer.methods import search_key; search_key(); print('ok')"],
                         cwd=str(AETHER_DIR), capture_output=True, text=True, timeout=60)
    assert out.returncode == 0 and out.stdout.strip().endswith("ok"), out.stderr
