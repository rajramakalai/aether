"""Her instinct for tools (core/instinct.py): a small model's pick runs only when it is sure enough for what the tool
costs, a short follow-up is read with what came before it, and the reply model reaches for a tool by a mark."""
import sqlite3
import time

from core import instinct as inst


class FakeNeedle:
    def __init__(self, picks):
        self.picks, self.heard = picks, []

    def complete(self, text, max_new_tokens=96):
        self.heard.append(text)
        return self.picks.get(text, {"function_calls": [], "confidence": 0.9})


class FakeBridge:
    def get_news_briefing(self, max_items=5):
        return {"items": ["a"]}

    def search_toolscout(self, query, limit=5):
        return {"rows": [query]}

    def get_agenttrader_telemetry(self):
        return {"capital": 1}

    def get_remote_compute_vault(self):
        return {"sandboxes": []}


def her(picks, delegate=None, tmp_path=None):
    engine = FakeNeedle(picks)
    i = inst.Instinct(suite_bridge=FakeBridge(), delegate=delegate, tools_dir=tmp_path,
                      engine_factory=lambda schemas: engine)
    return i, engine


def call(name, conf, **args):
    return {"function_calls": [{"name": name, "arguments": args}], "confidence": conf}


def test_a_lookup_runs_only_when_needle_is_sure_enough_for_what_it_costs(tmp_path):
    i, _ = her({"what is new in toolscout": call("toolscout_search", 0.5, query="new tools"),
                "joke please": call("web_search", 0.15, query="joke"),
                "anthropic ipo news": call("web_search", 0.6, query="Anthropic IPO")}, tmp_path=tmp_path)
    assert i.pick("what is new in toolscout")["tool"] == "toolscout_search"
    weak = i.pick("joke please")
    assert weak["tool"] is None and weak["considered"] == "web_search"
    strong = i.pick("anthropic ipo news")
    assert strong["tool"] == "web_search" and strong["query"] == "Anthropic IPO"


def test_a_helper_never_comes_from_instinct_alone(tmp_path):
    i, _ = her({"go research this": call("hand_to_helper", 0.99, query="x")}, delegate=lambda q: {}, tmp_path=tmp_path)
    assert i.pick("go research this")["tool"] is None and "hand_to_helper" in i.tools


def test_a_short_follow_up_is_read_with_his_line_before_it(tmp_path):
    i, engine = her({}, tmp_path=tmp_path)
    history = [{"role": "user", "content": "What have you found out lately?"},
               {"role": "assistant", "content": "About my code..."},
               {"role": "user", "content": "I mean about the world"}]
    i.pick("I mean about the world", history)
    assert engine.heard[-1] == "What have you found out lately? I mean about the world"
    long = "please tell me everything you know about the newest open source speech models this month"
    assert i.heard(long, history) == long


def test_a_short_line_long_after_his_last_is_read_on_its_own(tmp_path):
    i, _ = her({}, tmp_path=tmp_path)
    t = 1_796_000_000_000                       # the page's timestamps are milliseconds
    history = [{"role": "user", "content": "What did you learn today?", "timestamp": t},
               {"role": "assistant", "content": "Not much.", "timestamp": t + 3_000},
               {"role": "user", "content": "hi", "timestamp": t + 72 * 60_000}]
    assert i.heard("hi", history) == "hi"
    history[-1]["timestamp"] = t + 60_000
    assert i.heard("hi", history) == "What did you learn today? hi"


def test_a_tool_that_breaks_says_so_and_names_itself(tmp_path):
    i, _ = her({}, tmp_path=tmp_path)
    i.tools["toolscout_search"].run = lambda q: 1 / 0
    out = i.run("toolscout_search", "x")
    assert out["_tool"] == "toolscout_search" and "ZeroDivisionError" in out["error"]
    assert i.run("nothing_here", "x")["error"] == "I have no tool called nothing_here"


def test_each_tool_says_what_it_is_doing(tmp_path):
    i, _ = her({}, tmp_path=tmp_path)
    assert i.stall("ytdigest_search") == "Let me check YTDigest." and i.stall("unknown") == "Let me check."
    assert "- recent_findings:" in i.menu() and "- web_search:" in i.menu()


def test_the_reply_reaches_for_a_tool_with_a_mark():
    clean, reach = inst.take_reach("Let me look. [[look: ytdigest_search | Gemini 3.8 launch]]")
    assert clean == "Let me look." and reach == ("ytdigest_search", "Gemini 3.8 launch")
    assert inst.take_reach("Just an answer.") == ("Just an answer.", None)


def test_recent_findings_puts_matching_ones_first(tmp_path):
    db = tmp_path / "explorer.db"
    with sqlite3.connect(db) as c:
        c.execute("CREATE TABLE goals (question TEXT, finding TEXT, status TEXT, aspiration TEXT, touched_at REAL)")
        now = time.time()
        c.executemany("INSERT INTO goals VALUES (?,?,?,?,?)", [
            ("What did Anthropic announce?", "An IPO filing.", "done", "systems", now - 100),
            ("Which TTS is fastest?", "Kokoro on GPU.", "done", "self", now - 10),
            ("Open question", "", "open", "self", now)])
    out = inst.recent_findings("anthropic news", db_path=str(db))
    assert [f["question"] for f in out["findings"]] == ["What did Anthropic announce?", "Which TTS is fastest?"]
    assert [f["question"] for f in inst.recent_findings("", db_path=str(db))["findings"]][0] == "Which TTS is fastest?"


def test_without_needle_nothing_runs_on_instinct(tmp_path):
    def broken(schemas):
        raise ImportError("no needle")
    i = inst.Instinct(suite_bridge=FakeBridge(), tools_dir=tmp_path, engine_factory=broken)
    p = i.pick("anything")
    assert p["tool"] is None and "no instinct" in p["why"]
