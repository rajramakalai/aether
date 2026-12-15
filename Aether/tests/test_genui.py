"""Generative UI in her replies (core/genui.py): the block she may draw on Master's screen, and how it is checked."""
import json
import re
from pathlib import Path

import pytest

from core import genui, omniroute_client
from core.llm_routes import Routes
from shared import llm_status

AETHER = Path(__file__).resolve().parent.parent
SOURCES = '<tool_telemetry>{"requests": 1204, "share": 0.1234, "latency_s": 3.4127, "models": ["qwen", "llama"], ' \
          '"calls": [900, 304], "change": -3.2}</tool_telemetry>'


def reply(block: str, words: str = "Here is today, Master.") -> str:
    return f"{words}\n```openui\n{block}\n```"


def test_the_menu_offers_openuis_chat_parts_and_a_visual_where_it_helps():
    schema = json.loads((AETHER / "static/js/openui/schema.json").read_text(encoding="utf-8"))
    assert schema["root"] == "Card" and set(genui.components()) == set(schema["$defs"])
    # OpenUI's own pictures, forms and buttons are not on her screen.
    assert not {"Image", "ImageGallery", "Form", "Input", "Button", "Buttons"} & set(genui.components())
    menu = genui.menu()
    assert 'Steps(items: StepsItem[])' in menu and 'FollowUpItem(text: string)' in menu
    assert 'BarChart(labels: string[], series: Series[], variant?: "grouped" | "stacked"' in menu
    # An argument she does not use: left off the end, or null where a later one is used.
    assert "ListItem(title: string, subtitle?: string) —" in menu
    assert 'Callout(variant: "info" | "warning" | "error" | "success" | "neutral", title: string, description: string) —' in menu
    assert "Accordion(" not in menu and "Slice(" not in menu          # nowhere under a Card
    # A visual only where a picture really helps; her spoken words answer him on their own, and talk gets none.
    assert "When a picture would really help" in menu and "must answer him fully on their own" in menu
    assert "No block for conversation" in menu and "never read aloud" in menu and "never make figures up" in menu
    assert "no $variables" in menu and "data.x" not in menu.split("no $variables")[0]


def test_the_menus_example_is_shown_as_it_is():
    example = genui.menu().split("```openui\n")[1].split("```")[0]
    spoken, ui, note = genui.take_block(reply(example), "")
    assert note == "shown" and spoken == "Here is today, Master."
    assert ui.startswith('root = Card([CardHeader("Why the sky is blue", "Rayleigh scattering"), TextContent(')
    assert 'Callout("info", "Sunsets are red", ' in ui and 'FollowUpBlock([FollowUpItem("Why are clouds white?")' in ui


def test_a_block_from_what_she_was_given_is_shown_and_not_spoken():
    block = ('root = Card([h, bars, t])\n'
             'h = CardHeader("Groq today", "1,204 requests")\n'
             'bars = BarChart(["qwen", "llama"], [Series("Calls", [900, 304])])\n'
             't = Table([Col("Model", ["qwen", "llama"]), Col("Calls", [900, 304], "number"), Col("Share", ["12%", "-"])])')
    spoken, ui, note = genui.take_block(reply(block), SOURCES)
    assert spoken == "Here is today, Master." and note == "shown"
    # What reaches the page is the checked block, written out again.
    assert ui == ('root = Card([CardHeader("Groq today", "1,204 requests"), BarChart(["qwen", "llama"], '
                  '[Series("Calls", [900, 304])]), Table([Col("Model", ["qwen", "llama"]), Col("Calls", [900, 304], '
                  '"number"), Col("Share", ["12%", "-"])])])')
    assert genui.take_block(reply(ui), SOURCES)[1:] == (ui, "shown")


def test_a_number_she_was_not_given_throws_the_block_away():
    block = 'root = Card([BarChart(["qwen"], [Series("Calls", [1500])])])'
    spoken, ui, note = genui.take_block(reply(block), SOURCES)
    assert ui is None and spoken == "Here is today, Master."
    assert note == "dropped: 1500 is not in what she was given this turn"
    # A typed number in a chart counts with its sign: -3.2 was given, 3.2 was not.
    _, ui, note = genui.take_block(reply('root = Card([LineChart(["a"], [Series("Change", [3.2])])])'), SOURCES)
    assert ui is None and "3.2" in note


def test_rounding_percent_and_thousands_are_allowed():
    block = ('root = Card([Table([Col("What", ["Latency", "Share", "Requests"]), Col("Value", ["3.41 s", "12%", "1.2k"])]),'
             ' PieChart(["x"], [3.4])])')
    _, ui, note = genui.take_block(reply(block), SOURCES)
    assert note == "shown", note


def test_words_are_not_figures():
    # Prose parts are what she would say: numbers in them are not checked, as her spoken words are not.
    block = ('root = Card([CardHeader("Restart", "in 2 tries"), Steps([StepsItem("Wait 5 minutes", "then press it")]), '
             'TextContent("People walked on the Moon in 1969."), Callout("warning", "Twice at most", "3 tries locks it"), '
             'TagBlock(["v2", "10 s"]), FollowUpBlock([FollowUpItem("What about 5G?")])])')
    assert genui.take_block(reply(block), "")[2] == "shown"


def test_only_the_chart_with_a_made_up_figure_is_left_out_wherever_it_stands():
    block = ('root = Card([h, tabs, words])\n'
             'h = CardHeader("Groq today")\n'
             'tabs = Tabs([TabItem("real", "Calls", [BarChart(["qwen", "llama"], [Series("Calls", [900, 304])])]), '
             'TabItem("guess", "Tomorrow", [LineChart(["qwen"], [Series("Calls", [950])])])])\n'
             'words = SectionBlock([SectionItem("why", "Why", [TextContent("qwen is fastest."), '
             'Table([Col("Model", ["qwen"]), Col("Calls", [977])])])])')
    spoken, ui, note = genui.take_block(reply(block), SOURCES)
    assert note == "shown without LineChart (950); Table (977): not in what she was given this turn"
    # The tab that held only the guess goes with it; the section keeps its words.
    assert ui == ('root = Card([CardHeader("Groq today"), Tabs([TabItem("real", "Calls", [BarChart(["qwen", "llama"], '
                  '[Series("Calls", [900, 304])])])]), SectionBlock([SectionItem("why", "Why", '
                  '[TextContent("qwen is fastest.")])])])')
    assert genui.take_block(reply(ui), SOURCES)[1:] == (ui, "shown")


def test_a_pie_and_a_scatter_need_given_figures():
    pie = 'root = Card([PieChart(["qwen", "llama"], [900, {}], "donut")])'
    assert genui.take_block(reply(pie.format(304)), SOURCES)[2] == "shown"
    assert genui.take_block(reply(pie.format(300)), SOURCES)[2] == "dropped: 300 is not in what she was given this turn"
    dots = 'root = Card([ScatterChart([ScatterSeries("calls", [Point(900, {})])])])'
    assert genui.take_block(reply(dots.format(304)), SOURCES)[2] == "shown"
    assert genui.take_block(reply(dots.format(31)), SOURCES)[2].startswith("dropped: 31 is")


def test_a_statement_may_run_over_lines_and_a_string_may_hold_a_line_break():
    block = ('root = Card([\n  TextContent("a"),\n  md\n])\n'
             'md = MarkDownRenderer("**One**\n- two\n- three", "sunk")')
    _, ui, note = genui.take_block(reply(block), "")
    assert note == "shown" and ui == ('root = Card([TextContent("a"), MarkDownRenderer("**One**\\n- two\\n- three", '
                                      '"sunk")])')


def test_named_arguments_are_read_and_written_back_in_place():
    block = ('root = Card([sec, BarChart(["qwen"], [Series("Calls", [900])], xLabel="model"), t])\n'
             'sec = SectionBlock(sections=[SectionItem("a", "A", [TextContent(text="x")])], isFoldable=false)\n'
             't = Table(columns: [Col("Model", ["qwen"], type: "string")])')
    _, ui, note = genui.take_block(reply(block), SOURCES)
    assert note == "shown" and ui == ('root = Card([SectionBlock([SectionItem("a", "A", [TextContent("x")])], false), '
                                      'BarChart(["qwen"], [Series("Calls", [900])], null, "model"), '
                                      'Table([Col("Model", ["qwen"], "string")])])')


def test_openui_lines_outside_the_fence_are_never_spoken():
    answer = ('Start small.\n```openui\nroot = Card([TextContent("x")])\n```\n'
              'FollowUpBlock(items=[FollowUpItem("a")])\nmore = Steps([StepsItem("b", "c")])\n'
              'Honestly, Go is simpler. Steps (the next ones) are easy.')
    spoken, ui, note = genui.take_block(answer, "")
    assert note == "shown" and " ".join(spoken.split()) == "Start small. Honestly, Go is simpler. Steps (the next ones) are easy."


def test_true_false_and_null_where_a_signature_shows_it():
    block = ('root = Card([SectionBlock([SectionItem("a", "A", [TextContent("x")])], false), '
             'Separator(null, true)])')
    _, ui, note = genui.take_block(reply(block), "")
    assert note == "shown" and ui == ('root = Card([SectionBlock([SectionItem("a", "A", [TextContent("x")])], false), '
                                      'Separator(null, true)])')


@pytest.mark.parametrize("block, why", [
    ('root = Card([Steps()])', "Steps in Card.children[0] has no items"),
    ('root = TextContent("x")', "root must be a Card"),
    ('root = Card([Image("a cat", "https://picsum.photos/1")])', "children[0] should be one of TextContent"),
    ('root = Card([Form("f", [])])', "children[0] should be one of TextContent"),
    ('root = Card([Buttons([Button("Go")])])', "children[0] should be one of TextContent"),
    ('root = Card([ListBlock([ListItem("a", "b", {"src": "x"})])])', "unexpected '{'"),
    ('root = Card([ListBlock([ListItem("a", "b", "x.png")])])', "ListItem.image is not used on her screen"),
    ('root = Card([TextContent("look ![cat](https://example.com/c.png)")])', "would load a picture from elsewhere"),
    ('root = Card([Table([Col("a", [Image("x")])])])', "there is no Image on her screen"),
    ('root = Card([s])', "s is used but never written"),
    ('root = Card([TextContent(words="x")])', "TextContent has no argument words"),
    ('root = Card([TextContent("x", text="y")])', "TextContent.text is given twice"),
    ('root = Card([CardHeader(title="a", "b")])', "an argument without a name after title"),
    ('root = Card([TextContent($answer)])', "cannot read '$answer"),
    ('root = Card([TextContent(data.text)])', "cannot read '.text"),
    ('root = Card([BarChart(["a"], [Series("x", [1])], "pie")])', "BarChart.variant should be one of grouped, stacked"),
    ('title = "x"', "no root = Card(...) line"),
    ('root = Card([TextContent("a" "b")])', "expected , or )"),
    ('root = Card([TextContent("a\\qb")])', "cannot read the text"),
    ('root = Card([TextContent("a")]', "never closes its brackets"),
])
def test_a_block_that_does_not_read_is_dropped_with_why(block, why):
    spoken, ui, note = genui.take_block(reply(block), SOURCES)
    assert ui is None and spoken == "Here is today, Master." and note.startswith("dropped:") and why in note, note


def test_a_block_cut_off_by_the_token_cap_is_dropped():
    spoken, ui, note = genui.take_block('Here it is.\n```openui\nroot = Card([TextContent("1,2', SOURCES)
    assert spoken == "Here it is." and ui is None and note == "dropped: the block was cut off before it ended"


def test_no_block_no_note():
    assert genui.take_block("Just words, Master.", SOURCES) == ("Just words, Master.", None, None)


def test_numbers_read_as_written():
    got = [(v, w) for v, _, w in genui.numbers_in("1,234 and 1,2,3 and -3.2% and 1.2k and 12,34,567")]
    assert got == [(1234.0, "1,234"), (1.0, "1"), (2.0, "2"), (3.0, "3"), (-3.2, "-3.2%"), (1200.0, "1.2k"),
                   (1234567.0, "12,34,567")]


# ---- the gateway streams ----------------------------------------------------------------------------

class _Headers(dict):
    def get(self, k, d=None):
        return super().get(k, d)


class _Stream:
    def __init__(self, lines, content_type="text/event-stream", fail_after=None):
        self.lines, self.fail_after = lines, fail_after
        self.headers, self.status = _Headers({"Content-Type": content_type}), 200

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def __iter__(self):
        for k, line in enumerate(self.lines):
            if self.fail_after is not None and k == self.fail_after:
                raise ConnectionResetError("connection reset mid-stream")
            yield (line + "\n").encode()

    def read(self):
        return "\n".join(self.lines).encode()


def sse(*pieces, finish="stop"):
    out = [f'data: {json.dumps({"choices": [{"delta": {"content": p}, "finish_reason": None}]})}' for p in pieces]
    out.append(f'data: {json.dumps({"choices": [{"delta": {}, "finish_reason": finish}], "usage": {"completion_tokens": 3}})}')
    return out + ["data: [DONE]"]


class _Prov:
    usable, key, timeout, headers, body = True, None, None, {}, {}

    def __init__(self, urls):
        self.urls = urls


@pytest.fixture
def route(tmp_path, monkeypatch):
    def use(replies):
        path = tmp_path / "routes.json"
        path.write_text(json.dumps({"providers": {}, "routes": {"forebrain": ["groq:a", "mistral:b"]}}))
        routes = Routes(path)
        provs = {"groq": _Prov(["http://groq"]), "mistral": _Prov(["http://mistral"])}
        monkeypatch.setattr(routes, "providers", lambda: provs)
        monkeypatch.setattr(omniroute_client, "get_routes", lambda: routes)
        monkeypatch.setattr(llm_status, "STATUS_PATH", tmp_path / "status.json")
        llm_status._cache.update(mtime=None, marks={})
        monkeypatch.setattr(omniroute_client.model_health, "benched", lambda ref: None)
        monkeypatch.setattr(omniroute_client.model_health, "note", lambda *a, **k: None)
        sent = []

        def answer(req, timeout, **kw):
            body = json.loads(req.data)
            sent.append(body)
            return replies[body["model"]]

        monkeypatch.setattr(omniroute_client.urllib.request, "urlopen", answer)
        return sent
    return use


def test_a_streamed_reply_is_handed_on_piece_by_piece(route):
    sent = route({"a": _Stream(sse("Hello", " there,", " Master."))})
    pieces = []
    res, attempts = omniroute_client._gateway([{"role": "user", "content": "hi"}], 0.6, 50, 5.0, None, "forebrain",
                                              on_delta=pieces.append)
    assert sent[0]["stream"] is True
    assert pieces == ["Hello", " there,", " Master."]
    assert res["content"] == "Hello there, Master." and res["model"] == "groq:a"
    assert attempts[-1]["streamed"] is True and attempts[-1]["usage"] == {"completion_tokens": 3}


def test_a_model_that_breaks_mid_stream_is_void_and_the_next_starts_over(route):
    route({"a": _Stream(sse("Half a"), fail_after=1), "b": _Stream(sse("Whole reply."))})
    pieces = []
    res, attempts = omniroute_client._gateway([{"role": "user", "content": "hi"}], 0.6, 50, 5.0, None, "forebrain",
                                              on_delta=pieces.append)
    assert pieces == ["Half a", None, "Whole reply."]
    assert res["content"] == "Whole reply." and attempts[0]["result"] == "unreachable"


def test_a_plain_json_answer_still_reads_when_streaming_was_asked(route):
    plain = _Stream([json.dumps({"choices": [{"message": {"content": "Plain one."}, "finish_reason": "stop"}]})],
                    content_type="application/json")
    route({"a": plain})
    pieces = []
    res, _ = omniroute_client._gateway([{"role": "user", "content": "hi"}], 0.6, 50, 5.0, None, "forebrain",
                                       on_delta=pieces.append)
    assert res["content"] == "Plain one." and pieces == []


def test_without_on_delta_nothing_streams(route):
    plain = _Stream([json.dumps({"choices": [{"message": {"content": "Plain one."}, "finish_reason": "stop"}]})],
                    content_type="application/json")
    sent = route({"a": plain})
    res, _ = omniroute_client._gateway([{"role": "user", "content": "hi"}], 0.6, 50, 5.0, None, "forebrain")
    assert "stream" not in sent[0] and res["content"] == "Plain one."


def test_a_stream_past_its_time_is_a_timeout(route, monkeypatch):
    calls = []

    def clock():                    # the first model starts at 100 and its second piece comes at 200, past 105
        calls.append(1)
        return 100.0 if len(calls) <= 2 else 200.0

    route({"a": _Stream(sse("Slow", " words")), "b": _Stream(sse("Quick."))})
    monkeypatch.setattr(omniroute_client.time, "time", clock)
    pieces = []
    res, attempts = omniroute_client._gateway([{"role": "user", "content": "hi"}], 0.6, 50, 5.0, None, "forebrain",
                                              on_delta=pieces.append)
    assert attempts[0]["result"] == "unreachable" and "timed out" in attempts[0]["error"]
    assert res["content"] == "Quick." and pieces == ["Slow", None, "Quick."]


# ---- her reply path ---------------------------------------------------------------------------------

@pytest.fixture
def atlas(monkeypatch):
    """A reply turn for Master with nothing but the model stubbed out of the way."""
    from core import s2_atlas, preferences, energy
    from core.s2_atlas import System2Atlas
    from mind import service as mind_service
    monkeypatch.setattr(mind_service, "enabled", lambda: False)
    monkeypatch.setattr(preferences, "prompt_block", lambda may: "")
    monkeypatch.setattr(energy, "prompt_block", lambda: "")
    monkeypatch.setattr(s2_atlas, "GENERATIVE_UI", True)
    monkeypatch.setattr(s2_atlas, "STREAM_REPLIES", True)

    class Engine:
        def appraise_state_of_mind(self, **kw):
            return [], [], {}

        def format_forebrain_prompt_xml(self, *a, **kw):
            return ""

    class Instinct:
        def pick(self, transcript, history):
            return {}

        def menu(self):
            return ""

    class Quiet:
        def __getattr__(self, name):
            return lambda *a, **k: None

    class Prosody:
        def modulate(self, text, emotion=None, affect=None):
            return {"display_text": text, "spoken_text": text}

    a = object.__new__(System2Atlas)
    a.state_of_mind_engine, a.instinct, a.prosody_modulator = Engine(), Instinct(), Prosody()
    a.trace_store, a.telemetry_bus = Quiet(), Quiet()
    for name, fn in {"_read_reply_to_ask": lambda t: None, "_to_raise": lambda: [], "_note_book": lambda: None,
                     "_waiting_xml": lambda offered: "", "_curiosity_xml": lambda: "",
                     "_notes_xml": lambda book, may: "", "_note_ask": lambda r, offered: r,
                     "_take_note_marks": lambda r, t, may, book: (r, []),
                     "_keep_helper_promise": lambda r, t, h, d, b: (r, d, b),
                     "_guard_promise": lambda *x: []}.items():
        setattr(a, name, fn)
    return a


def test_on_her_page_she_may_draw_and_her_reply_streams(atlas):
    seen, events = {}, []

    def llm(scratchpad, query, is_owner, history=None, on_delta=None, max_tokens=None, mood=""):
        seen.update(scratchpad=scratchpad, max_tokens=max_tokens)
        on_delta("You asked about")
        on_delta(" the price.")
        return reply('root = Card([Table([Col("Today", ["4,200"])])])', "It is up, Master."), "m", 1.0

    atlas._call_llm = llm
    res = atlas.deliberate(transcript="What is the price? I read 4,200 this morning.", s1_eval={"tool_intent": "NONE"},
                           is_owner=True, on_event=events.append, screen=True)
    assert "<screen note=" in seen["scratchpad"] and seen["max_tokens"] == s2_atlas_screen_tokens()
    assert res["answer"] == "It is up, Master." and res["spoken_answer"] == "It is up, Master."
    assert res["ui"] == 'root = Card([Table([Col("Today", ["4,200"])])])' and res["ui_note"] == "shown"
    assert events == [{"event": "delta", "text": "You asked about"}, {"event": "delta", "text": " the price."}]


def s2_atlas_screen_tokens():
    from core import s2_atlas
    return s2_atlas.SCREEN_TOKENS


def test_a_made_up_figure_never_reaches_the_screen(atlas):
    made_up = reply('root = Card([Table([Col("Today", ["5,100"])])])', "It is up.")
    atlas._call_llm = lambda *a, **k: (made_up, "m", 1.0)
    res = atlas.deliberate(transcript="What is the price?", s1_eval={"tool_intent": "NONE"}, is_owner=True, screen=True)
    assert res["ui"] is None and res["answer"] == "It is up."
    assert res["ui_note"] == "dropped: 5,100 is not in what she was given this turn"


def test_no_screen_no_menu_and_the_old_cap(atlas):
    seen = {}

    def llm(scratchpad, query, is_owner, history=None, on_delta=None, max_tokens=None, mood=""):
        seen.update(scratchpad=scratchpad, max_tokens=max_tokens, on_delta=on_delta)
        return "Hello, Master.", "m", 1.0

    atlas._call_llm = llm
    res = atlas.deliberate(transcript="Hello", s1_eval={"tool_intent": "NONE"}, is_owner=True)
    assert "<screen" not in seen["scratchpad"] and seen["max_tokens"] == 600 and seen["on_delta"] is None
    assert res["ui"] is None and res["ui_note"] is None
    # Someone else on the page is not offered the screen.
    atlas.deliberate(transcript="Hello", s1_eval={"tool_intent": "NONE"}, is_owner=False, screen=True)
    assert "<screen" not in seen["scratchpad"]
