"""What Master heard (design doc 07): her cut-off turns, as her next reply sees them."""
from core import what_master_heard as wmh
from core.s2_atlas import System2Atlas

WANTED = "Look, the build passed. But the deploy failed twice. I think the key expired."


def cut_turn(cause="speech", said="Look, the build passed.", precision="sentence", master=None, **extra):
    cut = {"cause": cause, "said": said, "unsaid": WANTED[len(said):].strip(), "precision": precision,
           "wanted": WANTED, "played_s": 1.4, "total_s": 5.0, **extra}
    if master is not None:
        cut["master"] = master
    return {"role": "assistant", "content": WANTED, "cut": cut}


def test_her_turn_reads_as_what_played():
    assert wmh.turn_text(cut_turn()) == "Look, the build passed."
    assert wmh.turn_text(cut_turn(said="")) == "(cut off before any words got out)"
    # When how much played is unknown, the whole reply stays, and the prompt says it is unknown.
    assert wmh.turn_text(cut_turn(precision="unknown", said="")) == WANTED
    assert wmh.turn_text({"role": "assistant", "content": "Hello."}) == "Hello."
    # A cut whose cause is not settled yet (the browser is still waiting for words) is not read.
    assert wmh.turn_text(cut_turn(cause="barge_in")) == WANTED


def test_the_prompt_block_has_master_wanted_said_and_interruption():
    history = [{"role": "user", "content": "How did the release go?"}, cut_turn(cause="speech"),
               {"role": "user", "content": "Wait, which build?"}]
    block = wmh.render(history)
    assert 'Master: "How did the release go?"' in block
    assert f'You wanted to say: "{WANTED}"' in block
    assert 'You actually said: "Look, the build passed."' in block
    assert "Interrupted by: Master's speech" in block
    # Felt, not a report: she is told what happened to her and left to decide.
    assert "Your voice was cut off" in block and "already knows" in block and "misunderstood" in block
    assert "(silent)" not in block


def test_noise_and_unknown_playback_are_said_plainly():
    block = wmh.render([{"role": "user", "content": "Status?"}, cut_turn(cause="noise", precision="unknown", said="")])
    assert "Interrupted by: noise, no words followed" in block
    assert "you don't know how much" in block and "About 1.4 seconds" in block
    nothing = wmh.render([{"role": "user", "content": "Status?"}, cut_turn(cause="pressed_silent", precision="none_played", said="")])
    assert "You actually said: nothing" in nothing


def test_no_cuts_no_block():
    assert wmh.render([{"role": "user", "content": "hi"}, {"role": "assistant", "content": "Hello."}]) == ""
    assert wmh.render(None) == ""


def test_repeated_noise_is_counted_until_master_speaks():
    noisy = [{"role": "user", "content": "Status?"}, cut_turn(cause="noise"),
             cut_turn(cause="noise", master=""), cut_turn(cause="broke_off", master="")]
    assert wmh.noise_in_a_row(noisy) == 3
    assert "Noise has cut you off 3 times in a row" in wmh.render(noisy)
    assert wmh.noise_in_a_row(noisy + [{"role": "user", "content": "Go on"}]) == 0
    assert wmh.noise_in_a_row([cut_turn(cause="speech")]) == 0


def test_carrying_on_by_herself_names_no_master_words_and_allows_silence():
    block = wmh.render([{"role": "user", "content": "Status?"}, cut_turn(cause="noise"), cut_turn(cause="noise", master="")],
                       after_noise=True)
    assert "Master: (nothing, you were going on by yourself)" in block
    assert wmh.SILENT in block
    assert wmh.is_silent("(silent)") and wmh.is_silent(" Silent. ") and not wmh.is_silent("As I was saying…")


def test_switch_off_leaves_everything_as_before(monkeypatch):
    monkeypatch.setattr(wmh, "WHAT_MASTER_HEARD", False)
    assert wmh.render([{"role": "user", "content": "x"}, cut_turn()]) == ""
    assert wmh.turn_text(cut_turn()) == WANTED
    assert wmh.record({"cause": "noise"})["recorded"] is False


def test_the_conversation_window_shows_what_she_actually_said(monkeypatch):
    sent = {}

    def gateway(messages, **kw):
        sent["messages"] = messages
        return {"success": True, "content": "As I was saying, the deploy failed.", "model": "m", "latency_ms": 1.0}

    monkeypatch.setattr("core.s2_atlas.call_llm_gateway", gateway)
    atlas = object.__new__(System2Atlas)
    atlas._call_llm("sys", "Which build?", True, history=[{"role": "user", "content": "How did it go?"}, cut_turn()])
    assert sent["messages"][2] == {"role": "assistant", "content": "Look, the build passed."}


def test_record_keeps_a_trace_and_a_felt_line(monkeypatch, calls_are_traced_to_a_test_store):
    noted = []

    class Mind:
        def note(self, type, origin, text, ref=None, **meta):
            noted.append((type, origin, text, ref))

    from mind import service as mind_service
    monkeypatch.setattr("core.thought_trace_store.get_thought_trace_store", lambda: calls_are_traced_to_a_test_store)
    monkeypatch.setattr(mind_service, "enabled", lambda: True)
    monkeypatch.setattr(mind_service, "get_mind", lambda: Mind())
    cut = {**cut_turn(cause="noise", master="How did it go?")["cut"], "trace_id": None}
    res = wmh.record(cut)
    assert res["recorded"] and res["carry_on"] is True
    trace = calls_are_traced_to_a_test_store.get_trace_by_id(res["trace_id"])
    assert trace is not None and "Aether wanted to say" in str(trace) and "Aether actually said" in str(trace)
    assert noted and "Master didn't hear" in noted[0][2] and "the deploy failed twice" in noted[0][2]
    assert wmh.record({**cut, "cause": "speech"})["carry_on"] is False


def test_after_noise_she_may_stay_quiet_and_nothing_is_noted_as_said(monkeypatch):
    from mind import service as mind_service
    monkeypatch.setattr(mind_service, "enabled", lambda: False)
    seen = {}

    class Engine:
        def appraise_state_of_mind(self, **kw):
            return [], [], {}

        def format_forebrain_prompt_xml(self, *a, **kw):
            return ""

    class Gate:
        def evaluate_and_route(self, text):
            raise AssertionError("no tools when carrying on by herself")

    atlas = object.__new__(System2Atlas)
    atlas.state_of_mind_engine, atlas.tool_gate = Engine(), Gate()
    atlas._waiting_xml = lambda offered: ""
    atlas._curiosity_xml = lambda: ""

    def llm(scratchpad, query, is_owner, history=None, **kw):
        seen.update(scratchpad=scratchpad, query=query, is_owner=is_owner)
        return "(silent)", "m", 1.0

    atlas._call_llm = llm
    history = [{"role": "user", "content": "How did it go?"}, cut_turn(cause="noise")]
    res = atlas.deliberate(transcript="", s1_eval={"tool_intent": "NONE"}, is_owner=False, history=history,
                           after_noise=True)
    assert res["answer"] == "" and res["stayed_quiet"] is True
    assert seen["query"] == wmh.CARRY_ON_PERCEPT and seen["is_owner"] is False
    assert "<what_master_heard>" in seen["scratchpad"] and "Interrupted by: noise" in seen["scratchpad"]
