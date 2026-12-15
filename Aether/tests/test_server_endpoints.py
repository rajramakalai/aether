import sys
from pathlib import Path
from fastapi.testclient import TestClient

AETHER_DIR = Path(__file__).resolve().parent.parent
if str(AETHER_DIR) not in sys.path:
    sys.path.insert(0, str(AETHER_DIR))

from server import app

def test_endpoints():
    client = TestClient(app)

    print("--- 1. Testing GET /api/aether/memories/{memory_id} ---")
    resp = client.get("/api/aether/memories")
    assert resp.status_code == 200
    mems = resp.json().get("memories", [])
    print(f"Total memories in vault: {len(mems)}")
    if mems:
        target_id = mems[0]["memory_id"]
        detail_resp = client.get(f"/api/aether/memories/{target_id}")
        assert detail_resp.status_code == 200
        data = detail_resp.json()
        print(f"Retrieved memory detail: ID={data['memory_id']} | Title='{data['title']}' | Mass={data['affective_mass']}")
        assert data["memory_id"] == target_id
    print("✅ Memory detail endpoint verified!")

    print("\n--- 2. Testing GET /api/aether/latest-call-telemetry?scope=heartbeat ---")
    tel_resp = client.get("/api/aether/latest-call-telemetry?scope=heartbeat")
    assert tel_resp.status_code == 200
    print(f"Telemetry scope response status: {tel_resp.status_code}")
    print("✅ Telemetry scope query verified!")

    print("\n🎉 ALL SERVER ENDPOINT TESTS PASSED!")

if __name__ == "__main__":
    test_endpoints()


class _FakeEdge:
    """One scripted Edge-TTS attempt: hang before any audio, end with none, or give audio."""
    def __init__(self, behaviour):
        self.behaviour = behaviour

    async def stream(self):
        import asyncio
        if self.behaviour == "hang":
            await asyncio.sleep(60)
        if self.behaviour == "audio":
            yield {"type": "WordBoundary"}
            yield {"type": "audio", "data": b"one"}
            yield {"type": "audio", "data": b"two"}


def _edge_attempts(*behaviours):
    left = list(behaviours)
    return lambda: _FakeEdge(left.pop(0))


def test_edge_tts_tries_again_after_a_hang(monkeypatch):
    import asyncio
    import server
    monkeypatch.setattr(server, "EDGE_FIRST_AUDIO_TIMEOUT_S", 0.05)

    async def run():
        first, rest = await server._edge_first_audio(_edge_attempts("hang", "audio"))
        return first, [c["data"] async for c in rest if c["type"] == "audio"]

    assert asyncio.run(run()) == (b"one", [b"two"])


def test_edge_tts_silence_is_a_503_not_a_minute_of_nothing(monkeypatch):
    import asyncio
    import server
    import pytest
    from fastapi import HTTPException
    monkeypatch.setattr(server, "EDGE_FIRST_AUDIO_TIMEOUT_S", 0.05)
    with pytest.raises(HTTPException) as e:
        asyncio.run(server._edge_first_audio(_edge_attempts("hang", "empty")))
    assert e.value.status_code == 503


DRAWN_BY_THE_CLIENT = {"btnCopyPrompt", "btnCopyResponse", "btnCopyThought"}   # inside the inspector's rendered detail


def test_the_cockpit_has_every_element_the_client_looks_for():
    import re
    page = (AETHER_DIR / "templates/aether.html").read_text(encoding="utf-8")
    ids = set(re.findall(r'id="([^"]+)"', page))
    client = (AETHER_DIR / "static/js/aether_client.js").read_text(encoding="utf-8")
    wanted = set(re.findall(r"getElementById\('([A-Za-z0-9_-]+)'\)", client))
    assert wanted - ids <= DRAWN_BY_THE_CLIENT, wanted - ids
    assert "<!--V1_" not in page


def test_links_between_pages_work_from_an_address_without_the_trailing_slash():
    # Cloudflare serves the cockpit at /aether as well as /aether/; relative links there lead to /mind, which is not found.
    import re
    for name in ("aether", "mind", "asks", "curiosity"):
        page = (AETHER_DIR / "templates" / f"{name}.html").read_text(encoding="utf-8")
        assert not re.findall(r'href="(?:asks|mind|curiosity|\./)"', page), name


# ---- speaking at once (2026-11-23): stall lines as they happen, and her answer sentence by sentence ---------------
def test_an_answer_is_spoken_in_sentence_sized_parts():
    import server
    parts = server.speech_parts("Yes. I found three new speech models this week, all open source. Kokoro is the "
                                "fastest on a GPU! Want the list?")
    assert parts == ["Yes.", "I found three new speech models this week, all open source.",
                     "Kokoro is the fastest on a GPU! Want the list?"]      # the first part is never made longer
    assert server.speech_parts("No full stop here") == ["No full stop here"]


def test_the_turn_streams_what_she_is_doing_before_the_answer(monkeypatch):
    import json
    import server

    class FakeAtlas:
        def deliberate(self, on_event=None, **kw):
            if on_event:
                on_event({"event": "stall", "text": "Let me check YTDigest."})
            return {"answer": "Gemini 3.8 came out on Tuesday.", "trace_id": "t1"}
    monkeypatch.setattr(server, "s2_atlas", FakeAtlas())
    r = TestClient(app).post("/api/aether/deliberate-stream", json={"transcript": "Anything on Gemini in YTDigest?",
                                                                    "s1_eval": {}})
    lines = [json.loads(x) for x in r.text.strip().splitlines()]
    assert lines[0] == {"event": "stall", "text": "Let me check YTDigest."}
    assert lines[-1]["event"] == "answer" and lines[-1]["result"]["answer"] == "Gemini 3.8 came out on Tuesday."
    plain = TestClient(app).post("/api/aether/deliberate", json={"transcript": "hi", "s1_eval": {}})
    assert plain.json()["trace_id"] == "t1"


def test_the_holding_line_promises_no_lookup():
    import server
    assert server._holding_line("check agenttrader", {"tool_intent": "AGENTTRADER_STATUS"}) == "Let me think about that."
    assert server._holding_line("I feel low", {"archetype": "EMPATHIC_INQUIRY"}) == "One moment."


def test_a_short_line_is_spoken_from_the_cache_and_a_long_answer_in_parts(monkeypatch):
    import server
    made = []

    class Edge:
        def __init__(self, text, voice, rate, pitch):
            made.append(text)
            self.text = text

        async def stream(self):
            yield {"type": "audio", "data": f"<{self.text}>".encode()}
    monkeypatch.setattr(server.edge_tts, "Communicate", Edge)
    monkeypatch.setattr(server, "_edge_cache", server.OrderedDict())
    c = TestClient(app)
    one = c.get("/api/aether/tts", params={"text": "Let me check YTDigest.", "voice": "en-US-AvaNeural"})
    again = c.get("/api/aether/tts", params={"text": "Let me check YTDigest.", "voice": "en-US-AvaNeural"})
    assert one.content == again.content == b"<Let me check YTDigest.>" and again.headers.get("X-Aether-Cached") == "1"
    assert made == ["Let me check YTDigest."]
    long = c.get("/api/aether/tts", params={"text": "I looked into it this morning, and here is what I found. "
                                                    "Two of them are free.", "voice": "en-US-AvaNeural"})
    assert long.content == b"<I looked into it this morning, and here is what I found.><Two of them are free.>"


def test_reflex_badges_only_a_handover_and_leaves_the_pick_to_the_turn(monkeypatch):
    import server

    class FakeReflex:
        def __init__(self, intent="NONE"):
            self.intent = intent

        def evaluate(self, transcript, is_owner=True):
            return {"archetype": "ACTIVE_PERCEPTUAL_LISTENING", "tool_intent": self.intent}

    monkeypatch.setattr(server, "_heartbeat_instance", None)
    monkeypatch.setattr(server, "s2_atlas", None)                # /reflex no longer picks a tool; the turn does
    # A keyword intent never ran anything, so it gets no badge ("I got bad news today" showed a news spinner).
    monkeypatch.setattr(server, "s1_reflex", FakeReflex("NEWSMEMORY_BRIEFING"))
    history = [{"role": "user", "content": "I got bad news today"}]   # what an open page still sends is ignored
    r = TestClient(app).post("/api/aether/reflex", json={"transcript": "I got bad news today",
                                                         "history": history}).json()
    assert r["tool_intent"] == "NONE"
    assert r["reflex_filler"] == "Let me think about that." and r["filler_now"] is False

    monkeypatch.setattr(server, "s1_reflex", FakeReflex("DELEGATE_TASK"))
    r = TestClient(app).post("/api/aether/reflex", json={"transcript": "have a helper build it"}).json()
    assert r["tool_intent"] == "DELEGATE_TASK"
    assert r["reflex_filler"] == "I'll hand this to a helper." and r["filler_now"] is True
