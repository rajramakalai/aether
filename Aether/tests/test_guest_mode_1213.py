"""Guest mode (2026-12-13): one Aether who talks with many people. Who may reach what, whose things go to whom, the
Telegram ask before a build for a guest's need, her room mark, and work felt in her one body."""
import asyncio
import time
import types

import numpy as np
import pytest
from fastapi.testclient import TestClient

from core import access


@pytest.fixture
def guests(tmp_path, monkeypatch):
    monkeypatch.setenv("AETHER_GUESTS_DB", str(tmp_path / "guests.db"))
    from core import speaker_profiles
    made = []
    monkeypatch.setattr(speaker_profiles, "get_speaker_store",
                        lambda: types.SimpleNamespace(create_guest=lambda person, name: made.append((person, name))))
    return made


def _token(link):
    return link.rsplit("#", 1)[1]


@pytest.mark.real_access
def test_who_may_reach_what(guests):
    import server
    g = access.create_guest("Maya <b>")
    assert guests == [(g["person"], "Maya <b>")]
    anon, guest = TestClient(server.app), TestClient(server.app, cookies={access.GUEST_COOKIE: _token(g["link"])})

    assert anon.get("/api/aether/memories").status_code == 401
    assert anon.get("/").status_code == 200 and "AETHER_GUEST" not in anon.get("/").text      # the short note
    assert guest.get("/api/aether/memories").status_code == 403                               # Master's alone
    assert guest.get("/api/aether/language-mode").status_code == 200                          # part of talking
    assert guest.get("/api/aether/room/messages").status_code == 403                          # no room for guests
    page = guest.get("/").text
    assert 'data-role="guest"' in page and "Maya \\u003cb>" in page and "Maya <b>" not in page

    assert access.revoke_guest(g["guest_id"])
    assert guest.get("/api/aether/language-mode").status_code == 401                          # the link is dead


@pytest.mark.real_access
def test_loopback_is_internal_only_without_proxy_headers():
    def req(host, headers):
        return types.SimpleNamespace(client=types.SimpleNamespace(host=host), headers=headers, cookies={})
    assert access.who(req("127.0.0.1", {})).kind == "internal"
    assert access.who(req("127.0.0.1", {"x-real-ip": "1.2.3.4"})).kind == "anon"            # came through nginx
    assert access.who(req("10.0.0.9", {})).kind == "anon"
    assert access.allowed("internal", access.INTERNAL, "POST", "/internal/effort")
    assert not access.allowed("owner", access.INTERNAL, "GET", "/api/aether/memories")


def test_a_guest_has_daily_limits_and_master_has_none(guests):
    g = access.create_guest("Sam")
    assert [access.use(g["person"], "act") for _ in range(access.GUEST_ACTS_PER_DAY + 1)][-1] is False
    assert all(access.use("master", "act") for _ in range(10))
    [row] = access.list_guests()
    assert row["today"]["act"] == access.GUEST_ACTS_PER_DAY and row["name"] == "Sam"


def test_what_she_says_reaches_only_the_person_it_is_for():
    from core.telemetry_bus import TelemetryBus
    bus = TelemetryBus()
    mine, theirs = asyncio.Queue(), asyncio.Queue()
    bus.register_queue(mine, "master")
    bus.register_queue(theirs, "g:ab12")
    bus.emit("BACKGROUND_RESULT", {"x": 1}, to="g:ab12")
    bus.emit("THOUGHT", {"y": 2})
    assert theirs.qsize() == 1 and theirs.get_nowait()["data"] == {"x": 1}
    assert mine.qsize() == 1 and mine.get_nowait()["data"] == {"y": 2}


def test_a_lookup_is_told_and_claimed_only_by_whom_it_was_for():
    from core.bg_lookups import BackgroundLookupManager
    mgr = BackgroundLookupManager()
    job = mgr.start_background("web_search", "trains to Northside", lambda: {"output": "3 trains"}, for_whom="g:ab12")
    job.future.result(timeout=5)
    for _ in range(100):
        if mgr.snapshot_for_prompt(person="g:ab12", name="Maya")[1]:
            break
        time.sleep(0.02)
    xml, ids = mgr.snapshot_for_prompt(person="g:ab12", name="Maya")
    assert ids == [job.lookup_id] and "Maya" in xml and "3 trains" in xml
    assert mgr.snapshot_for_prompt(person="master") == ("", [])
    assert mgr.claim_proactive(job.lookup_id, person="master")["reason"] == "not_yours"
    assert mgr.claim_proactive(job.lookup_id, person="g:ab12")["spoken"] is True


def test_guests_use_shared_tools_but_never_masters_own():
    from core import instinct
    t = types.SimpleNamespace
    assert instinct.Instinct.guest_may(t(name="web_search", owner_only=False, keys=()))
    assert not instinct.Instinct.guest_may(t(name="agenttrader_portfolio", owner_only=False, keys=()))
    assert not instinct.Instinct.guest_may(t(name="springfield_weather", owner_only=True, keys=()))
    assert not instinct.Instinct.guest_may(t(name="deals", owner_only=False, keys=("swiggy-key",)))


def test_a_guests_questions_stay_theirs(tmp_path):
    from explorer.ledger import GoalLedger, ANYONE
    led = GoalLedger(str(tmp_path / "ledger.db"), embedder_id="t")
    v = np.ones(4, dtype=np.float32) / 2
    mine, _ = led.add("cheapest flights to Northside", v, 0.5)
    theirs, made = led.add("cheapest flights to Northside", v, 0.5, asked_by="g:ab12")
    assert made and theirs != mine                       # the same words from someone else are their own question
    assert [a["question"] for a in led.asks_of("g:ab12")] == ["cheapest flights to Northside"]
    assert led.asks_of("g:zz99") == []
    assert led.nearest(v, asked_by=None)[0]["goal_id"] == mine
    assert led.nearest(v, asked_by="g:ab12")[0]["goal_id"] == theirs
    assert led.nearest(v, asked_by=ANYONE) is not None


@pytest.fixture
def telegram(tmp_path, monkeypatch):
    from core import owner_ping
    sent = []
    monkeypatch.setattr(owner_ping, "STORE", tmp_path / "asks.json")
    monkeypatch.setattr(owner_ping, "_pending", {})
    monkeypatch.setattr(owner_ping, "_timers", {})
    monkeypatch.setattr(owner_ping, "_token", lambda: "t")
    monkeypatch.setattr(owner_ping, "_chat_id", lambda: "42")
    monkeypatch.setattr(owner_ping, "_start_poller", lambda: None)
    monkeypatch.setattr(owner_ping, "_send", lambda text, buttons=None: sent.append(text) or len(sent))
    went, dropped = [], []
    monkeypatch.setattr(owner_ping, "_on_go", lambda b, p, n, how: went.append((b, p, how)))
    monkeypatch.setattr(owner_ping, "_on_drop", lambda b, p, n: dropped.append((b, p)))
    monkeypatch.setattr(owner_ping, "_on_unheard", lambda b, p, n: dropped.append(("unheard", b, p)))
    monkeypatch.setattr(owner_ping, "_other_reader", False)
    yield owner_ping, sent, went, dropped
    for t in list(owner_ping._timers.values()):
        t.cancel()


def test_she_asks_master_before_building_for_a_guest(telegram):
    op, sent, went, dropped = telegram
    assert op.ask_before_build("a train-times checker", "g:ab12", "Maya")
    assert "Maya" in sent[0] and "train-times checker" in sent[0]
    [ask] = op.pending()
    op._handle({"message": {"chat": {"id": 42}, "text": "no thanks", "date": ask["asked_at"]}}, "42")
    assert dropped == [("a train-times checker", "g:ab12")] and went == [] and op.pending() == []

    assert op.ask_before_build("a bus checker", "g:ab12", "Maya")
    [ask] = op.pending()
    op._handle({"message": {"chat": {"id": 7}, "text": "yes", "date": ask["asked_at"]}}, "42")   # not his chat
    assert went == []
    assert op._resolve(ask["ask_id"], "timeout") and went == [("a bus checker", "g:ab12", "timeout")]
    assert not op._resolve(ask["ask_id"], "no")                                                 # first answer counts


def test_when_telegram_is_unreachable_the_build_is_not_held(telegram, monkeypatch):
    op = telegram[0]
    monkeypatch.setattr(op, "_send", lambda text, buttons=None: None)
    assert op.ask_before_build("a bus checker", "g:ab12", "Maya") is False and op.pending() == []


def test_her_room_mark_is_taken_out_and_posted_by_her(monkeypatch):
    from core import room_marks
    said, mark = room_marks.take_room_mark("Let me think on it. [[room: puzzled | How should one tool serve two "
                                           "people who want opposite things?]]")
    assert said == "Let me think on it." and mark["kind"] == "puzzled"
    assert room_marks.take_room_mark("Hi [[room: nonsense]] there") == ("Hi there", None)

    posted = []
    import room
    store = types.SimpleNamespace(list_messages=lambda limit: [{"sender": "aether", "ts": 9e12}] * len(posted))
    monkeypatch.setattr(room, "get_room", lambda: types.SimpleNamespace(store=store))
    monkeypatch.setattr(room, "post", lambda text, **k: posted.append((text, k)) or {"id": len(posted)})
    for _ in range(room_marks.POSTS_PER_DAY + 2):
        room_marks.post(mark)
    assert len(posted) == room_marks.POSTS_PER_DAY
    assert posted[0][1]["sender"] == "aether" and posted[0][1]["kind"] == "puzzled"


def test_work_done_for_anyone_is_felt_only_on_her_explorers_word(monkeypatch):
    import server
    from core import s2_atlas
    felt = []
    monkeypatch.setattr(s2_atlas, "_feel_effort", lambda *a, **k: felt.append((a, k)))
    note = server.EffortNote(kind="handoff", outcome="done", for_whom="g:ab12", seconds=600)
    with pytest.raises(server.HTTPException) as e:
        server.internal_effort(note, x_aether_embed_token="wrong")
    assert e.value.status_code == 403 and felt == []
    with pytest.raises(server.HTTPException) as e:
        server.internal_effort(server.EffortNote(kind="x", outcome="done"), x_aether_embed_token=server._EMBED_TOKEN)
    assert e.value.status_code == 422
    assert server.internal_effort(note, x_aether_embed_token=server._EMBED_TOKEN) == {"ok": True}
    assert felt == [(("handoff", "g:ab12", "done"), {"seconds": 600.0, "label": ""})]


@pytest.mark.real_access
def test_only_cloudauths_admin_answer_for_master_makes_the_owner(monkeypatch):
    """CloudAuth decides; X-Auth-* headers sent by the caller are never read, and any error is a no."""
    monkeypatch.setenv("AETHER_OWNER_EMAIL", "owner@example.test")
    monkeypatch.setenv("AETHER_OWNER_TOKEN_NAMES", "test-owner-token")
    monkeypatch.setattr(access, "_owner_cache", {})
    answer = {}

    def fake_get(url, headers=None, cookies=None, **k):
        if answer.get("raise"):
            raise access.requests.ConnectionError("down")
        return types.SimpleNamespace(status_code=answer.get("status", 200), headers=answer.get("headers", {}))
    monkeypatch.setattr(access.requests, "get", fake_get)

    def who(cookie="", bearer="", forged=False):
        h = {"authorization": f"Bearer {bearer}"} if bearer else {}
        if forged:
            h.update({"X-Auth-Email": "owner@example.test", "X-Auth-Role": "admin"})
        access._owner_cache.clear()
        return access.who(types.SimpleNamespace(client=types.SimpleNamespace(host="10.0.0.9"), headers=h,
                                                cookies={access.CLOUDAUTH_COOKIE: cookie} if cookie else {})).kind

    answer["headers"] = {"X-Auth-Role": "admin", "X-Auth-Email": "Owner@Example.test"}
    assert who(cookie="c") == "owner"
    assert who(forged=True) == "anon"
    answer["headers"] = {"X-Auth-Role": "viewer", "X-Auth-Email": "owner@example.test"}
    assert who(cookie="c") == "anon"
    answer["headers"] = {"X-Auth-Role": "admin", "X-Auth-Email": "friend@example.test"}
    assert who(cookie="c") == "anon"
    answer["headers"] = {"X-Auth-Role": "admin", "X-Auth-Email": "token:test-owner-token"}
    assert who(bearer="rac_x") == "owner" and who(cookie="c") == "anon"
    answer["headers"] = {"X-Auth-Role": "admin", "X-Auth-Email": "token:other"}
    assert who(bearer="rac_x") == "anon"
    answer.update(status=401, headers={"X-Auth-Role": "admin", "X-Auth-Email": "owner@example.test"})
    assert who(cookie="c") == "anon"
    answer["raise"] = True
    assert who(cookie="c") == "anon"


# ---- review fixes (2026-12-13) ----------------------------------------------------------------------------------

@pytest.mark.real_access
def test_the_invite_token_never_travels_in_a_request_line(guests):
    import server
    g = access.create_guest("Maya")
    assert "/join#" in g["link"] and "/join/" not in g["link"]
    c = TestClient(server.app)
    page = c.get("/join")
    assert page.status_code == 200 and "location.hash" in page.text and _token(g["link"]) not in page.text
    assert c.post("/join", json={"token": "not-a-token"}).status_code == 404
    assert c.get(f"/join/{_token(g['link'])}").status_code in (401, 404)          # the old path is gone
    ok = c.post("/join", json={"token": _token(g["link"])})
    assert ok.status_code == 200
    assert ok.headers["set-cookie"].startswith(f"{access.GUEST_COOKIE}={_token(g['link'])};")


def _first_frame(resp):
    async def one():
        return await resp.body_iterator.__anext__()
    return asyncio.run(one())


def test_mind_stream_shows_each_caller_the_right_view(monkeypatch):
    import server
    from mind import service as mind_service
    asked = []
    mind = types.SimpleNamespace(snapshot=lambda person=None: asked.append(person) or {"p": person})
    monkeypatch.setattr(mind_service, "enabled", lambda: True)
    monkeypatch.setattr(mind_service, "get_mind", lambda: mind)
    req = lambda w: types.SimpleNamespace(state=types.SimpleNamespace(who=w))
    guest = access.Who(kind="guest", person="g:ab12", name="Maya", guest_id="ab12")
    for w in (access.OWNER, guest, access.Who(kind="anon")):
        _first_frame(asyncio.run(server.mind_stream(request=req(w), hz=4.0)))
    assert asked == [None, "g:ab12", ""]           # his cockpit: her inner state; a guest: theirs; anyone else: common


@pytest.mark.real_access
def test_a_guests_audio_never_reaches_the_voiceprints(guests, monkeypatch):
    import server
    monkeypatch.setattr(server, "get_diarization_engine", lambda: (_ for _ in ()).throw(AssertionError("touched")))
    g = access.create_guest("Maya")
    c = TestClient(server.app, cookies={access.GUEST_COOKIE: _token(g["link"])})
    r = c.post("/api/aether/identify-speaker", content=np.zeros(16000, dtype="<f4").tobytes())
    assert r.status_code == 200
    body = r.json()
    assert body["speaker_id"] == g["person"] and body["is_owner"] is False
    assert set(body["speaker_profile"]) <= {"name", "is_master"} or not body["speaker_profile"].get("notes")


def test_masters_mark_on_a_tool_survives_a_rebuild(tmp_path):
    import json
    from explorer import tools
    p = {"name": "springfield_weather", "what": "w", "uses": "u", "domains": [], "runs_per_day": 4, "code": "x=1"}
    tools.install(p, tools_dir=tmp_path)
    meta = json.loads((tmp_path / "springfield_weather.json").read_text())
    assert "owner_only" not in meta
    meta["owner_only"] = True
    (tmp_path / "springfield_weather.json").write_text(json.dumps(meta))
    tools.install({**p, "what": "w2"}, tools_dir=tmp_path)
    again = json.loads((tmp_path / "springfield_weather.json").read_text())
    assert again["owner_only"] is True and again["what"] == "w2"


def test_her_curiosity_holds_no_guests_asks(tmp_path):
    from explorer.ledger import GoalLedger
    from core.s2_atlas import System2Atlas
    led = GoalLedger(str(tmp_path / "ledger.db"), embedder_id="t")
    v = np.ones(4, dtype=np.float32) / 2
    mine, _ = led.add("why do tides lag the moon", v, 0.5)
    theirs, _ = led.add("a divorce lawyer in Chennai", v * -1, 0.5, asked_by="g:ab12")
    s = led.summary(limit=5, asked_by=None)
    assert [g["question"] for g in s["open"]] == ["why do tides lag the moon"]
    assert len(led.summary(limit=5)["open"]) == 2                                  # the default is unchanged
    she = System2Atlas.__new__(System2Atlas)
    she.goal_ledger = led
    xml = System2Atlas._curiosity_xml(she)
    assert "tides" in xml and "lawyer" not in xml


def test_a_build_result_belongs_to_whom_it_was_for(monkeypatch):
    from core.s2_atlas import System2Atlas
    from mind import service as mind_service
    notes = []
    mind = types.SimpleNamespace(record_episode=lambda *a, **k: None,
                                 note=lambda t, o, text, ref=None, **meta: notes.append((text, meta)))
    monkeypatch.setattr(mind_service, "enabled", lambda: True)
    monkeypatch.setattr(mind_service, "get_mind", lambda: mind)
    System2Atlas._remember_tool_work("g", "a", "done", "o", told="I built northside_trains.", heard_from="g:ab12")
    System2Atlas._remember_tool_work("g", "a", "done", "o", told="I built veg_deals.")
    assert [m["person"] for _, m in notes] == ["g:ab12", "master"]


def test_a_guests_task_gets_no_one_elses_tools_or_home(monkeypatch):
    from explorer.workhorse_talk import WorkhorseTalk
    wt = WorkhorseTalk.__new__(WorkhorseTalk)
    wt._own_tools = lambda limit=15: "- veg_deals: Master wants veg deals near his home"
    task = {"brief": "cheap veg restaurants near me", "messages": []}
    theirs = wt._build_prompt(task, "which area?", "(none)", "", for_guest=True)
    his = wt._build_prompt(task, "which area?", "(none)", "")
    assert "veg_deals" not in theirs and "where Master lives" not in theirs and "invited" in theirs
    assert "veg_deals" in his and "where Master" in his


def test_when_another_program_reads_the_bot_she_does_not_build_on_silence(telegram):
    op, sent, went, dropped = telegram
    assert op.ask_before_build("a bus checker", "g:ab12", "Maya")
    [ask] = op.pending()
    op._heard_other_reader()
    assert op._resolve(ask["ask_id"], "timeout")
    assert went == [] and dropped == [("unheard", "a bus checker", "g:ab12")]
    assert "No answer" not in sent[-1] and "haven't built" in sent[-1]
