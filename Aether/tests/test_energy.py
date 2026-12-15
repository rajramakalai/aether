"""Energy (design doc 09, second half): core/energy.py, read from a test call log (conftest points call_log at one)."""
import calendar
from datetime import datetime
from zoneinfo import ZoneInfo

import pytest

from core import call_log, energy

NOW = calendar.timegm((2026, 11, 9, 18, 0, 0))                         # 18:00 UTC


@pytest.fixture(autouse=True)
def on(monkeypatch):
    monkeypatch.delenv("AETHER_ENERGY", raising=False)
    monkeypatch.setattr(energy, "_last_tired", -1e18)


def call(provider, role, at, result="answered", status=200, model="m", limits=None, latency=100.0):
    call_log.log(provider=provider, role=role, result=result, model=model, at=at, http_status=status,
                 latency_ms=latency, limits=limits)


def routed(upstream, role, at, model="free-models", **kw):
    call("omniroute", role, at, model=model, limits={"x-omniroute-provider": upstream}, **kw)


def test_an_empty_log_is_unknown_and_changes_nothing():
    s = energy.state(NOW, fresh=True)
    assert s["pools"]["mental"]["energy"] is None and s["pools"]["physical"]["energy"] is None
    p = energy.pace(NOW)
    assert p["factor"] == 1.0 and not p["rest"]
    assert energy.prompt_block(NOW) == ""


def test_groq_headers_are_reported_and_full_once_their_reset_passes():
    lim = {"x-ratelimit-limit-requests": "1000", "x-ratelimit-remaining-requests": "250",
           "x-ratelimit-reset-requests": "2h0m0s"}
    call("groq", "forebrain", NOW - 60, limits=lim)
    g = next(x for x in energy.state(NOW, fresh=True)["sources"] if x["source"] == "groq")
    assert g["status"] == "reported" and g["fraction"] == pytest.approx(0.25)
    g = next(x for x in energy.state(NOW + 3 * 3600, fresh=True)["sources"] if x["source"] == "groq")
    assert g["fraction"] == 1.0


def test_openrouter_is_its_published_daily_limit_minus_what_was_counted_since_midnight_utc():
    routed("openrouter", "explorer", NOW - 19 * 3600)                 # yesterday: does not count
    for k in range(100):
        routed("openrouter", "explorer", NOW - 3600 + k)
    o = next(x for x in energy.state(NOW, fresh=True)["sources"] if x["source"] == "openrouter")
    assert o["status"] == "published" and o["used_since_reset"] == 100 and o["fraction"] == pytest.approx(0.9)


def test_a_provider_that_says_nothing_is_estimated_from_its_429s():
    day0 = NOW - 86400 - 18 * 3600 + 3600                              # 01:00 UTC yesterday
    for k in range(40):
        call("nvidia", "thought", day0 + k * 60)
    call("nvidia", "thought", day0 + 41 * 60, result="rate limited", status=429)
    for k in range(10):
        call("nvidia", "thought", NOW - 3600 + k)
    n = next(x for x in energy.state(NOW, fresh=True)["sources"] if x["source"] == "nvidia")
    assert n["status"] == "estimated" and n["limit"] == 40 and n["fraction"] == pytest.approx(0.75)


def test_a_429_since_the_reset_with_nothing_answered_after_means_nothing_left():
    call("nvidia", "thought", NOW - 600)
    call("nvidia", "thought", NOW - 300, result="rate limited", status=429)
    n = next(x for x in energy.state(NOW, fresh=True)["sources"] if x["source"] == "nvidia")
    assert n["status"] == "estimated" and n["fraction"] == 0.0


def test_unknown_providers_stay_unknown():
    call("jev", "overseer", NOW - 60)
    j = next(x for x in energy.state(NOW, fresh=True)["sources"] if x["source"] == "jev")
    assert j["status"] == "unknown" and j["fraction"] is None and j["left"] is None


def test_shared_roles_count_toward_both_pools():
    lim = {"x-ratelimit-limit-requests": "100", "x-ratelimit-remaining-requests": "40",
           "x-ratelimit-reset-requests": "5h"}
    call("groq", "decision", NOW - 60, limits=lim)
    s = energy.state(NOW, fresh=True)["pools"]
    assert s["physical"]["energy"] == pytest.approx(0.4) and s["mental"]["energy"] == pytest.approx(0.4)


def test_a_pool_mostly_on_unknown_providers_is_unknown():
    for k in range(3):
        call("jev", "overseer", NOW - 60 - k)
    routed("openrouter", "explorer", NOW - 30)
    m = energy.state(NOW, fresh=True)["pools"]["mental"]
    assert m["energy"] is None and m["known_part"] is not None and m["coverage"] == pytest.approx(0.25)


def _mental(monkeypatch, value):
    pools = {"mental": {"energy": value, "next_reset": None}, "physical": {"energy": None, "next_reset": None}}
    monkeypatch.setattr(energy, "state", lambda now=None, fresh=False: {"pools": pools})


def test_low_mental_energy_spaces_thinking_out_then_rests_it(monkeypatch):
    _mental(monkeypatch, 0.8)
    assert energy.pace()["factor"] == 1.0
    _mental(monkeypatch, 0.25)
    assert energy.pace()["factor"] == pytest.approx(2.0)
    _mental(monkeypatch, 0.05)
    assert energy.pace()["rest"]


def test_switched_off_nothing_is_paced(monkeypatch):
    _mental(monkeypatch, 0.05)
    monkeypatch.setenv("AETHER_ENERGY", "0")
    p = energy.pace()
    assert p["factor"] == 1.0 and not p["rest"]
    assert energy.prompt_block() == ""


def test_low_physical_energy_only_lets_her_say_so(monkeypatch):
    pools = {"mental": {"energy": 0.9, "next_reset": None}, "physical": {"energy": 0.1, "next_reset": NOW + 3600}}
    monkeypatch.setattr(energy, "state", lambda now=None, fresh=False: {"pools": pools})
    block = energy.prompt_block()
    assert "<my_energy>" in block and "never cut short" in block
    assert energy.pace()["factor"] == 1.0


def test_low_mental_energy_adds_a_little_fatigue_at_most_hourly(monkeypatch):
    _mental(monkeypatch, 0.2)
    got = []

    class Feel:
        def on_low_energy(self, amount, reason, mental):
            got.append((amount, mental))

    class Mind:
        feelings = Feel()

    energy.feel_low(Mind(), NOW)
    energy.feel_low(Mind(), NOW + 600)
    energy.feel_low(Mind(), NOW + 3700)
    assert got == [(energy.LOW_FATIGUE, 0.2), (energy.LOW_FATIGUE, 0.2)]


def test_gemini_refreshes_at_midnight_pacific():
    start, nxt = energy.window("pacific", NOW)
    local = datetime.fromtimestamp(nxt, ZoneInfo("America/Los_Angeles"))
    assert (local.hour, local.minute) == (0, 0) and start < NOW < nxt


def test_groq_reset_times_are_read():
    assert energy.duration_s("1m26.4s") == pytest.approx(86.4)
    assert energy.duration_s("150ms") == pytest.approx(0.15)
    assert energy.duration_s("") is None


def test_each_mode_shows_measured_routes_and_too_few_calls():
    for k in range(6):
        call("groq", "forebrain", NOW - 600 + k, model="qwen", latency=200.0)
    call("mistral", "forebrain", NOW - 60, model="nemo")
    c = energy.state(NOW, fresh=True)["modes"]["conversation"]
    assert [m["ref"] for m in c["measured"]] == ["groq:qwen"] and c["suggested_order"] == ["groq:qwen"]
    assert [m["ref"] for m in c["too_few_calls"]] == ["mistral:nemo"]
