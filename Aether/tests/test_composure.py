"""Tests for S6 Composure (shared body, per-person held feelings, slow residue, feel_effort)."""
import random
from types import SimpleNamespace

import numpy as np
import pytest

from mind.affect import BASELINE
from mind.appraiser import AppraisalLoop, FastAppraiser
from mind.chemistry import Chemistry
from mind.composure import Composure
from mind.events import Event, EventType, Origin, bears_on_the_talk
from mind.feelings import FeelingLog, Feelings
from mind.memory_tree import MemoryTree
from mind.resonance import Resonance
from mind.service import MindService
from mind.two_minds import TwoMinds


class FakeClock:
    def __init__(self, t: float = 1000.0):
        self.t = float(t)

    def __call__(self) -> float:
        return self.t

    def advance(self, dt: float) -> float:
        self.t += float(dt)
        return self.t


class FakeEmbedder:
    embedder_id = "fake-comp-v1"
    dim = 16

    def embed(self, texts):
        vecs = []
        for t in texts:
            v = np.zeros(self.dim, dtype=np.float32)
            low = (t or "").lower()
            if any(w in low for w in ("useless", "ridiculous", "irritat", "wrong", "broken", "annoy", "friction")):
                v[0] = 1.0
            elif any(w in low for w in ("warm", "thank", "love", "kind", "friend")):
                v[1] = 1.0
            elif any(w in low for w in ("calm", "settled", "fine", "shop", "hi again", "hello")):
                v[2] = 1.0
            else:
                v[3 + (abs(hash(low)) % (self.dim - 3))] = 1.0
            n = float(np.linalg.norm(v))
            vecs.append(v / n if n else v)
        return np.vstack(vecs)


def test_solo_identity_random_ops():
    clk1, clk2 = FakeClock(1000.0), FakeClock(1000.0)
    plain = Chemistry(clock=clk1)
    comp = Composure(clock=clk2, wall=clk2)
    rng = random.Random(42)
    channels = list(BASELINE.keys())
    cues = ["SAFE", "RESOLVED", "INSIGHT", "COMFORT", "REPAIRED", "OWN_ERROR"]

    for _ in range(80):
        dt = rng.choice([0.0, 0.25, 1.0, 5.0, 30.0, 120.0])
        clk1.advance(dt)
        clk2.advance(dt)
        op = rng.choice(["step", "impulse", "charge", "cue", "scale_fatigue"])
        who = rng.choice([None, "master"])
        with comp.caused_by(who):
            if op == "step":
                plain.step_time()
                comp.step_time()
            elif op == "impulse":
                imp = {rng.choice(channels): round(rng.uniform(0.05, 0.4), 3)}
                plain.inject_impulse(imp, weight=0.8)
                comp.inject_impulse(imp, weight=0.8)
            elif op == "charge":
                ch = {rng.choice(channels): round(rng.uniform(-0.1, 0.35), 3)}
                plain.add_charge(ch, 1.0)
                comp.add_charge(ch, 1.0)
            elif op == "cue":
                cue = rng.choice(cues)
                plain.apply_cue(cue)
                comp.apply_cue(cue)
            elif op == "scale_fatigue":
                plain.scale_fatigue(0.5)
                comp.scale_fatigue(0.5)

        master_view = comp.chemicals_for("master")
        for c in channels:
            assert abs(comp.chemicals[c] - plain.chemicals[c]) <= 1e-9, f"inner mismatch on {c}"
            assert abs(master_view[c] - plain.chemicals[c]) <= 1e-9, f"master view mismatch on {c}"


def test_shared_cause_reaches_every_view():
    clk = FakeClock()
    comp = Composure(clock=clk, wall=clk)
    with comp.caused_by("g:x"):
        comp.add_charge({"bonding": 0.1}, 1.0)  # create view g:x

    # Uncaused (shared) effort reaches common, master, and g:x alike.
    comp.add_charge({"fatigue": 0.20, "pride": 0.18}, 1.0)
    for view in (comp.chemicals, comp.common.chemicals, comp.chemicals_for("master"), comp.chemicals_for("g:x")):
        assert view["fatigue"] >= BASELINE["fatigue"] + 0.19
        assert view["pride"] >= BASELINE["pride"] + 0.17


def test_person_cause_stays_in_their_view_and_anonymous_gets_common():
    clk = FakeClock()
    comp = Composure(clock=clk, wall=clk)
    base_fric = comp.chemicals_for("master")["friction"]

    with comp.caused_by("g:1"):
        comp.add_charge({"friction": 0.45}, 1.0)

    assert comp.chemicals["friction"] >= base_fric + 0.40
    assert comp.chemicals_for("g:1")["friction"] >= base_fric + 0.40
    assert comp.chemicals_for("master")["friction"] == pytest.approx(base_fric, abs=1e-6)
    assert comp.chemicals_for("g:2")["friction"] == pytest.approx(base_fric, abs=1e-6)
    assert comp.chemicals_for("")["friction"] == pytest.approx(base_fric, abs=1e-6)  # anonymous -> common


def test_fatigue_is_one_body():
    clk = FakeClock()
    comp = Composure(clock=clk, wall=clk)
    with comp.caused_by("g:1"):
        comp.add_charge({"anger": 0.70, "alarm": 0.50}, 1.0)
    for _ in range(30):
        clk.advance(1.0)
        comp.step_time()

    fat_inner = comp.chemicals["fatigue"]
    assert fat_inner > BASELINE["fatigue"]
    assert comp.chemicals_for("master")["fatigue"] == pytest.approx(fat_inner, abs=1e-9)
    assert comp.chemicals_for("g:1")["fatigue"] == pytest.approx(fat_inner, abs=1e-9)
    assert comp.chemicals_for("g:2")["fatigue"] == pytest.approx(fat_inner, abs=1e-9)
    assert comp.chemicals_for("")["fatigue"] == pytest.approx(fat_inner, abs=1e-9)


def test_appraiser_window_person_attribution_and_per_basin_gap():
    clk = FakeClock()
    comp = Composure(clock=clk, wall=clk)
    emb = FakeEmbedder()
    app = FastAppraiser(emb)
    # Deterministic distribution: force cognitive_friction high whenever text contains "useless".
    orig_appraise = app.appraise
    def fake_appraise(text):
        d = {k: 0.01 for k in app.keys}
        if "useless" in text:
            d["cognitive_friction"] = 0.85
        else:
            d["equanimous_groundedness"] = 0.85
        s = sum(d.values())
        return {k: v / s for k, v in d.items()}
    app.appraise = fake_appraise

    loop = AppraisalLoop(app, comp, clock=clk)
    loop.set_window("You useless thing!", again_is_new=True, person="g:1")
    for _ in range(20):
        clk.advance(0.5)
        loop.tick()

    assert comp.chemicals_for("g:1")["friction"] > BASELINE["friction"] + 0.15
    assert comp.chemicals_for("master")["friction"] == pytest.approx(BASELINE["friction"], abs=1e-6)

    # Now inner is ALREADY at high friction from g:1; master says something irritating -> add_charge_each
    # must raise master's view using master's own gap!
    clk.advance(2500.0)  # relax expectation
    # Re-pin inner friction high via g:1 right before master speaks
    with comp.caused_by("g:1"):
        comp.add_charge({"friction": 0.70}, 1.0)
    master_before = comp.chemicals_for("master")["friction"]
    loop.set_window("You useless thing too!", again_is_new=True, person="master")
    clk.advance(0.5)
    loop.tick()
    assert comp.chemicals_for("master")["friction"] > master_before + 0.05


@pytest.mark.parametrize("gap_s,expected", [
    (600.0, 0.35 * 0.5 * (0.5 ** (600.0 / 21600.0))),       # 10 min -> ~0.172
    (1800.0, 0.35 * 0.5 * (0.5 ** (1800.0 / 21600.0))),     # 30 min -> ~0.165
    (7200.0, 0.35 * 0.5 * (0.5 ** (7200.0 / 21600.0))),     # 2 h -> ~0.139
    (86400.0, 0.35 * 0.5 * (0.5 ** (86400.0 / 21600.0))),   # 1 day -> ~0.011
])
def test_residue_return_decay(gap_s, expected):
    clk = FakeClock(1000.0)
    comp = Composure(clock=clk, wall=clk)
    comp.on_return("g:1")  # first turn records last_spoke
    with comp.caused_by("g:1"):
        comp.add_charge({"friction": 0.35}, 1.0)
    # Advance in 60s chunks so active friction decays naturally
    rem = gap_s
    while rem > 0:
        step = min(60.0, rem)
        clk.advance(step)
        comp.step_time()
        rem -= step
    comp.on_return("g:1")
    share = comp.chemicals_for("g:1")["friction"] - comp.common.chemicals["friction"]
    assert abs(share - expected) <= 0.005
    assert comp.chemicals_for("master")["friction"] - comp.common.chemicals["friction"] == pytest.approx(0.0, abs=1e-6)


def test_residue_48h_below_1_percent():
    clk = FakeClock(1000.0)
    comp = Composure(clock=clk, wall=clk)
    comp.on_return("g:1")
    with comp.caused_by("g:1"):
        comp.add_charge({"friction": 0.35}, 1.0)
    clk.advance(48 * 3600.0)
    comp.step_time()
    comp.on_return("g:1")
    share = comp.chemicals_for("g:1")["friction"] - comp.common.chemicals["friction"]
    assert share < 0.01 * 0.35


def test_no_return_within_gap_and_return_consumes_residue():
    clk = FakeClock(1000.0)
    comp = Composure(clock=clk, wall=clk)
    comp.on_return("g:1")
    with comp.caused_by("g:1"):
        comp.add_charge({"friction": 0.35}, 1.0)
    clk.advance(60.0)
    comp.step_time()
    assert comp.on_return("g:1") == {}

    # Wait 600s -> first return (~half peak)
    clk.advance(600.0)
    comp.step_time()
    r1 = comp.on_return("g:1")
    assert 0.16 <= r1.get("friction", 0.0) <= 0.18

    # Calm visit, wait another 600s -> second return is at most ~quarter of original peak
    clk.advance(600.0)
    comp.step_time()
    r2 = comp.on_return("g:1")
    assert r2.get("friction", 0.0) <= 0.35 * 0.26


def test_cue_resolves_residue():
    clk = FakeClock(1000.0)
    comp = Composure(clock=clk, wall=clk)
    comp.on_return("g:1")
    with comp.caused_by("g:1"):
        comp.add_charge({"friction": 0.40}, 1.0)
    before_r = comp.residue["g:1"]["friction"][0]
    with comp.caused_by("g:1"):
        comp.apply_cue("RESOLVED")
    after_r = comp.residue["g:1"]["friction"][0]
    assert after_r == pytest.approx(before_r * 0.70, abs=0.01)


def test_owner_and_unknown_have_no_residue():
    clk = FakeClock(1000.0)
    comp = Composure(clock=clk, wall=clk)
    for who in ("master", "unknown"):
        comp.on_return(who)
        with comp.caused_by(who):
            comp.add_charge({"friction": 0.40}, 1.0)
        clk.advance(600.0)
        comp.step_time()
        assert comp.on_return(who) == {}
        assert who not in comp.residue


def test_kept_line_privacy_and_feeling_cause_return(tmp_path, monkeypatch):
    emb = FakeEmbedder()
    monkeypatch.setattr("mind.service.get_embedder", lambda: emb)
    clk = FakeClock(1000.0)
    fake_tempo = SimpleNamespace(now=clk, dwell=lambda: None, paused=False,
                                 wall_interval=lambda s: s, state=lambda: SimpleNamespace(model_dump=lambda: {}))
    monkeypatch.setattr("mind.service.get_tempo", lambda: fake_tempo)
    monkeypatch.setattr("mind.resonance.get_tempo", lambda: fake_tempo)
    comp = Composure(clock=clk, wall=clk)
    svc = MindService(db_path=str(tmp_path / "mind.db"), llm=None, basin=comp)
    svc.loop._clock = clk
    svc.loop._t = svc.loop._window_at = clk()

    # Force appraiser to read "useless" as cognitive_friction and "hi again" as neutral.
    def fake_appraise(text):
        d = {k: 0.01 for k in svc.appraiser.keys}
        if "useless" in text:
            d["cognitive_friction"] = 0.90
        else:
            d["equanimous_groundedness"] = 0.90
        s = sum(d.values())
        return {k: v / s for k, v in d.items()}
    svc.appraiser.appraise = fake_appraise

    # Maya shouts -> friction builds in g:1 & inner, NOT master or g:2.
    svc.surface("You useless thing, fix this now!", source=EventType.USER_SPEECH, speaker="Maya", person="g:1")
    # Ensure friction is clearly dominant on inner/g:1.
    with comp.caused_by("g:1"):
        comp.add_charge({"friction": 0.50}, 1.0)
    svc.surface("You useless thing, fix this now!", source=EventType.USER_SPEECH, speaker="Maya", person="g:1")

    cause_g1 = svc.feeling_cause_for("g:1")
    assert cause_g1 is not None
    assert cause_g1["who"] == "Maya"
    assert "useless" in cause_g1["about"]

    # Master sees kept_line naming Maya, NEVER quoting her words.
    assert svc.held_elsewhere("master") is True
    line_m = svc.kept_line("master", "Master")
    assert "Maya" in line_m
    assert "useless" not in line_m

    # Another guest (g:2) sees kept_line naming NEITHER Maya NOR her words.
    assert svc.held_elsewhere("g:2") is True
    line_g2 = svc.kept_line("g:2", "Sam")
    assert "someone else" in line_g2
    assert "Maya" not in line_g2
    assert "useless" not in line_g2

    # Maya herself sees no kept_line (her view matches inner).
    assert svc.held_elsewhere("g:1") is False
    assert svc.kept_line("g:1", "Maya") == ""

    # 2 hours later, Maya says "hi again" -> residue returns, preserving original quote & setting returned=True.
    for _ in range(120):
        clk.advance(60.0)
        comp.step_time()
    # Bump residue strong enough to be dominant on return so cause stays active.
    comp.residue["g:1"]["friction"] = (0.70, clk() - 7200.0)
    comp.last_spoke["g:1"] = clk() - 7200.0
    svc.surface("hi again", source=EventType.USER_SPEECH, speaker="Maya", person="g:1")
    returned_cause = svc.feeling_cause_for("g:1")
    assert returned_cause is not None
    assert returned_cause.get("returned") is True
    assert "useless" in returned_cause["about"]
    assert "hi again" not in returned_cause["about"]


def test_stream_filters_other_persons():
    evs = [
        Event(id=1, ts=1.0, type=EventType.USER_SPEECH, origin=Origin.MASTER, text="Master hi", meta={"person": "master"}),
        Event(id=2, ts=2.0, type=EventType.SPEECH, origin=Origin.FOREBRAIN, text="Reply to master", meta={"person": "master"}),
        Event(id=3, ts=3.0, type=EventType.PERCEPT, origin=Origin.SENSOR, text="Maya shouted", meta={"person": "g:1"}),
        Event(id=4, ts=4.0, type=EventType.SPEECH, origin=Origin.FOREBRAIN, text="Reply to Maya", meta={"person": "g:1"}),
        Event(id=5, ts=5.0, type=EventType.FEELING, origin=Origin.HINDBRAIN, text="Irritated", meta={"in_talk": True, "person": "g:1"}),
        Event(id=6, ts=6.0, type=EventType.FEELING, origin=Origin.HINDBRAIN, text="Warm", meta={"in_talk": True, "person": "master"}),
    ]
    keep_m = bears_on_the_talk(lambda e: 1.0, 0.5, listener="master")
    kept_m = [e.id for e in evs if keep_m(e)]
    assert kept_m == [1, 2, 6]

    keep_g2 = bears_on_the_talk(lambda e: 1.0, 0.5, listener="g:2")
    assert [e.id for e in evs if keep_g2(e)] == []

    keep_g1 = bears_on_the_talk(lambda e: 1.0, 0.5, listener="g:1")
    assert [e.id for e in evs if keep_g1(e)] == [3, 4, 5]


def test_resonance_node_attribution(tmp_path):
    emb = FakeEmbedder()
    tree = MemoryTree(str(tmp_path / "tree.db"), emb)
    clk = FakeClock(1000.0)
    comp = Composure(clock=clk, wall=clk)
    res = Resonance(tree, comp, floor=0.3)

    tree.add_goal("useless broken printer incident", charge={"friction": 0.6}, heard_from="g:1")
    master_before = comp.chemicals_for("master")["friction"]
    res.perceive("that broken printer is annoying", allow=None, person="master")

    assert comp.chemicals_for("g:1")["friction"] > master_before + 0.05
    assert comp.chemicals_for("master")["friction"] == pytest.approx(master_before, abs=1e-6)


def test_two_minds_reads_master_view_and_master_listener_count(tmp_path, monkeypatch):
    emb = FakeEmbedder()
    monkeypatch.setattr("mind.service.get_embedder", lambda: emb)
    clk = FakeClock(1000.0)
    comp = Composure(clock=clk, wall=clk)
    svc = MindService(db_path=str(tmp_path / "mind.db"), llm=None, basin=comp)

    class FakeBus:
        def __init__(self, counts):
            self.counts = counts
        def listener_count(self, key="master"):
            return self.counts.get(key, 0)

    tm = TwoMinds(svc, bus=FakeBus({"g:1": 2, "master": 0}), clock=clk)
    tm.last_master_at = clk() - 300.0

    # Guest contrition must NOT raise master speak-up drive.
    with comp.caused_by("g:1"):
        comp.add_charge({"contrition": 0.60}, 1.0)
    assert tm._signal("contrition") == pytest.approx(0.0, abs=1e-6)

    # Even with master curiosity, gate stays closed when only g:1 is connected.
    with comp.caused_by("master"):
        comp.add_charge({"curious": 0.50}, 1.0)
    ok, why, _ = tm._gate({"drive": "curious"}, clk())
    assert ok is False
    assert "browser" in why


def test_feel_effort_shared_body_never_held(tmp_path, monkeypatch):
    emb = FakeEmbedder()
    monkeypatch.setattr("mind.service.get_embedder", lambda: emb)
    clk = FakeClock(1000.0)
    comp = Composure(clock=clk, wall=clk)
    svc = MindService(db_path=str(tmp_path / "mind.db"), llm=None, basin=comp)
    # Create guest views first
    with comp.caused_by("g:1"):
        comp.add_charge({}, 1.0)
    with comp.caused_by("g:2"):
        comp.add_charge({}, 1.0)

    fat0 = comp.chemicals["fatigue"]
    pride0 = comp.chemicals["pride"]
    moved = svc.feel_effort("build", for_whom="g:1", outcome="done", seconds=180.0, label="train schedule checker")
    assert moved.get("fatigue", 0.0) > 0.05
    assert moved.get("pride", 0.0) > 0.10
    # Everyone feels it equally, nothing is held in g:1's shadow!
    assert comp.held_from("master") == []
    for view_key in ("master", "g:1", "g:2", ""):
        v = svc.chemicals(view_key)
        assert v["fatigue"] > fat0 + 0.05
        assert v["pride"] > pride0 + 0.10
    # Shared FEELING event recorded with person=None.
    evs = [e for e in svc.events.recent(10) if e.type == EventType.FEELING]
    assert evs and evs[-1].meta.get("person") is None and evs[-1].meta.get("effort_kind") == "build"

    # Failed handoff raises shared friction & fatigue across all views.
    fric0 = comp.chemicals["friction"]
    svc.feel_effort("handoff", for_whom="g:1", outcome="failed", seconds=90.0, label="price check")
    assert svc.chemicals("master")["friction"] > fric0 + 0.05
    assert svc.chemicals("g:2")["friction"] > fric0 + 0.05
    assert comp.held_from("master") == []


def test_snapshot_respects_person_view_and_large_effort_seconds_capped(tmp_path, monkeypatch):
    emb = FakeEmbedder()
    monkeypatch.setattr("mind.service.get_embedder", lambda: emb)
    clk = FakeClock(1000.0)
    comp = Composure(clock=clk, wall=clk)
    svc = MindService(db_path=str(tmp_path / "mind.db"), llm=None, basin=comp)

    with comp.caused_by("g:1"):
        comp.add_charge({"friction": 0.45}, 1.0)
    with comp.caused_by("g:2"):
        comp.add_charge({"bonding": 0.40}, 1.0)

    snap_inner = svc.snapshot()
    snap_master = svc.snapshot(person="master")
    snap_g1 = svc.snapshot(person="g:1")
    snap_g2 = svc.snapshot(person="g:2")
    snap_anon = svc.snapshot(person="")

    assert snap_inner["chemicals"]["friction"] >= BASELINE["friction"] + 0.40
    assert snap_g1["chemicals"]["friction"] >= BASELINE["friction"] + 0.40
    assert snap_g1["chemicals"]["bonding"] == pytest.approx(BASELINE["bonding"], abs=1e-4)
    assert snap_g2["chemicals"]["bonding"] >= min(1.0, BASELINE["bonding"] + 0.25)
    assert snap_g2["chemicals"]["friction"] == pytest.approx(BASELINE["friction"], abs=1e-4)
    assert snap_master["chemicals"]["friction"] == pytest.approx(BASELINE["friction"], abs=1e-4)
    assert snap_anon["chemicals"]["friction"] == pytest.approx(BASELINE["friction"], abs=1e-4)
    assert snap_anon["chemicals"]["bonding"] == pytest.approx(BASELINE["bonding"], abs=1e-4)

    # A 3-hour (10800 s) workhorse handoff wall-wait must NOT flatten her with fatigue.
    fat_before = comp.chemicals["fatigue"]
    moved = svc.feel_effort("handoff", for_whom="g:1", outcome="done", seconds=10800.0, label="deep research")
    assert 0.08 <= moved.get("fatigue", 0.0) <= 0.16
    assert comp.chemicals["fatigue"] - fat_before <= 0.16
