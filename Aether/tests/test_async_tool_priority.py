"""Tests for natural think-aloud tag lines and Master-first non-blocking background lookup priority."""
import json
import sys
import threading
import time
from pathlib import Path
from fastapi.testclient import TestClient

AETHER_DIR = Path(__file__).resolve().parent.parent
if str(AETHER_DIR) not in sys.path:
    sys.path.insert(0, str(AETHER_DIR))

from core.bg_lookups import BackgroundLookupManager, think_aloud_lines


def test_think_aloud_uses_natural_swiggy_lines_and_preserves_model_lead_in():
    lines = think_aloud_lines("my_tool:swiggy_deal_comparer", query="veg biryani, mushroom fried rice")
    assert len(lines) == 3
    assert "swiggy" in lines[0].lower()
    assert "veg biryani" in lines[0].lower()
    assert "still" in lines[1].lower()

    # When the model itself wrote a natural lead-in before [[look: ...]], keep it verbatim (minus stage cues)
    custom = think_aloud_lines(
        "my_tool:swiggy_deal_comparer",
        query="veg biryani",
        lead_in="Hmm, let me see if the Swiggy deal app has veg biryani around here.",
    )
    assert custom[0] == "Hmm, let me see if the Swiggy deal app has veg biryani around here."


def test_quiet_master_gets_opening_and_progress_think_aloud_then_result():
    events = []
    mgr = BackgroundLookupManager(progress_thresholds=(0.05, 0.12), poll_slice_s=0.01)

    def slow_tool():
        time.sleep(0.18)
        return {"output": "Lotus Veg Veg Restaurant: Veg Biryani ₹310", "_tool": "my_tool:swiggy_deal_comparer"}

    status, res = mgr.run_interruptible(
        "my_tool:swiggy_deal_comparer",
        "veg biryani",
        slow_tool,
        transcript="check veg biryani deals",
        on_event=events.append,
    )
    assert status == "done"
    assert "Lotus Veg" in res["output"]
    stalls = [e for e in events if e["event"] == "stall"]
    assert len(stalls) >= 2
    assert stalls[0]["kind"] == "opening"
    assert stalls[1]["kind"] == "progress"


def test_master_speaking_back_preempts_lookup_to_background_and_delivers_result():
    events = []
    done_ev = threading.Event()
    finished_jobs = []
    mgr = BackgroundLookupManager(
        progress_thresholds=(5.0, 10.0),
        poll_slice_s=0.01,
        on_background_complete=lambda j: (finished_jobs.append(j), done_ev.set()),
    )

    gate = threading.Event()

    def slow_tool():
        gate.wait(timeout=2.0)
        return {"output": "Green Leaf Veg Restaurant: Mushroom Fried Rice ₹315 (40% OFF)", "_tool": "my_tool:swiggy_deal_comparer"}

    result_box = {}

    def turn1():
        result_box["out"] = mgr.run_interruptible(
            "my_tool:swiggy_deal_comparer",
            "mushroom fried rice",
            slow_tool,
            transcript="check mushroom fried rice deals",
            on_event=events.append,
        )

    th = threading.Thread(target=turn1)
    th.start()
    # Wait until Turn 1 is actively waiting on the slow tool
    deadline = time.time() + 1.0
    while not mgr.has_active_wait() and time.time() < deadline:
        time.sleep(0.01)
    assert mgr.has_active_wait()

    # Master speaks back! Preempt immediately.
    t0 = time.perf_counter()
    lid = mgr.preempt_active()
    th.join(timeout=0.5)
    preempt_ms = (time.perf_counter() - t0) * 1000
    assert lid is not None
    assert preempt_ms < 250, f"Preemption took too long: {preempt_ms:.1f}ms"
    status, job = result_box["out"]
    assert status == "backgrounded"
    assert any(e["event"] == "backgrounded" and e["lookup_id"] == lid for e in events)

    # While still running, Master's Turn 2 prompt sees status="in_progress" (never invents results)
    xml_running, ready_ids = mgr.snapshot_for_prompt()
    assert 'status="in_progress"' in xml_running
    assert "mushroom fried rice" in xml_running
    assert ready_ids == []

    # Release the background tool -> finishes in background
    gate.set()
    assert done_ev.wait(timeout=1.5)
    assert len(finished_jobs) == 1

    # Now Master's next prompt sees status="finished" with exact real data
    xml_done, ready_ids = mgr.snapshot_for_prompt()
    assert 'status="finished"' in xml_done
    assert "Green Leaf Veg Restaurant" in xml_done
    assert ready_ids == [lid]

    # Once delivered, it will not repeat on subsequent turns
    mgr.mark_delivered(ready_ids)
    xml_after, ready_after = mgr.snapshot_for_prompt()
    assert xml_after == "" and ready_after == []


def test_proactive_claim_is_atomic_and_not_now_keeps_for_next_turn():
    mgr = BackgroundLookupManager(poll_slice_s=0.01)
    gate = threading.Event()
    done_ev = threading.Event()
    mgr.on_background_complete = lambda _j: done_ev.set()

    th = threading.Thread(
        target=lambda: mgr.run_interruptible(
            "my_tool:swiggy_deal_comparer", "veg biryani",
            lambda: (gate.wait(2.0), {"output": "Lotus Veg ₹310"})[1],
        )
    )
    th.start()
    while not mgr.has_active_wait():
        time.sleep(0.01)
    lid = mgr.preempt_active()
    th.join(timeout=0.5)
    gate.set()
    assert done_ev.wait(timeout=1.5)

    # If client is busy ("not_now"), result stays available for the next turn
    r_defer = mgr.claim_proactive(lid, "not_now")
    assert r_defer["spoken"] is False
    xml, ids = mgr.snapshot_for_prompt()
    assert lid in ids and "Lotus Veg" in xml

    # First tab claiming it gets spoken=True; second claim gets spoken=False; next turn sees nothing
    assert mgr.claim_proactive(lid, "claim")["spoken"] is True
    assert mgr.claim_proactive(lid, "claim")["spoken"] is False
    assert mgr.snapshot_for_prompt() == ("", [])


def test_server_preempts_slow_stream_when_master_sends_new_turn(monkeypatch):
    import asyncio
    import server
    mgr = BackgroundLookupManager(progress_thresholds=(5.0, 10.0), poll_slice_s=0.01)
    gate = threading.Event()
    entered_wait = threading.Event()

    class FakeAtlas:
        def __init__(self):
            self.bg_lookups = mgr

        def preempt_active_lookup(self):
            return mgr.preempt_active()

        def deliberate(self, transcript="", on_event=None, **kw):
            if "biryani" in transcript:
                def slow():
                    entered_wait.set()
                    gate.wait(2.0)
                    return {"output": "Lotus Veg Veg Biryani ₹310"}
                status, res_or_job = mgr.run_interruptible(
                    "my_tool:swiggy_deal_comparer", "veg biryani", slow,
                    transcript=transcript, on_event=on_event,
                )
                if status == "backgrounded":
                    return {"answer": "", "spoken_answer": "", "backgrounded": True,
                            "lookup_id": res_or_job.lookup_id, "trace_id": None}
                return {"answer": res_or_job["output"], "trace_id": "t-slow"}
            return {"answer": "Hey! Doing great — still letting that Swiggy check run.", "trace_id": "t-fast"}

    monkeypatch.setattr(server, "s2_atlas", FakeAtlas())

    async def _run_concurrent():
        req1 = server.DeliberateRequest(transcript="check veg biryani", s1_eval={})
        req2 = server.DeliberateRequest(transcript="hey how are you doing?", s1_eval={})

        async def consume(resp):
            out = []
            async for chunk in resp.body_iterator:
                text = chunk.decode("utf-8") if isinstance(chunk, (bytes, bytearray)) else str(chunk)
                for ln in text.strip().splitlines():
                    if ln.strip():
                        out.append(json.loads(ln))
            return out

        resp1 = await server.execute_deliberation_stream(req1)
        t1 = asyncio.create_task(consume(resp1))

        # Wait until Turn 1 is actively waiting on the slow tool
        for _ in range(100):
            if entered_wait.is_set() and mgr.has_active_wait():
                break
            await asyncio.sleep(0.02)
        assert mgr.has_active_wait()

        # Master speaks back! Turn 2 must preempt Turn 1 and return immediately without waiting for gate.
        t0 = time.perf_counter()
        resp2 = await server.execute_deliberation_stream(req2)
        lines2 = await consume(resp2)
        dt2 = time.perf_counter() - t0
        lines1 = await t1
        gate.set()
        return lines1, lines2, dt2

    lines1, lines2, dt2 = asyncio.run(_run_concurrent())
    assert dt2 < 1.0, f"Master's turn was blocked for {dt2:.2f}s!"
    assert any(ev.get("event") == "backgrounded" for ev in lines1)
    assert lines2[-1]["event"] == "answer"
    assert "Doing great" in lines2[-1]["result"]["answer"]

    # Inspect /api/aether/background-lookups endpoint
    st = TestClient(server.app).get("/api/aether/background-lookups").json()
    assert "running" in st and "ready" in st


def test_two_minds_receives_tool_data_and_bg_results_as_evidence(monkeypatch):
    from core.s2_atlas import System2Atlas
    from mind import service as mind_service
    from mind import two_minds as tm_mod

    captured = {}

    class FakeTM:
        def after_reply(self, transcript, reply, note_changes, told, trace_id):
            captured["told"] = told

    class FakeMind:
        two_minds = FakeTM()

    monkeypatch.setattr(mind_service, "get_mind", lambda: FakeMind())
    monkeypatch.setattr(tm_mod, "two_minds_on", lambda: True)

    System2Atlas._after_reply_two_minds(
        transcript="check veg biryani",
        reply="Lotus Veg has Veg Biryani at ₹310.",
        note_changes=[],
        memories=[{"title": "Earlier chat", "story": "We talked about Chennai."}],
        trace_id="t99",
        tool_data={"_tool": "my_tool:swiggy_deal_comparer", "output": "Lotus Veg Veg Restaurant: Veg Biryani ₹310"},
        bg_xml='<background_lookups><lookup status="finished" query="paneer biryani">Sri Example Bhavan ₹235</lookup></background_lookups>',
    )
    assert "Lotus Veg Veg Restaurant: Veg Biryani ₹310" in captured["told"]
    assert "Sri Example Bhavan ₹235" in captured["told"]


def test_resolve_name_handles_typos_and_missing_my_tool_prefix(tmp_path):
    from core.instinct import Instinct
    from explorer import tools as own

    own.install({
        "name": "springfield_veg_deals",
        "what": "Find nearby vegetarian offers.",
        "uses": [],
        "domains": [],
        "runs_per_day": 10,
        "code": "def run(query, keys): return 'ok'\n",
    }, tools_dir=tmp_path)
    inst = Instinct(tools_dir=tmp_path)
    assert inst.resolve_name("my_tool:springfield_veg_deals") == "my_tool:springfield_veg_deals"
    assert inst.resolve_name("springfield_veg_deals") == "my_tool:springfield_veg_deals"
    assert inst.resolve_name("my_tool:sprinfgield_veg_deals") == "my_tool:springfield_veg_deals"
    assert inst.resolve_name("completely_unknown_xyz") is None
