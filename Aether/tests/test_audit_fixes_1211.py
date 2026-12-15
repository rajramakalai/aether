"""Regression tests for 2026-12-11 audit fixes (A1, A2, A3, A4, A5, E1)."""
import json
import time
from types import SimpleNamespace

import numpy as np

from core import instinct as inst
from core.s2_atlas import System2Atlas
from explorer.asking import to_raise
from explorer.ledger import GoalLedger
from mind.appraiser import FastAppraiser
from mind.notes import DONE, DROPPED, OPEN, READY, STUCK, NoteBook
from mind.memory_tree import MemoryTree
from mind.two_minds import TwoMinds


class _CountingEmbedder:
    embedder_id = "test-embed-v1"
    dim = 8

    def __init__(self):
        self.calls = 0

    def embed(self, texts):
        self.calls += 1
        out = []
        for t in texts:
            v = np.zeros(self.dim, dtype=np.float32)
            for i, ch in enumerate(t.encode("utf-8")):
                v[i % self.dim] += (ch % 19) + 1.0
            v /= np.linalg.norm(v) + 1e-9
            out.append(v)
        return np.stack(out)


def test_a1_appraiser_prototype_disk_cache_skips_reembedding_on_restart(tmp_path):
    emb1 = _CountingEmbedder()
    a1 = FastAppraiser(emb1, cache_dir=tmp_path)
    p1 = a1._prototypes()
    assert emb1.calls == 1
    assert list(tmp_path.glob("appraiser_protos_*.npy"))

    emb2 = _CountingEmbedder()
    a2 = FastAppraiser(emb2, cache_dir=tmp_path)
    p2 = a2._prototypes()
    assert emb2.calls == 0, "second startup must load cached prototypes without re-embedding"
    assert np.allclose(p1, p2)


def test_e1_ask_master_rotates_past_stale_and_passed_over_moves(tmp_path):
    led = GoalLedger(str(tmp_path / "exp.db"), "test")
    now = 1_800_000_000.0
    plan = led.add_plan("systems", "", "", now)
    stale_id = led.add_move(plan, "systems", "proposal", "Old ExampleBroker Kill Switch trading API", "suspended", ["g0"], "for_master", None, now - 35 * 86400)
    fresh_id = led.add_move(plan, "systems", "missing", "Need paid Playwright cloud API key for dynamic pages", "needs account", ["g1"], "for_master", None, now - 2 * 86400)
    other_id = led.add_move(plan, "systems", "proposal", "Add GitHub proposal token rotation check", "ops", ["g2"], "for_master", None, now - 1 * 86400)

    # With conversation topic, fresh & relevant moves come ahead of 35-day-old stale move
    offered = to_raise(led, now=now, limit=2, topic_text="Can you check Playwright sandbox support?")
    assert [m["move_id"] for m in offered] == [fresh_id, other_id]
    assert stale_id not in [m["move_id"] for m in offered]

    # Pass-over cooldown via System2Atlas._note_ask rotates off after 3 unraised offers
    she = SimpleNamespace(goal_ledger=led, _asked=None, _move_offers={})
    for _ in range(3):
        cur = System2Atlas._to_raise(she, "general chat")
        assert fresh_id in [m["move_id"] for m in cur] or other_id in [m["move_id"] for m in cur]
        System2Atlas._note_ask(she, "Just chatting casually.", [{"move_id": other_id}])
    after = System2Atlas._to_raise(she, "general chat")
    assert other_id not in [m["move_id"] for m in after]


def test_a2_and_a4_spoken_correction_closes_and_paraphrase_dedup_and_retire_stale(tmp_path):
    emb = _CountingEmbedder()
    tree = MemoryTree(str(tmp_path / "tree.db"), emb)
    book = NoteBook(tree)

    # A4 paraphrase dedup on ask_master
    n1, why1 = book.add("ask_master", "Should I bring back unanswered questions about basin-level charge?", by="heartbeat")
    assert n1 and not why1
    n2, why2 = book.add("ask_master", "Should I bring back unanswered questions on basin-level charge?", by="heartbeat")
    assert n2["note_id"] == n1["note_id"] and "paraphrase" in why2

    # A2: legacy READY correction already spoken up about + legacy STUCK idea with attempts >= 3
    corr, _ = book.add("correction", "I misstated nothing else was pressing on my mind", by="chain")
    book.set_status(corr["note_id"], READY, by="spoke up", what="I told him unprompted: sorry I misstated that")
    idea, _ = book.add("idea", "Self-referential idea that went nowhere", by="chain")
    book.set_status(idea["note_id"], STUCK, by="chain", what="tried 3 times")
    with book._lock:
        import sqlite3
        with sqlite3.connect(tree.db_path) as c:
            c.execute("UPDATE notes SET attempts = 3 WHERE note_id = ?", (idea["note_id"],))

    tidied = book.retire_stale_notes()
    assert tidied["closed_corrections"] == 1
    assert tidied["dropped_stuck_ideas"] == 1
    assert book.get(corr["note_id"])["status"] == DONE
    assert book.get(idea["note_id"])["status"] == DROPPED

    # A2 live path: TwoMinds.claim closes a correction note as DONE immediately on speak-up
    corr2, _ = book.add("correction", "I gave the wrong weather hour earlier", by="chain")
    book.set_status(corr2["note_id"], READY, by="chain", what="wrong hour")
    tm = TwoMinds(
        mind=SimpleNamespace(notes=book),
        social=SimpleNamespace(spoke_up=lambda: None, directive_ts=None),
        clock=lambda: 1000.0,
    )
    tm._offers["off-1"] = {
        "offer_id": "off-1", "note_id": corr2["note_id"], "text": "Earlier I gave the wrong hour; it is 6 pm.",
        "context": "ctx", "vec": np.zeros(8, dtype=np.float32), "felt": "calm", "trace_id": "t1",
    }
    res = tm.claim("off-1", "claim")
    assert res["spoken"] is True
    assert book.get(corr2["note_id"])["status"] == DONE


def test_a3_own_tool_error_output_recorded_as_failed_and_no_literal_what_it_takes(tmp_path, monkeypatch):
    from explorer import tools as own
    (tmp_path / "nse_quote.py").write_text("def run(q, keys): return 'Enter one NSE stock symbol'", encoding="utf-8")
    (tmp_path / "nse_quote.json").write_text(json.dumps({
        "name": "nse_quote", "what": "Fetch live NSE stock price", "takes": "NSE symbol e.g. RELIANCE",
        "uses": [], "packages": [], "runs_per_day": 10,
    }), encoding="utf-8")
    db = tmp_path / "exp.db"
    GoalLedger(str(db), "test")

    # Tool returns refusal/input prompt with ok=True -> must record worked=False, answered=0!
    monkeypatch.setattr(own, "sandbox_run", lambda *a, **k: (True, "Enter one NSE stock symbol (e.g. RELIANCE)."))
    i = inst.Instinct(tools_dir=tmp_path, ledger_db_path=str(db))
    menu = i.menu()
    assert "what it takes" not in menu
    assert "NSE symbol e.g. RELIANCE" in menu
    out = i.run("my_tool:nse_quote", "full sentence")
    assert out["worked"] is False

    import sqlite3
    with sqlite3.connect(db) as c:
        row = c.execute("SELECT method, answered FROM tries ORDER BY try_id DESC LIMIT 1").fetchone()
    assert row == ("tool:nse_quote", 0)


def test_a5_start_tool_build_rejects_unnamed_and_checks_cap_synchronously(tmp_path, monkeypatch):
    from core import s2_atlas as s2_mod
    db = tmp_path / "exp.db"
    led = GoalLedger(str(db), "test")
    she = SimpleNamespace(goal_ledger=led, bg_lookups=SimpleNamespace(start_background=lambda *a, **k: (_ for _ in ()).throw(AssertionError("must not start"))))

    r1 = System2Atlas._start_tool_build(she, "unnamed")
    assert r1.get("started_in_background") is False and r1.get("refused") is True

    # Simulate daily build cap hit (cap=1, 1 proposal already in last 24h)
    led.add_proposal("p1", "need", {}, "installed", now=time.time())
    monkeypatch.setattr(s2_mod.EXPLORER_DEFAULT, "daily", lambda cap, now=None: 1)
    r2 = System2Atlas._start_tool_build(she, "Build a brand new reliable rainfall checker for Chennai")
    assert r2.get("started_in_background") is False and r2.get("refused") is True
    assert "limit" in r2.get("error", "").lower()
