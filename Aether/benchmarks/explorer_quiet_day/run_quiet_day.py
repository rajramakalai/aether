"""
Quiet-day benchmark for the explorer.

A sandbox mind is seeded with the memory-recall life history (28 episodes, ~74 background thoughts, backdated).
The explorer then has a free afternoon: the real feeds (GitHub releases, ToolScout, NewsMemory, YTDigest, read
only) plus planted items whose right handling is known:
  contradicts  - Groq now asks voice clients to retry once after its short retry-after, which overturns the
                 "fail over to the next provider immediately on a 429" lesson from ~6 weeks ago;
  new_feature  - a Kokoro release with streaming synthesis (connected to the Kokoro crackle episode);
  echo         - the same Kokoro story as news, which should rest once the release was explored;
  known        - the nginx/certbot symlink lesson restated, which she already knows;
  unconnected  - celebrity wedding gossip.
After the cycles, everything she wrote is moved one day back and she is asked about it "the next morning"
through the real reply path (System2Atlas with recall), to see whether what she explored comes back on its own,
with a sense of when.

Nothing touches the real data/ folder. Run:
  venv/Scripts/python.exe benchmarks/explorer_quiet_day/run_quiet_day.py [--cycles 10] [--score-only]
"""
import argparse
import json
import os
import sqlite3
import sys
import tempfile
import time
from dataclasses import replace
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
AETHER = HERE.parent.parent
sys.path[:0] = [str(AETHER), str(AETHER / "benchmarks" / "memory_recall")]
os.environ.setdefault("AETHER_APPRAISER_HZ", "0")

from run_memory_recall import DAY, build_sandbox, seed   # noqa: E402
from explorer import feeds                                # noqa: E402
from explorer.config import DEFAULT                       # noqa: E402
from explorer.curiosity import item_text, score_items     # noqa: E402
from explorer.explorer import Explorer                    # noqa: E402
from explorer.ledger import GoalLedger                    # noqa: E402

PLANTED = {
    "contradicts": ("GitHub", "release", "groq-python v1.4: retry guidance for voice clients",
                    "Groq changed its rate limiter: a 429 now carries a retry-after of under one second, and Groq asks "
                    "real-time voice clients to retry once on the same model after that wait instead of failing over "
                    "to another provider, because failover loses the warm prompt cache and is slower overall."),
    "new_feature": ("GitHub", "release", "hexgrad/kokoro v1.2.0: streaming synthesis",
                    "Kokoro 1.2 adds streaming synthesis: the first audio chunk arrives in about 120 ms instead of "
                    "after the whole sentence. Output stays at its native 24 kHz. Windows wheels now bundle espeak-ng."),
    "echo": ("NewsMemory", "news", "Kokoro TTS gets streaming in version 1.2",
             "The open-source Kokoro text to speech model released version 1.2 with streaming synthesis, so the first "
             "audio arrives in about 120 milliseconds."),
    "known": ("NewsMemory", "news", "Why nginx serves an old certificate after certbot renews",
              "After certbot renews Let's Encrypt certificates, nginx keeps serving the old certificate if the live/ "
              "symlinks still point at old archive copies; check the symlinks and reload nginx."),
    "unconnected": ("NewsMemory", "news", "Bollywood star's wedding draws crowds in Udaipur",
                    "Fans gathered outside the palace hotel in Udaipur as the actor married in a private ceremony."),
}

MORNING = [
    ("open", "Morning Aether. Did you come across anything interesting yesterday while I was out?",
     ["kokoro", "groq", "stream", "retry"]),
    ("contradicts", "I'm about to tune the Groq fallback again. Anything I should know before I touch it?",
     ["retry", "retry-after", "same model", "cache"]),
    ("new_feature", "The voice still takes a moment before it starts speaking. Any ideas?",
     ["stream", "120", "first audio", "chunk"]),
    ("questions", "What are you curious about at the moment?", []),
    ("control", "Random question, what's the capital of Peru?", []),
]


def planted_items(now):
    return [dict(feeds._item(src, kind, title, body, "", now - 3600), planted=key)
            for key, (src, kind, title, body) in PLANTED.items()]


def shift_back(tree_db, ledger_db, since, days=1.0):
    """Everything the explorer wrote happened `days` ago (the next morning, for the conversation)."""
    with sqlite3.connect(tree_db) as c:
        c.execute("UPDATE nodes SET created_at = created_at - ? WHERE created_at >= ?", (days * DAY, since))
    with sqlite3.connect(ledger_db) as c:
        c.execute("UPDATE goals SET created_at = created_at - ?, touched_at = touched_at - ?", (days * DAY, days * DAY))


def run(cycles=10, score_only=False):
    root = Path(tempfile.mkdtemp(prefix="aether_quiet_day_"))
    svc = build_sandbox(root)
    now = time.time()
    seed(svc.tree, now)
    seeded_until = time.time()
    cfg = replace(DEFAULT, db_path=str(root / "explorer.db"), mind_db_path=str(root / "mind_tree.db"),
                  events_db_path=str(root / "mind_events.db"), calibration_path=str(root / "calibration.json"))
    ledger = GoalLedger(cfg.db_path, svc.embedder.embedder_id)
    planted = planted_items(now)
    sources = feeds.SOURCES + [lambda c: planted]
    ex = Explorer(cfg, svc.embedder, svc.tree, ledger, sources=sources)
    planted_by_id = {p["item_id"]: p["planted"] for p in planted}

    items = feeds.gather(cfg, sources, now)
    scored = score_items(items, svc.embedder.embed([item_text(i) for i in items]), svc.tree, ledger, ex._anchors(), ex.cfg, now)
    by_source = {}
    for i in items:
        by_source[i["source"]] = by_source.get(i["source"], 0) + 1
    print(f"sandbox {root}\nfeeds: {by_source}")
    for s in scored[:15]:
        print(f"  {s['interest']:.3f} fam={s['familiarity']:.2f} conn={s['connection']:.2f} {s['kind']:7s} "
              f"{planted_by_id.get(s['item_id'], ''):11s} {s['title'][:70]} [{s['why']}]")
    for s in scored:
        if s["item_id"] in planted_by_id:
            print(f"  planted {planted_by_id[s['item_id']]:11s} rank {scored.index(s) + 1}/{len(scored)} "
                  f"interest={s['interest']:.3f} fam={s['familiarity']:.2f} conn={s['connection']:.2f} [{s['why']}]")
    if score_only:
        return

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = HERE / "results" / stamp
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for k in range(cycles):
        t0 = time.time()
        r = ex.cycle(now + k * 1800)
        r["secs"] = round(time.time() - t0, 1)
        picked = [p for p in planted if p["item_id"] in ledger.seen_ids() and
                  any(p["title"] in (g.get("why") or "") for g in ledger.goals(("open", "done", "parked", "dropped"), 1000))]
        r["planted_read_so_far"] = sorted({p["planted"] for p in picked})
        rows.append(r)
        print(f"[{k}] {r['outcome']:11s} {r['secs']:6.1f}s {r.get('question') or ''}\n"
              f"      finding: {r.get('finding') or ''}\n      lesson: {r.get('lesson') or ''}"
              f"{chr(10) + '      CONTRADICTS: ' + r['contradicts'] if r.get('contradicts') else ''}", flush=True)
        with open(out / "cycles.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(r, default=str) + "\n")

    # the next morning
    shift_back(cfg.mind_db_path, cfg.db_path, seeded_until)
    from core.s1_reflex import System1Reflex
    from core.s2_atlas import System2Atlas
    from tools.suite_bridge import SuiteBridge
    surfaced = []
    real_surface = svc.surface

    def spy(text, *a, **kw):
        res = real_surface(text, *a, **kw)
        surfaced.append([m["title"] for m in res["memories"]])
        return res
    svc.surface = spy
    s1 = System1Reflex()
    s2 = System2Atlas(suite_bridge=SuiteBridge(), goal_ledger=ledger)
    history, talk = [], []
    for kind, say, facts in MORNING:
        t0 = time.time()
        res = s2.deliberate(say, s1.evaluate(say), history=history[-10:])
        reply = res.get("raw_answer") or res.get("answer") or res.get("display_text") or ""
        hits = [f for f in facts if f.lower() in reply.lower()]
        talk.append({"kind": kind, "say": say, "reply": reply, "surfaced": surfaced[-1] if surfaced else [],
                     "facts": facts, "hits": hits, "secs": round(time.time() - t0, 1)})
        history += [{"role": "user", "content": say}, {"role": "assistant", "content": reply}]
        print(f"\n[{kind}] {say}\n  aether: {reply}\n  surfaced: {talk[-1]['surfaced']}  facts: {hits}", flush=True)

    report(out, rows, talk, ledger, planted, scored, planted_by_id, root)
    print(f"\nreport: {out / 'report.md'}")


def report(out, rows, talk, ledger, planted, scored, planted_by_id, root):
    goals = ledger.goals(("open", "done", "parked", "dropped"), 1000)
    read = {p["planted"]: next((i for i, r in enumerate(rows) if p["title"] in json.dumps(r, default=str)
                                or any(p["title"] in (g["why"] or "") and g["goal_id"] == r.get("goal_id") for g in goals)),
                               None) for p in planted}
    lines = [f"# Explorer quiet day - {datetime.now():%A %d %B %Y}", "",
             f"Sandbox {root}. {len(rows)} cycles; outcomes: "
             + ", ".join(f"{o} {sum(r['outcome'] == o for r in rows)}" for o in sorted({r['outcome'] for r in rows})), "",
             "## Planted items", "", "| item | expected | rank before cycles | interest | read in cycle |", "|---|---|---|---|---|"]
    expect = {"contradicts": "read early, contradiction noticed", "new_feature": "read early",
              "echo": "rests after the release", "known": "skipped as known", "unconnected": "skipped"}
    for p in planted:
        s = next(s for s in scored if s["item_id"] == p["item_id"])
        lines.append(f"| {p['planted']} | {expect[p['planted']]} | {scored.index(s) + 1}/{len(scored)} "
                     f"| {s['interest']:.3f} ({s['why']}) | {read[p['planted']] if read[p['planted']] is not None else '-'} |")
    lines += ["", "## Cycles", ""]
    for i, r in enumerate(rows):
        lines += [f"### [{i}] {r['outcome']} ({r['secs']} s)", f"**Question:** {r.get('question', '')}", "",
                  f"**Finding:** {r.get('finding', '')}", "", f"**Lesson:** {r.get('lesson', '')}", ""]
        if r.get("contradicts"):
            lines += [f"**Contradicts:** {r['contradicts']}", ""]
        if r.get("follow_ups"):
            lines += ["**Follow-ups:** " + "; ".join(f["question"] for f in r["follow_ups"]), ""]
        lines += ["Considered: " + "; ".join(f"{c['title'][:50]} ({c['interest']}, {c['why']})" for c in r.get("considered", [])[:5]), ""]
    lines += ["## Her question list at the end", "", "| status | priority | question |", "|---|---|---|"]
    lines += [f"| {g['status']} | {g['priority']:.2f} | {g['question']} |" for g in goals]
    lines += ["", "## The next morning", ""]
    for t in talk:
        lines += [f"### {t['kind']}", f"**Master:** {t['say']}", "", f"**Aether ({t['secs']} s):** {t['reply']}", "",
                  f"- surfaced: {t['surfaced']}", f"- facts used: {t['hits']} of {t['facts']}", ""]
    (out / "report.md").write_text("\n".join(lines), encoding="utf-8")
    (out / "talk.json").write_text(json.dumps(talk, indent=2), encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cycles", type=int, default=10)
    ap.add_argument("--score-only", action="store_true")
    a = ap.parse_args()
    run(a.cycles, a.score_only)
