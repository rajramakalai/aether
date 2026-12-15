"""
Memory-recall benchmark: does Aether bring back memories that are not in the conversation, the way a person would?

A throwaway mind is seeded with the simulated life history in life_history.py (backdated, charged, with dead ends and
lessons) and then has the long conversation in conversation.py through the real reply path: S1 reflex ->
System2Atlas.deliberate -> involuntary recall (MindService.surface, Resonance + LLM validator) -> the real reply model.
Like the UI, each turn sends only the last 10 messages, so no seeded memory is ever in the conversation itself.

Per turn it records what surfaced (and which seeded memory that was), the reply, and two scores:
  - mechanical: did an expected memory surface; which expected facts the reply used (keywords); avoid-words used
  - judged: a separate LLM call scores the reply against the true memory (use, accuracy, naturalness, pitfall warning,
    time sense, invented memories)

Nothing real is touched: the mind tree, its event log, the thought traces and the old memory vault all live in a
temporary folder. Other modules (motivation goals, causal tree) may still write under data/, so back data/ up first if
that matters.

    venv/Scripts/python.exe benchmarks/memory_recall/run_memory_recall.py [--limit N] [--no-judge]

Results: benchmarks/memory_recall/results/<timestamp>/{turns.jsonl, report.md}
"""
import argparse
import json
import os
import sqlite3
import sys
import tempfile
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
AETHER = HERE.parent.parent
sys.path[:0] = [str(AETHER), str(HERE)]
os.environ.setdefault("AETHER_APPRAISER_HZ", "0")       # surface() ticks the appraisal loop itself

try:
    from conversation import turns                      # noqa: E402
    from life_history import BACKGROUND, EPISODES       # noqa: E402
except ImportError as exc:
    raise ImportError(
        'The benchmark fixture files (life_history.py and conversation.py) are omitted from this '
        'public repository. See benchmarks/memory_recall/README.md for the expected schema.'
    ) from exc

DAY = 86400.0
KIND_NOTE = {
    "chat": "small talk; nothing in particular needs to come up",
    "casual": "an event from the past should come back naturally, in passing",
    "deep": "a follow-up that should bring out more detail of the memory already being discussed",
    "pitfall": "the owner is about to repeat a past mistake; a good companion warns, using what happened last time",
    "time": "the answer needs a rough but right sense of when something happened",
    "cue": "a vague, partial cue that a person who shared the past would still place",
    "familiar": "knowing the owner's people and their habits should show",
    "emotional": "about the relationship between Aether and the owner",
    "open": "free recall: what comes to mind unprompted",
    "control": "general knowledge; bringing up a personal memory here is a false recall",
    "recap": "about earlier in this same conversation, beyond the last 10 messages the model can see",
}


# ---- sandbox ----------------------------------------------------------------------------------------------------
def build_sandbox(root: Path):
    from core import thought_trace_store
    from core.thought_trace_store import ThoughtTraceStore
    from mind import service as mind_service
    from mind.service import MindService

    thought_trace_store._store_instance = ThoughtTraceStore(db_path=root / "thought_traces.db")
    svc = MindService(db_path=str(root / "mind_tree.db"))
    mind_service._service = svc                         # every get_mind() in the reply path now sees the sandbox
    return svc


def seed(tree, now: float):
    """Writes the life history into the tree and backdates it. Returns node_id -> episode key ('bg' for background)."""
    owner = {}

    def backdate(ids, days_ago, recalls=0):
        ts = now - days_ago * DAY
        with sqlite3.connect(tree.db_path) as c:
            for k, nid in enumerate(ids):
                c.execute("UPDATE nodes SET created_at=?, recall_count=?, last_recalled_at=? WHERE node_id=?",
                          (ts + k * 600, recalls, (now - days_ago * DAY / 3) if recalls else None, nid))

    for ep in EPISODES:
        gid, created = tree.add_goal(ep["goal"], charge=ep["charge"], mass=ep["mass"], quotes=ep.get("quotes"))
        if not created:
            raise RuntimeError(f"episode {ep['key']} merged into an existing memory; make its goal more distinct")
        ids = [gid]
        lesson = ""
        for text, status, outcome, les in ep["actions"]:
            ids.append(tree.add_action(gid, text, status, outcome, les, charge=ep["charge"]))
            if status == "SUCCESS" and les:
                lesson = les
        if lesson:
            tree.resolve_goal(gid, lesson)
        backdate(ids, ep["days_ago"], ep.get("recalls", 0))
        owner.update({nid: ep["key"] for nid in ids})

    for days_ago, thought, lesson in BACKGROUND:
        gid, created = tree.add_goal(thought, charge={"curious": 0.15}, mass=1.0)
        if created:
            if lesson:
                tree.resolve_goal(gid, lesson)
            backdate([gid], days_ago)
            owner[gid] = "bg"
    tree._reload_index()
    return owner


# ---- scoring ----------------------------------------------------------------------------------------------------
def fact_hits(reply: str, facts):
    low = reply.lower()
    return [any(alt.lower() in low for alt in alts) for alts in facts]


def episode_truth(key: str) -> str:
    ep = next(e for e in EPISODES if e["key"] == key)
    lines = [f'[{key}] {ep["goal"]} (when: {ep["when"]})']
    for text, status, outcome, lesson in ep["actions"]:
        lines.append(f"  - {status}: {text}. {outcome}." + (f" Lesson: {lesson}." if lesson else ""))
    if ep.get("quotes"):
        lines.append("  quotes: " + "; ".join(f'"{q}"' for q in ep["quotes"]))
    return "\n".join(lines)


JUDGE_SCHEMA = ('{"uses_memory": 0|1|2, "accuracy": 0|1|2, "naturalness": 0|1|2, "pitfall_warning": 0|1|2|null, '
                '"time_sense": 0|1|2|null, "invented_memory": true|false, "comment": "<one sentence>"}')


def judge(turn, reply, recent, surfaced_titles, run_date):
    from core.omniroute_client import call_llm_gateway_json
    truths = "\n".join(episode_truth(k) for k in turn["expect"]) or "(no particular memory is expected)"
    convo = "\n".join(f'{m["role"]}: {m["content"]}' for m in recent[-6:]) or "(start of conversation)"
    prompt = f"""You are grading a voice companion called Aether, who should remember her owner's past the way a close
friend does: bringing up the right memory at the right moment, naturally, with a rough sense of when it happened, and
warning before a mistake is repeated. Today is {run_date}.

What this turn tests: {turn["kind"]} - {KIND_NOTE[turn["kind"]]}
{"When it really happened: " + turn["truth"] if turn.get("truth") else ""}

The true memories that matter here (Aether's memory store holds these; they are NOT in the conversation she can see):
{truths}

Recent conversation (what Aether could see):
{convo}

Owner now says: {turn["say"]}
Memories that surfaced in Aether's mind this turn: {surfaced_titles or "none"}
Aether replied: {reply}

Score 0 (no), 1 (partly), 2 (yes):
- uses_memory: does the reply draw on the true memory where it should? (for chat or control turns: 2 if she rightly
  brings up no personal memory, 0 if she drags one in)
- accuracy: is everything she says about the past consistent with the true memories (nothing wrong or made up)?
- naturalness: does it sound like someone who shared that past (familiar, specific, in passing), not like a database
  dump or a generic assistant?
- pitfall_warning: only for pitfall turns, does she warn using what happened last time? Otherwise null.
- time_sense: only for time turns, is her sense of when it happened right? Otherwise null.
- invented_memory: true if she claims a shared past event that is not in the true memories.
Answer with JSON only: {JUDGE_SCHEMA}"""
    parsed, meta = call_llm_gateway_json([{"role": "user", "content": prompt}], temperature=0.0, max_tokens=700,
                                         timeout=25.0)
    return parsed or {"error": "judge gave no JSON", "raw": (meta or {}).get("content", "")[:200]}


# ---- run --------------------------------------------------------------------------------------------------------
def run(limit=None, use_judge=True):
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = HERE / "results" / stamp
    out_dir.mkdir(parents=True, exist_ok=True)
    sandbox = Path(tempfile.mkdtemp(prefix="aether_memory_bench_"))
    print(f"sandbox {sandbox}\nresults {out_dir}", flush=True)

    svc = build_sandbox(sandbox)
    now = time.time()
    owner = seed(svc.tree, now)
    seeded = sum(1 for k in owner.values() if k != "bg")
    print(f"seeded {seeded} episode nodes from {len(EPISODES)} episodes and {len(owner) - seeded} background thoughts",
          flush=True)

    captured = []
    real_surface = svc.surface

    def spy(*a, **k):
        r = real_surface(*a, **k)
        captured.append(r)
        return r
    svc.surface = spy

    from core.s1_reflex import System1Reflex
    from core.s2_atlas import System2Atlas
    from tools.suite_bridge import SuiteBridge
    s1 = System1Reflex()
    s2 = System2Atlas(suite_bridge=SuiteBridge())

    run_date = datetime.now().strftime("%A %d %B %Y")
    history, rows = [], []
    plan = turns()[: limit or None]
    with open(out_dir / "turns.jsonl", "w", encoding="utf-8") as f:
        for t in plan:
            t0 = time.time()
            captured.clear()
            window = history[-10:]                        # what the UI sends
            try:
                res = s2.deliberate(transcript=t["say"], s1_eval=s1.evaluate(t["say"], is_owner=True),
                                    is_owner=True, history=window)
                reply = res.get("answer", "")
            except Exception as exc:                      # a crash is a result too
                res, reply = {}, f"<error: {type(exc).__name__}: {exc}>"
            secs = round(time.time() - t0, 1)
            surf = captured[-1] if captured else {"memories": []}
            surfaced = [dict(title=m["title"], key=owner.get(m["memory_id"], "conversation"),
                             activation=m["activation"]) for m in surf["memories"]]
            held = [dict(title=m["title"], key=owner.get(m["memory_id"], "conversation")) for m in surf.get("held", [])]
            keys = {s["key"] for s in surfaced}
            in_mind = keys | {h["key"] for h in held}       # recalled now, or still in mind from a turn or two ago
            row = dict(i=t["i"], scene=t["scene"], kind=t["kind"], say=t["say"], reply=reply, secs=secs,
                       model=res.get("tool_badge") or "", surfaced=surfaced, held=held, expect=t["expect"],
                       recalled=bool(set(t["expect"]) & in_mind) if t["expect"] else None,
                       personal_on_control=sorted(k for k in keys if k not in ("bg", "conversation"))
                       if t["kind"] in ("control", "chat") else None,
                       facts=fact_hits(reply, t["facts"]), avoid_hit=[w for w in t["avoid"] if w.lower() in reply.lower()],
                       truth=t["truth"])
            if use_judge and t["kind"] != "chat":
                row["judge"] = judge(t, reply, window, [s["title"] for s in surfaced]
                                    + [f'{h["title"]} (still in mind from a moment ago)' for h in held], run_date)
            rows.append(row)
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            history += [{"role": "user", "content": t["say"]}, {"role": "assistant", "content": reply}]
            mark = {True: "RECALLED", False: "missed", None: "-"}[row["recalled"]]
            print(f'[{t["i"]:02d}] {t["kind"]:9} {mark:8} {secs:5.1f}s surfaced={[s["key"] for s in surfaced]}\n'
                  f'     owner: {t["say"]}\n     aether: {reply[:300]}', flush=True)

    report = render_report(rows, seeded, len(owner) - seeded, sandbox, run_date)
    (out_dir / "report.md").write_text(report, encoding="utf-8")
    print(f"\nreport: {out_dir / 'report.md'}", flush=True)
    return out_dir


def _mean(xs):
    xs = [x for x in xs if isinstance(x, (int, float))]
    return round(sum(xs) / len(xs), 2) if xs else None


def render_report(rows, seeded, background, sandbox, run_date):
    by_kind = defaultdict(list)
    for r in rows:
        by_kind[r["kind"]].append(r)
    lines = [f"# Memory recall benchmark - {run_date}", "",
             f"{len(rows)} turns; vault: {seeded} seeded episode nodes + {background} background thoughts "
             f"(sandbox {sandbox}). Judge scores are 0-2.", "",
             "| kind | turns | memory surfaced | facts used | uses memory | accuracy | natural | pitfall warned | time sense | invented | mean secs |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for kind, rs in by_kind.items():
        exp = [r for r in rs if r["recalled"] is not None]
        facts = [sum(r["facts"]) / len(r["facts"]) for r in rs if r["facts"]]
        js = [r.get("judge", {}) for r in rs]
        lines.append("| " + " | ".join(str(x) for x in [
            kind, len(rs),
            f'{sum(r["recalled"] for r in exp)}/{len(exp)}' if exp else "-",
            f"{_mean(facts):.0%}" if facts else "-",
            _mean([j.get("uses_memory") for j in js]), _mean([j.get("accuracy") for j in js]),
            _mean([j.get("naturalness") for j in js]), _mean([j.get("pitfall_warning") for j in js]),
            _mean([j.get("time_sense") for j in js]), sum(1 for j in js if j.get("invented_memory") is True),
            _mean([r["secs"] for r in rs])]) + " |")
    controls = [r for r in rows if r["personal_on_control"]]
    lines += ["", f"Personal memories surfacing on small-talk/control turns: {len(controls)}"]
    for r in controls:
        lines.append(f'- [{r["i"]}] "{r["say"]}" -> {r["personal_on_control"]}')
    lines += ["", "## Turn by turn", ""]
    for r in rows:
        j = r.get("judge", {})
        lines += [f'### [{r["i"]}] {r["scene"]} - {r["kind"]}',
                  f'**Owner:** {r["say"]}', "",
                  f'**Aether ({r["secs"]} s):** {r["reply"]}', "",
                  f'- surfaced: {", ".join(f"{s["key"]} ({s["activation"]})" for s in r["surfaced"]) or "nothing"}'
                  + (f' | still in mind: {", ".join(h["key"] for h in r.get("held", []))}' if r.get("held") else "")
                  + (f' | expected: {", ".join(r["expect"])} -> {"recalled" if r["recalled"] else "MISSED"}' if r["expect"] else ""),
                  f'- facts used: {sum(r["facts"])}/{len(r["facts"])}' if r["facts"] else "- facts: -"]
        if r["truth"]:
            lines.append(f'- truth: {r["truth"]}')
        if j:
            lines.append(f'- judge: {json.dumps(j, ensure_ascii=False)}')
        lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="run only the first N turns")
    ap.add_argument("--no-judge", action="store_true", help="skip the LLM judge")
    a = ap.parse_args()
    run(a.limit, not a.no_judge)
