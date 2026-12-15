"""
Builds docs/cognitive_architecture_visualizer.html from the REAL mind code.

  Aether/venv/Scripts/python.exe scripts/build_visualizer.py

1. Runs the actual Chemistry, Iris, appraiser, resonance maths and memory decay to produce data.
2. Runs the JavaScript port (docs/visualizer/sim.cjs) on the same scenarios under Node and FAILS if it
   differs from the Python, so the page can never drift from the code.
3. Injects config, data and sim.cjs into docs/visualizer/template.html.
Needs the local GPU/embedder (EmbeddingGemma 2) for the appraiser and resonance sections.
"""
import inspect
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

AETHER = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(AETHER))
os.chdir(AETHER)

from mind.affect import BASELINE, CHANNELS
from mind.appraiser import NEUTRAL_KEY, FastAppraiser
from mind.chemistry import Chemistry
from mind.config import DEFAULT
from mind.embedder import get_embedder
from mind.events import EventStream, EventType, Origin
from mind.iris import Iris
from mind.memory_tree import MemoryTree, _embedding_text
from mind.resonance import Resonance
from mind.state_examples import EXAMPLES, NEUTRAL_EXAMPLES
from core.state_of_mind import CANONICAL_STATES

DOCS = AETHER / "docs"
VIS = DOCS / "visualizer"


class Clock:
    def __init__(self): self.t = 0.0
    def __call__(self): return self.t


# ---------------------------------------------------------------- scenarios ----------------------------------
CHEM_SCENARIOS = {
    "shock_then_reassurance": {
        "title": "A shock, then reassurance",
        "description": "The server crashes (alarm, friction, pain). Six seconds later Master says it is fixed: the SAFE cue turns alarm into relief and sooth suppresses what is left of the alarm.",
        "horizon": 150, "dt": 1.0,
        "events": [
            {"t": 0, "op": "charge", "charge": {"alarm": 0.95, "friction": 0.6, "pain": 0.45}},
            {"t": 6, "op": "cue", "cue": "SAFE"},
            {"t": 6, "op": "charge", "charge": {"sooth": 0.9, "equanimity": 0.85, "bonding": 0.65}, "strength": 0.6},
        ],
    },
    "anger_turns_to_sadness": {
        "title": "Anger that turns into sadness",
        "description": "Anger flares, then a loss is appraised: part of the anger becomes sadness, which fades more slowly than anger.",
        "horizon": 900, "dt": 5.0,
        "events": [
            {"t": 0, "op": "charge", "charge": {"anger": 0.85, "friction": 0.8}, "strength": 0.9},
            {"t": 10, "op": "cue", "cue": "LOSS"},
        ],
    },
    "problem_solved": {
        "title": "Friction resolved into pride",
        "description": "Friction and confusion build while debugging. Solving it fires RESOLVED and INSIGHT: friction becomes pride, confusion becomes curiosity.",
        "horizon": 600, "dt": 5.0,
        "events": [
            {"t": 0, "op": "charge", "charge": {"friction": 0.8, "confusion": 0.7}, "strength": 0.9},
            {"t": 40, "op": "cue", "cue": "RESOLVED"},
            {"t": 40, "op": "cue", "cue": "INSIGHT"},
        ],
    },
    "runaway_is_capped": {
        "title": "Feedback cannot run away",
        "description": "Thirty injections of anger and alarm in three seconds. The per-second injection budget caps how much actually lands.",
        "horizon": 60, "dt": 1.0,
        "events": [{"t": i * 0.1, "op": "charge", "charge": {"alarm": 0.5, "anger": 0.5}} for i in range(30)],
    },
}

STRESS = {c: BASELINE[c] for c in CHANNELS}
STRESS.update(alarm=0.9, anger=0.8, pain=0.7, friction=0.8, sadness=0.6)
CALM = dict(BASELINE)
IRIS_SCENARIOS = {
    "storm_then_calm": {
        "title": "Overload, then recovery",
        "description": "Calm for 40 s; then 30 s of strong emotion, a full memory buffer and memories resurfacing over and over; then calm again. The iris closes fast and reopens slowly.",
        "horizon": 160,
        "phases": [
            {"from": 0, "to": 40, "chem": CALM, "activations": [0.2], "resurfaces_per_s": 0},
            {"from": 40, "to": 70, "chem": STRESS, "activations": [1.0] * 7, "resurfaces_per_s": 1},
            {"from": 70, "to": 161, "chem": CALM, "activations": [0.2], "resurfaces_per_s": 0},
        ],
    },
}


def run_chem(sc):
    clk = Clock(); chem = Chemistry(clock=clk)
    ev = sorted(sc["events"], key=lambda e: e["t"])
    i, t = 0, 0.0
    out = {"t": [], "series": {c: [] for c in CHANNELS}}
    while t <= sc["horizon"] + 1e-9:
        while i < len(ev) and ev[i]["t"] <= t + 1e-9:
            e = ev[i]; i += 1
            clk.t = e["t"]
            if e["op"] == "charge":
                chem.add_charge(e["charge"], e.get("strength", 1.0))
            else:
                chem.apply_cue(e["cue"])
        clk.t = t
        chem.step_time()
        out["t"].append(t)
        for c in CHANNELS:
            out["series"][c].append(chem.chemicals[c])
        t += sc["dt"]
    return out


def run_iris(sc):
    clk = Clock(); iris = Iris(clock=clk)
    out = {k: [] for k in ("t", "overload", "tau", "gain_scale", "top_k", "locked")}
    t = 0.0
    while t <= sc["horizon"] + 1e-9:
        clk.t = t
        phase = next((p for p in sc["phases"] if p["from"] <= t < p["to"]), sc["phases"][-1])
        for _ in range(phase["resurfaces_per_s"]):
            iris.note_resurface()
        st = iris.update(phase["chem"], phase["activations"])
        out["t"].append(t); out["overload"].append(st.overload)
        out["tau"].append(st.tau); out["gain_scale"].append(st.gain_scale)
        out["top_k"].append(st.top_k); out["locked"].append(st.locked)
        t += 1.0
    return out


# ---------------------------------------------------------------- real-model sections -------------------------
def appraiser_section(emb):
    sys.path.insert(0, str(AETHER / "tests"))
    from heldout_appraisal_set import HELDOUT, HELDOUT_NEUTRAL
    a = FastAppraiser(emb)
    m = a.cfg.neutral_margin

    def is_neutral(d):
        top = max(d[k] for k in a.keys)
        return top < m or d[NEUTRAL_KEY] > top

    hits = sum(max(a.keys, key=lambda k: a.appraise(t)[k]) == w and not is_neutral(a.appraise(t)) for w, t in HELDOUT)
    neutral_ok = sum(is_neutral(a.appraise(t)) for t in HELDOUT_NEUTRAL)
    samples = [
        "The production server just crashed and customers are locked out, everything is failing!",
        "Thank you so much, I really appreciate everything you do for me.",
        "My friend passed away this morning, I can't stop thinking about it.",
        "I finally fixed it, the handshake works and all tests are green.",
        "It's okay, I fixed it, everything is back to normal and safe now.",
        "They are trying to cheat us with predatory terms and I won't allow it.",
        "I have been repeating the same thing for hours and I'm exhausted.",
        "What is the capital of Japan?",
        "Hi",
    ]
    rows = []
    for t in samples:
        d = a.appraise(t)
        names = {k: CANONICAL_STATES[k].name for k in a.keys}
        names[NEUTRAL_KEY] = "Nothing stirring"
        rows.append({"text": t, "top": [{"state": names[k], "p": round(v, 3)} for k, v in sorted(d.items(), key=lambda kv: -kv[1])[:4]]})
    return {"samples": rows, "heldout_emotional": {"correct": int(hits), "total": len(HELDOUT)},
            "heldout_neutral": {"correct": int(neutral_ok), "total": len(HELDOUT_NEUTRAL)},
            "examples_per_state": {"min": min(len(v) for v in EXAMPLES.values()), "neutral": len(NEUTRAL_EXAMPLES)},
            "temperature": a.cfg.temperature}


def resonance_section(emb):
    memories = [
        ("Nginx drops the websocket upgrade handshake behind the reverse proxy", "Nginx strips hop-by-hop headers unless Upgrade and Connection are set"),
        ("Kokoro voice sounds robotic at high speaking rate", "Slow the rate to about 0.9"),
        ("A trade stopped out on an opening wick", "Do not chase opening wicks before the spread compresses"),
        ("Nightly backup failed with disk quota exceeded", "Old database dumps filled the disk; add a 14 day cleanup"),
    ]
    queries = [
        "my websocket handshake keeps dropping behind nginx",
        "Okay I set the Upgrade and Connection headers and the handshake is finally up. Thank you!",
        "okay, it works, thanks",
        "the backup job says the disk is full again",
        "what is the capital of Australia?",
    ]
    mv = emb.embed([_embedding_text("goal", g, "", l) for g, l in memories])
    floor = inspect.signature(Resonance.__init__).parameters["floor"].default
    out = []
    for q in queries:
        sims = mv @ emb.embed([q])[0]
        out.append({"query": q, "scores": [{"memory": memories[i][0], "cosine": round(float(sims[i]), 3), "passes": bool(sims[i] >= floor)} for i in range(len(memories))]})
    return {"floor": floor, "memories": [g for g, _ in memories], "queries": out}


class _NoEmbed:
    embedder_id, dim = "none", 4
    def embed(self, texts):
        import numpy as np
        return np.ones((len(texts), 4), dtype="float32") / 2.0


def decay_section():
    tmp = tempfile.mkdtemp()
    tree = MemoryTree(os.path.join(tmp, "d.db"), _NoEmbed())
    specs = {"light": ({"friction": 0.1}, 0.5, "A minor annoyance"), "medium": ({"pain": 0.5}, 2.0, "A failed deployment"),
             "heavy": ({"sadness": 0.9}, 6.0, "A devastating loss")}
    ids = {k: tree.add_goal(txt, charge=ch, mass=m)[0] for k, (ch, m, txt) in specs.items()}
    # goals with identical vectors would merge; the stub embedder makes every text identical, so insert directly
    ids = {}
    for k, (ch, m, txt) in specs.items():
        ids[k] = tree._insert(parent_id=None, caused_by=None, kind="goal", text=txt, outcome_status=None, outcome_text=None,
                              lesson=None, charge=ch, mass=m)
    hours = [0, 1, 6, 24, 72, 168, 720, 2160, 8760, 43800]
    series = {k: {"mass": [], "charge": []} for k in specs}
    initial = {k: abs(list(specs[k][0].values())[0]) for k in specs}
    prev = 0
    for h in hours:
        if h > prev:
            tree.decay(h - prev); prev = h
        for k in specs:
            n = tree.get(ids[k])
            series[k]["mass"].append(round(n["mass"], 4))
            series[k]["charge"].append(round(abs(list(n["charge"].values())[0]) / initial[k], 4))
    return {"hours": hours, "series": series, "labels": {k: v[2] for k, v in specs.items()},
            "floor_fraction": DEFAULT.memory.charge_floor_fraction}


def events_sample():
    s = EventStream()
    s.add(EventType.USER_SPEECH, Origin.MASTER, "my websocket handshake keeps dropping behind nginx")
    s.add(EventType.MEMORY, Origin.HINDBRAIN, "Nginx strips hop-by-hop headers unless Upgrade and Connection are set", "g_cfa0ec777b")
    s.add(EventType.FEELING, Origin.HINDBRAIN, "Vigilant Caution (29%)", "vigilant_caution")
    s.add(EventType.THOUGHT, Origin.FOREBRAIN, "That sounds like the header problem again, not buffering.", "chain_demo")
    s.add(EventType.SPEECH, Origin.FOREBRAIN, "Don't touch buffering. Set Upgrade and Connection explicitly.")
    return EventStream.render(s.recent())


# Example output of the real writer on a live run (Oct 2026), shown on the page as an illustration.
TREE_EXAMPLE = {
    "goal": "Resolve nightly Oracle VM backup failure due to disk quota exceeded",
    "lesson": "Old Postgres dumps, not logs, caused the quota failure; retention rule is 14 days",
    "quotes": ["old Postgres dumps from August are taking 38 GB", "my retention rule is 14 days"],
    "source_ref": [1, 2, 3, 4, 5, 6],
    "actions": [
        {"status": "FAILURE", "action": "Rotate logs", "outcome": "Did not resolve the issue", "lesson": "Log rotation does not fix quota problems caused by large data dumps"},
        {"status": "SUCCESS", "action": "Delete August Postgres dumps and add cron cleanup", "outcome": "Backup ran clean at 02:10", "lesson": "Automate cleanup to prevent recurrence"},
    ],
}


def main():
    t0 = time.time()
    emb = get_embedder()
    data = {
        "built": time.strftime("%Y-%m-%d %H:%M"),
        "baseline": BASELINE, "channels": CHANNELS,
        "config": {"chemistry": DEFAULT.chemistry.model_dump(), "iris": DEFAULT.iris.model_dump(),
                   "memory": DEFAULT.memory.model_dump(), "appraiser": DEFAULT.appraiser.model_dump(),
                   "writer": DEFAULT.writer.model_dump()},
        "chem_scenarios": {}, "iris_scenarios": {},
    }
    for name, sc in CHEM_SCENARIOS.items():
        data["chem_scenarios"][name] = dict(sc, python=run_chem(sc))
    for name, sc in IRIS_SCENARIOS.items():
        data["iris_scenarios"][name] = dict(sc, python=run_iris(sc))
    data["appraiser"] = appraiser_section(emb)
    data["resonance"] = resonance_section(emb)
    data["decay"] = decay_section()
    data["events_sample"] = events_sample()
    data["tree_example"] = TREE_EXAMPLE
    data["states"] = [{"key": k, "name": s.name, "icon": s.icon, "profile": s.chemical_profile} for k, s in CANONICAL_STATES.items()]

    VIS.mkdir(exist_ok=True)
    (VIS / "data.json").write_text(json.dumps(data), encoding="utf-8")

    # Parity: the JavaScript port must reproduce the Python traces.
    res = subprocess.run(["node", str(VIS / "parity.cjs")], capture_output=True, text=True)
    print(res.stdout.strip())
    if res.returncode != 0:
        print(res.stderr.strip())
        raise SystemExit("PARITY FAILED: sim.cjs differs from the Python dynamics; page not written")

    template = (VIS / "template.html").read_text(encoding="utf-8")
    page = (template.replace("/*__SIM_JS__*/", (VIS / "sim.cjs").read_text(encoding="utf-8"))
                    .replace("/*__DATA__*/null", json.dumps(data).replace("</", "<\/")))
    out = DOCS / "cognitive_architecture_visualizer.html"
    out.write_text(page, encoding="utf-8")
    print(f"wrote {out} ({len(page)//1024} KB) in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
