"""
Trains the addressing gate's classifier and reports how it does on text it never saw.

Training rows, in order of trust:
  hand-written examples (mind/gate_data.py)                    weight 1.0
  your corrections from the decision log (mind/decision_log.py) weight 3.0   the only labels that come from real use
  real movie/everyday speech vs assistant requests              weight 0.1   data/real_cold.json
  real "line then its reply" pairs, and swapped non-replies     weight 0.1   data/reply_pairs.json
Real-data files come from scripts/build_real_data.py. A fifth of each real file is held back and never trained on.

    Aether/venv/Scripts/python.exe scripts/train_addressing_gate.py            # train, evaluate, save
    Aether/venv/Scripts/python.exe scripts/train_addressing_gate.py --no-save  # evaluate only
"""
import argparse
import json
import os
import random
import sys
import time
import zlib
from pathlib import Path

import numpy as np

AETHER = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(AETHER))
sys.path.insert(0, str(AETHER / "tests"))
os.chdir(AETHER)

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

from heldout_addressing_set import HELDOUT
from mind.decision_log import get_decision_log
from mind.embedder import get_embedder
from mind.gate import FEATURE_VERSION, LABELS, MODEL_PATH, RECENT_WINDOW_S, SPEAK_THRESHOLD, features, relevance
from mind.gate_data import AGENT_TURNS, examples_with_agent

DATA = AETHER / "data"
W_HAND, W_LOG, W_REAL = 1.0, 3.0, 0.1
NEUTRAL_AGENT_TURN = "I checked that and here is what I found."      # held-out rows only say "Aether spoke recently"

TANGLISH_MARKERS = {"sollu", "pannu", "enna", "irukka", "irukku", "vaanga", "aagum", "aprom", "nandri", "seri", "sari", "illa",
                    "naalaiku", "naalaikku", "pannanum", "vendaam", "podhum", "kammi", "yaaru", "enga", "amma", "papa",
                    "naan", "nee", "adhu", "andha", "indha", "innaiku", "ezhuthi", "gnabagam", "saapida", "pesumbodhu"}


def is_tanglish_text(t: str) -> bool:
    return len({w.strip(".,?!").lower() for w in t.split()} & TANGLISH_MARKERS) >= 1


def is_holdout(key: str) -> bool:
    """A stable fifth of the real data, decided by the text itself, so it stays unseen across retrainings."""
    return zlib.crc32(key.encode()) % 5 == 0


def load_json(name: str):
    p = DATA / name
    if not p.exists():
        print(f"  (missing {p.name}: run scripts/build_real_data.py to include it)")
        return []
    return json.loads(p.read_text(encoding="utf-8"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-save", action="store_true")
    ap.add_argument("--real-weight", type=float, default=W_REAL, help="how much the real-speech rows count against the hand-written ones")
    a = ap.parse_args()
    w_real = a.real_weight
    rng = random.Random(3)

    # (text, label, recent, agent_text, weight, group)
    train, real_eval_cold, real_eval_pairs = [], [], []
    for t, lab, rec, ag in examples_with_agent():
        train.append((t, lab, rec, ag, W_HAND, t))
    for r in get_decision_log().labelled():
        rec = int(r["secs_since_agent"] is not None and r["secs_since_agent"] <= RECENT_WINDOW_S)
        train.append((r["utterance"], r["label"], rec, r["agent_text"] or "" if rec else "", W_LOG, r["utterance"]))
    n_logged = len(train) - len(examples_with_agent())
    for r in load_json("real_cold.json"):
        if is_holdout(r["text"]):
            real_eval_cold.append((r["text"], r["label"]))
        else:
            train.append((r["text"], r["label"], 0, "", w_real, r["text"]))
    for r in load_json("reply_pairs.json"):
        row = (r["next"], "speak" if r["reply"] else "observe", 1, r["prev"], w_real, r["prev"])
        (real_eval_pairs if is_holdout(r["prev"]) else train).append(row)
    print(f"training rows: {len(train)} ({n_logged} from your corrections); unseen real: {len(real_eval_cold)} cold, {len(real_eval_pairs)} pairs")

    emb = get_embedder()
    texts = sorted({r[0] for r in train} | {r[3] for r in train if r[3]} | {h[0] for h in HELDOUT} | {NEUTRAL_AGENT_TURN}
                   | {t for t, _ in real_eval_cold} | {r[0] for r in real_eval_pairs} | {r[3] for r in real_eval_pairs} | set(AGENT_TURNS))
    t0 = time.time()
    vec = dict(zip(texts, np.concatenate([emb.embed(texts[i:i + 64]) for i in range(0, len(texts), 64)])))
    print(f"embedded {len(texts)} texts in {time.time() - t0:.1f}s with {emb.embedder_id}")

    def feat(text, recent, agent):
        rel = relevance(vec[text], vec[agent]) if (recent and agent) else 0.0
        return features(vec[text], float(recent), text, rel)

    X = np.stack([feat(t, rec, ag) for t, _, rec, ag, _, _ in train])
    y = np.array([LABELS.index(lab) for _, lab, *_ in train])
    w = np.array([r[4] for r in train])
    index = {}
    groups = np.array([index.setdefault(r[5], len(index)) for r in train])   # one utterance never sits in train and test folds

    best = None
    for C in (0.3, 1.0, 3.0, 10.0, 30.0):
        accs = []
        for tr, te in GroupKFold(n_splits=5).split(X, y, groups):
            m = LogisticRegression(C=C, max_iter=3000).fit(X[tr], y[tr], sample_weight=w[tr])
            accs.append(m.score(X[te], y[te], sample_weight=w[te]))
        print(f"C={C:<5} cross-validated accuracy {np.mean(accs):.3f}")
        if best is None or np.mean(accs) > best[1]:
            best = (C, float(np.mean(accs)))
    model = LogisticRegression(C=best[0], max_iter=3000).fit(X, y, sample_weight=w)

    def probs_for(rows):
        return model.predict_proba(np.stack([feat(t, rec, ag) for t, rec, ag in rows]))

    # 1. the hand-written held-out set (never trained on)
    p = probs_for([(t, rec, NEUTRAL_AGENT_TURN if rec else "") for t, rec, _ in HELDOUT])
    yh = np.array([LABELS.index(lab) for _, _, lab in HELDOUT])
    pred = p.argmax(1)
    print(f"\nchosen C={best[0]}; owner-style held-out {np.mean(pred == yh):.3f} on {len(HELDOUT)} utterances")
    for name, mask in (("english", ~np.array([is_tanglish_text(h[0]) for h in HELDOUT])),
                       ("tanglish", np.array([is_tanglish_text(h[0]) for h in HELDOUT]))):
        print(f"  {name:9} {np.mean(pred[mask] == yh[mask]):.3f} (n={int(mask.sum())})")
    print("  confusion (rows = truth, cols = predicted):", LABELS)
    for i, lab in enumerate(LABELS):
        print(f"   {lab:8}", [int(np.sum((yh == i) & (pred == j))) for j in range(len(LABELS))])
    wrong_speak = [HELDOUT[i][0] for i in range(len(HELDOUT)) if p[i, 0] >= SPEAK_THRESHOLD and yh[i] != 0]
    missed = [HELDOUT[i][0] for i in range(len(HELDOUT)) if p[i, 0] < SPEAK_THRESHOLD and yh[i] == 0]
    print(f"  at threshold {SPEAK_THRESHOLD}: {len(wrong_speak)} interruptions, {len(missed)} missed requests")
    for t in wrong_speak:
        print("   interrupted on:", t)

    # 2. real speech the model never saw
    if real_eval_cold:
        pc = probs_for([(t, 0, "") for t, _ in real_eval_cold])
        lab = np.array([l for _, l in real_eval_cold])
        humans = lab == "observe"
        print(f"\nunseen real speech, Aether quiet: talks over people {np.mean(pc[humans, 0] >= SPEAK_THRESHOLD) * 100:.1f}% "
              f"of {int(humans.sum())}; answers requests {np.mean(pc[~humans, 0] >= SPEAK_THRESHOLD) * 100:.1f}% of {int((~humans).sum())}")
        pr = probs_for([(t, 1, rng.choice(AGENT_TURNS)) for t, l in real_eval_cold if l == "observe"])
        print(f"unseen real people talking right after Aether spoke (unrelated to it): "
              f"talks over them {np.mean(pr[:, 0] >= SPEAK_THRESHOLD) * 100:.1f}%")
    if real_eval_pairs:
        pp = probs_for([(t, 1, ag) for t, _, _, ag, _, _ in real_eval_pairs])
        is_reply = np.array([lab == "speak" for _, lab, *_ in real_eval_pairs])
        print(f"unseen scene pairs: answers a real reply {np.mean(pp[is_reply, 0] >= SPEAK_THRESHOLD) * 100:.1f}%, "
              f"answers an unrelated line {np.mean(pp[~is_reply, 0] >= SPEAK_THRESHOLD) * 100:.1f}%")

    if not a.no_save:
        np.savez(MODEL_PATH, W=model.coef_.astype(np.float32), b=model.intercept_.astype(np.float32),
                 embedder_id=emb.embedder_id, trained_rows=len(train), c=best[0], recent_window_s=RECENT_WINDOW_S,
                 feature_version=FEATURE_VERSION)
        print("saved", MODEL_PATH)


if __name__ == "__main__":
    main()
