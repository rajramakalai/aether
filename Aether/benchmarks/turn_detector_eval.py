"""
How fast Smart Turn (core/turn_detector.py) is on this machine, and how right it is on Master's recorded clips
(data/turn_clips/, recorded at /turn-clips). Run it on the workstation and on the VM before turning the feature on
there: the cockpit asks it at every pause, so it has to answer well inside the pause.

    Aether/venv/Scripts/python.exe benchmarks/turn_detector_eval.py
    python3 benchmarks/turn_detector_eval.py --runs 50        # on the VM
"""
import argparse
import platform
import sys
from pathlib import Path

import numpy as np

AETHER = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(AETHER))

from core.turn_detector import CLIPS_DIR, TurnDetector, evaluate_clips


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=30)
    parser.add_argument("--clips", type=Path, default=CLIPS_DIR)
    args = parser.parse_args()

    detector = TurnDetector()
    status = detector.status()
    print(f"machine: {platform.machine()} {platform.processor() or ''} {platform.system()}".rstrip())
    if not status["available"]:
        print(f"Smart Turn unavailable: {status['reason']}")
        return 1

    rng = np.random.default_rng(0)
    audio = (rng.standard_normal(8 * 16000) * 0.1).astype(np.float32)
    first = detector.predict(audio)["ms"]
    times = [detector.predict(audio)["ms"] for _ in range(args.runs)]
    print(f"latency: first {first} ms; then median {np.median(times):.1f} ms, "
          f"p95 {np.percentile(times, 95):.1f} ms over {args.runs} runs (8 s of audio, features included)")

    results = evaluate_clips(detector, args.clips)
    if results["accuracy"] is None:
        print(f"accuracy: no clips in {args.clips} (record some at /turn-clips)")
    else:
        for label in ("complete", "incomplete"):
            r = results[label]
            print(f"  {label:10s} {r['right']}/{r['clips']} right")
        print(f"accuracy: {results['accuracy'] * 100:.1f}% on Master's clips")
    return 0


if __name__ == "__main__":
    sys.exit(main())
