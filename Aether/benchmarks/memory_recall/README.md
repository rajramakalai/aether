# Memory-Recall Benchmark Harness

`run_memory_recall.py` evaluates Aether's involuntary memory recall end to end through the real reply pipeline
(`System1Reflex` -> `System2Atlas.deliberate` -> `MindService.surface` -> `Resonance` + LLM validator -> reply model)
inside a temporary SQLite sandbox (the live `Aether/data/` directory is never seeded).

Only the last 10 messages are sent on each turn, so earlier seeded memories must surface through associative recall
rather than staying in the chat window. A separate LLM call then scores each judged turn on memory use, accuracy,
naturalness, pitfall warnings, time sense, and whether a memory was invented.

## Excluded Fixture Files

The original synthetic `life_history.py` fixture, `conversation.py` script, and raw `results/` transcripts are excluded
from this public repository to keep personal-style and family-style test stories out of version control.

To run the harness with your own synthetic dataset, place two files in this directory:

1. `life_history.py` exporting:
   - `EPISODES`: list of dicts with keys `key`, `days_ago`, `when`, `goal`, `actions`
     (tuples of `(action, status, outcome, lesson)` where `status` is `SUCCESS`, `FAILURE`, or `PENDING`),
     `charge` (dict of chemical-channel offsets), `mass` (float), `recalls` (int), and optional `quotes` (list of str).
   - `BACKGROUND`: list of `(days_ago, thought, lesson)` tuples representing idle distractor memories.
2. `conversation.py` exporting `turns`, a list of turn specs with `scene`, `kind`
   (`chat`, `casual`, `deep`, `pitfall`, `control`, `time`, `familiar`, `cue`, `emotional`, `open`, `recap`),
   `say`, `expect` (list of episode keys), and `facts` (list of keyword groups).

Then run:

```powershell
python benchmarks/memory_recall/run_memory_recall.py --limit 10 --no-judge
```
