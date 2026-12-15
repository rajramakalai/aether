# Roadmap: what is pending to behave like a human mind, and then beyond

Written 2026-10-29 from the actual state of `Aether/mind/`. Honest scope note: the language model still does the reasoning and speaking. What this architecture adds is the human *pattern around* the model: involuntary memory, emotion that persists and interacts, continuity, a sense of what matters. Nothing here claims consciousness; "near-human pattern" must be shown by evaluation (section F), not asserted.

## Already built (all in `Aether/mind/`, tested)
- Involuntary recall by embedding resonance (EmbeddingGemma 2, local GPU), validated before any emotion is injected, with a "would a person be reminded of this?" validator.
- Memory as a causal tree (goal -> action -> outcome -> lesson), dead ends kept, anti-cloning, recall strengthens, remembered emotion deteriorates but never perishes.
- Memory writer: LLM distillation of finished episodes, verified verbatim quotes, provenance to raw events, retry when no model answers, quiet-gap episode boundaries, background chain consolidation.
- Emotion: state-of-mind appraisal (zero-shot, with a neutral prototype), converted to chemical impulses; fast fading, mutual inhibition, transformation cues, fatigue, injection budget; deviation-based felt state.
- Iris (overload contracts attention) and loop guard (refractory, habituation).
- Typed experience stream and persistent event log, exposed at `/api/aether/events`.
- Visualizer generated from the real code with a Python-vs-JavaScript parity check (`scripts/build_visualizer.py`).
- Heartbeat thought chains and chat both run on the above (flag `AETHER_MIND_V2`, on by default).

## Pending, in the order I would do it

### A. Thinking (highest value)
1. **Associative expansion while thinking** (design in `HINDBRAIN_V2_DESIGN.md`): thoughts written in short bursts, each burst resonating with memory; spreading activation through the tree (parent goal, sibling actions, `caused_by`), reminiscing prompt mode. Currently memories surface once per step, not within a thought.
2. **Slow LLM reappraisal** (about 1 per second, async): corrects the fast appraiser and supplies the cues it cannot judge (OWN_ERROR, LOSS, STUCK). Without it, "my fault" vs "their fault" is invisible and the OWN_ERROR/LOSS transformations never fire.
3. **Prospective memory**: "remind me / do X when Y happens" as memories that fire on a future percept or time.
4. **Goals that persist**: intentions that survive restarts, with progress, instead of topics chosen per chain by the motivation engine.
5. **Metacognition**: confidence in its own answers and in a recalled memory, knowing when it does not know.
6. **Working-memory capacity and chunking** (buffer size is a constant today; no chunking of related items).

### B. Memory depth
7. **Sleep-style consolidation**: replay episodes offline, merge near-duplicates, and abstract across episodes into general lessons ("schemas"); today every episode stays a separate goal.
8. **Semantic layer about Master** (preferences, people, facts), separate from episodic memory, updated by the writer, with contradiction handling when a new fact conflicts with an old one.
9. **Forgetting policy**: what is pruned when the tree is large (mass decays but nothing is ever deleted).
10. **Memory of time**: when things happened and how long ago, as a retrieval cue.
11. **Multimodal memories**: EmbeddingGemma 2 embeds images, audio and video into the same space; the tree stores text only.
12. **Embedding adapter learning** from kept/rejected/used memory pairs (design in `HINDBRAIN_V2_DESIGN.md`); must be evaluated before deployment.

### C. Emotion and self
13. **Mood and temperament layers** (hours and days) under the fast emotions; mood biasing appraisal and recall. Deliberately deferred by Master for now.
14. **Emotion regulation**: reappraisal as a strategy when the iris closes repeatedly.
15. **Theory of mind of Master**: a model of Master's state and intent, feeding the appraiser (empathy, not only own feeling).
16. **A self-model**: what it can do, what it has learned, how it usually errs.

### D. Action
17. **Subconscious helpers** (Needle plus validator, read-only first), then skills as memories and sandboxed exploration. Deferred by Master; interface and event types are reserved.
18. **Planning and goal decomposition**, with outcomes written back as episodes (learning from consequences).

### E. Perception and voice
19. **Replace the old reflex path**: `server.py` `/api/aether/reflex` still uses the Jev engine (randomly initialised head plus keyword bumps). Route it through the appraiser.
20. **Turn arbiter**: `tests/test_conversation_window.py` fails (0.16 vs 0.8 response score); the arbiter's regex tier and rerank scoring need a fix.
21. **Proactive behaviour**: speaking up on its own when something surfaces that matters.

### F. Evaluation (needed before claiming anything)
22. A larger scenario suite for: relevance of recalled memories, false-memory rate, dead-end avoidance, emotional appropriateness over time, continuity across days, no emotional spirals under stress. Today: 80+ unit and scenario tests, one hand-run live conversation, one live chain, one live distillation.
23. A multi-day soak run with a real LLM and real pacing; cost and quota accounting per feature.
24. Writer quality on many episodes (only one realistic episode checked).

### G. Engineering
25. Cloud profile (remote embedder, no GPU), as agreed after local works.
26. Back up and migrate `mind_tree.db` and `mind_events.db`; schema versioning (migrations are ad hoc `ALTER TABLE` today).
27. Rotate and remove the hardcoded API keys listed in `agent_instructions/AETHER_AUDIT.md`, then unify key loading.
28. Observability: a metrics endpoint (recalls, validator calls, distillation latency, iris state, chemistry) for the cockpit.

### H. Beyond human (where a machine can exceed the pattern)
- Exact provenance for every memory (already started) and the ability to show *why* something came to mind.
- Perfect recall of verbatim quotes when needed, alongside human-like gist recall.
- Introspection of its own chemistry and iris state (exposed to the cockpit and to the model itself).
- Sharing skills and lessons across the Society agents (Atlas, Nova, Aura) as shared memory nodes, with trust and provenance.
- Parallel, much wider associative search than a human can do, gated by the iris so it does not drown.
- Gated self-improvement: proposing changes to its own config or helpers, always sandboxed and approved.
