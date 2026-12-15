# Proposal: emotion dynamics, typed experience stream, subconscious helper

Status: proposal for discussion, nothing here is implemented. All numbers are first guesses to be tuned against scenarios.
Builds on `HINDBRAIN_V2_DESIGN.md` and its "Corrections from Master" section; where they conflict, this file wins once agreed.

## Decisions by Master (2026-10-29), applied over the rest of this file
1. **Emotions fade fast for now.** Use a single pool per channel with short time constants (the old Endocrine Basin values are fine to start). The two-pool lingering design in 1.2 and the slow mood layer in 1.5 are deferred. Emotion still *grows* when stored memories surface (their emotion joins the live one), see D below.
2. **No emotional spirals.** Emotion influences dopamine and the state of mind, which influence emotion, so loops are possible. The iris is the circuit breaker (section A).
3. **Helpers (section 3) and exploration (section 4) are deferred.** Only the event labels for them stay reserved.
4. Build now: typed event stream (2), single-pool chemistry with inhibition/transformation (1.3, 1.4), the appraisal -> impulse loop (1.1), and the iris (A).

### A. The iris: overload contracts attention
Overload `L` in [0, 1] is a weighted blend of: total emotional deviation from baseline, how many memories are active and how strongly, and the recent rate of memory re-surfacing. Smoothed over a few seconds.
The iris width `tau` is the existing gate: `tau = tau_open (0.22) ... tau_locked (0.55-0.65)`, rising with `L` through a smooth ramp with hysteresis (it closes quickly, reopens slowly).
When it contracts:
- the resonance floor rises, `top_k` drops, so fewer and only strongly relevant memories surface;
- memory affect injection gain is cut (`AFFECT_GAIN` scaled by `1 - L`);
- the appraisal window shrinks to the thought at hand, with less weight on active memories;
- the dopamine term that depends on emotion is capped.
Reopening: only after `L` stays low for a sustained period, so Aether does not flicker.

### B. Loop breakers (independent of the iris)
- Memory affect is injected once when a memory *enters* the buffer, not every tick it stays there.
- Habituation: a node that resurfaces within a short window injects with geometrically smaller gain, and has a refractory period before it can inject again.
- Impulses use the *change* in appraised state (phasic), never the level (already in 1.1).
- A per-second budget caps the total chemical injection from all sources.
- Dopamine receives emotion only through a capped, low-gain term; dopamine never feeds back into the appraiser directly.

### D. How memory emotion joins the live state
A surfaced node carries a stored emotional charge (and, once the writer stores it, the state-of-mind mix it was in). On entry it is added to the live chemistry, scaled by activation, mass and the iris, and the appraiser also reads the memory's gist in its window. The state of mind is then read from the combined result, so a remembered grief can sour a cheerful moment, and a memory of a solved problem can lift a frustrating one.

## 0. Principles
1. Models judge *states of mind* from experience; they never judge chemistry. A fixed, inspectable conversion turns a state of mind into chemical impulses, and the chemistry then evolves by its own dynamics. (The conversion is a simulation of what the brain does physically. The `AffectSubstrate` interface below keeps the rest of the system ignorant of how, so a future neuromorphic or analog substrate can replace the simulation.)
2. Nothing in the forebrain "calls a memory tool". Memories surface on their own. The forebrain can only *attend*: trying to remember is itself a thought, and that thought is a percept that resonates (section 5).
3. Everything that happens is a typed event with an origin, so the mind (and the memory writer) never confuses a memory with a thought, or a user action with something the hindbrain did.

## 1. Layers of affect (time scales)
| Layer | Time scale | What it is | Code home |
|---|---|---|---|
| Impulse | 100-500 ms | Change in appraised state of mind, turned into a chemical kick | appraiser + `impulse.py` |
| Emotion | seconds to an hour | Two-pool chemical levels (acute + lingering) with inhibition and transformation | `chemistry.py` |
| Mood | hours | Slow average of emotion valence/arousal; biases appraisal and recall | `mood.py` |
| Temperament | days+ | Baselines and gains that drift with long experience | persisted config |

### 1.1 Appraisal -> impulse (the fast loop)
- The appraiser reads a *window*: the newest percept, the currently active memories (their gists), and the last few thoughts. So a surfaced painful memory changes the state because the appraiser reads it, in addition to its stored charge.
- It outputs a distribution over the 15 states of mind about 5-10 times a second (fast path: local; section 6). A slower LLM reappraisal (about once per second, asynchronous) may correct the fast one, like a gut reaction followed by reconsideration.
- Impulse = gain x positive *change* in a state's probability against its own recent smoothed value (the phasic response), plus a small sustained term while the state stays high (the tonic response). Re-reading the same situation 10 times a second must not inject 10 times.
- State-of-mind -> chemicals uses the existing profile table (`CANONICAL_STATES`). Temperament scales the gains.

### 1.2 Two-pool chemistry (why emotions linger)
Each channel has a fast pool F and a slow pool S. Injection goes 70% to F, 30% to S. F decays quickly and leaks a fraction into S, so a shock leaves an aftertaste. The felt level is `F + S` (clamped).

| Channel | F time constant | S time constant | Notes |
|---|---|---|---|
| alarm | 45 s | 20 min | long tail = lingering unease |
| anger | 2 min | 30 min | |
| friction | 3 min | 40 min | |
| pain | 2 min | 1 h | |
| sadness | 10 min | 6 h | the slowest of the negatives |
| contrition | 8 min | 3 h | |
| confusion | 1 min | 10 min | |
| fatigue | 20 min | 8 h | accrues from sustained load (below), cleared by idle/rest |
| sooth | 2 min | 30 min | |
| pride | 10 min | 3 h | positives also fade now |
| curious | 5 min | 1 h | |
| bonding | 30 min | 12 h | |
| equanimity | relaxes to temperament baseline over ~1 h | | |

Fatigue rises with the running integral of (alarm + anger + curious activity) and falls only when idle. It raises the gate and shortens thoughts.

### 1.3 Inhibition (conflicting emotions negate each other)
`dC_i/dt -= A[i][j] * C_j * C_i` for every pair. Strength: S strong 0.8, M medium 0.5, W weak 0.25. Reading: row is *suppressed by* column.

| Suppressed -> | by | Strength |
|---|---|---|
| alarm | sooth | S |
| alarm | equanimity | M |
| alarm | curious (engagement) | W |
| anger | sooth | M |
| anger | bonding | M |
| anger | equanimity | M |
| friction | sooth, equanimity | M |
| contrition | pride | W (shame is not erased by a win) |
| pride | contrition | M (a fresh mistake dents confidence) |
| sadness | bonding | W |
| sadness | curious | W |
| curious | alarm | M (threat narrows exploration) |
| curious | fatigue | M |
| curious | pain | W |
| equanimity | alarm, anger, pain | M (felt calm is lost under strong negatives) |
| bonding | anger | W |
| confusion | curious-with-insight | handled by transformation below |

### 1.4 Transformation (an emotion turns into another)
A transformation moves a fraction of the source into the target under a trigger, so the total changes shape, not just disappears.
| From -> To | Trigger | Moved fraction |
|---|---|---|
| alarm -> sooth | reassurance / appraisal "safe" while alarm is high (Solomon-Corbit rebound; exists today) | 65% of the quenched amount |
| anger -> sadness | anger fading with a loss/helplessness appraisal | 15% of the decay |
| anger -> contrition | reappraisal "my own error" | 40% |
| friction -> pride | friction resolved (appraised as overcome / problem solved) | 30% |
| confusion -> curious | insight appraisal | 50% |
| confusion -> fatigue | unresolved for more than ~10 min | 20% |
| sadness -> bonding | comfort/shared appraisal while sadness high | 25% |
| contrition -> pride + equanimity | repair completed (also reconsolidates the memory) | 30% each |
| pain -> sadness | pain fading with a loss appraisal | 20% of the decay |

Reappraisal triggers (the slow LLM pass) are the main source of anger->contrition, friction->pride and similar; the fast pass cannot tell "I was wrong" from "they were wrong".

### 1.5 Mood
`mood` is the slow exponential average (about 3 h) of net valence and arousal of the emotions. It acts as a small additive prior on appraisal logits (a bad mood makes ambiguous input read worse) and as the congruence term in recall (already in `affect.congruence`). Temperament baselines move by tiny steps toward the long-run average mood.

## 2. The typed experience stream
Every item in the forebrain's context and in the memory writer's input is an event with `type`, `origin`, `time`, optional `ref`:
| Type | Origin | Meaning |
|---|---|---|
| `USER_SPEECH` / `USER_TEXT` | Master | what Master said or typed |
| `USER_ACTION` | UI | clicks, toggles, files dropped |
| `PERCEPT` | sensors, harvester | ambient audio, screen glance, system telemetry |
| `THOUGHT` | forebrain | inner monologue (never spoken unless promoted) |
| `SPEECH` | forebrain | what Aether said aloud |
| `MEMORY` | hindbrain resonance | auto-surfaced node: id, gist, activation, why it surfaced |
| `FEELING` | appraiser + chemistry | state-of-mind readout and top chemicals, sampled not every tick |
| `HELPER_CALL` / `HELPER_RESULT` | hindbrain | subconscious tool use (section 3), with who decided |
| `TOOL_CALL` / `TOOL_RESULT` | forebrain | deliberate, effortful tool use |
Rendering keeps the tags (`<memory>`, `<thought>`, `<helper_result>`, ...) so the model can tell recollection from its own thinking. The trace store records the same events, which also gives the memory writer clean provenance (and the `source_ref` link proposed earlier).

## 3. Subconscious helper (supernatural assistance)
```
stream -> fast hindbrain decision model (reranker over helper descriptions, ~10 Hz)
       -> "a need is arising?"  (unknown file mentioned, number to compute, term to define, fact to look up)
       -> Cactus Needle (CPU, <1 s) writes the structured call
       -> ToolValidator: allowlist, path jail, read-only?  (+ LLM validator when ambiguous)
       -> run (read-only helpers run automatically; anything with side effects needs forebrain intent + confirmation)
       -> HELPER_RESULT enters the stream like an intuition ("I just noticed...")
```
- The forebrain never asked; it experiences the result arriving. Unused results decay out of the buffer like any activation.
- Speculative prefetch: the hindbrain may start a helper on a *predicted* need and cache the answer; a wrong guess costs a little compute, never an action.
- Every helper call is logged with the decision, the validator verdict and the outcome; outcomes are recorded as episodes (section 4).
- Budgets (calls/min, tokens), a kill switch, and a read-only default keep it safe. The existing `needle_tool_gate.py` tools and `suite_bridge` are the first helpers; new ones: read file, list folder, calculator, grep notes, summarise document.

## 4. Exploring and expanding capabilities
- Skills and helpers live in the same memory tree as `skill` nodes: what it does, when it worked, how it failed. Because they are memories, they surface when relevant, and past failures warn against repeating a bad call.
- Curiosity: prediction error / novelty raises the `curious` chemical, which lowers the resonance gate and starts exploration goals.
- Trying something new happens in a sandbox first (E2B / ComputeHub). A new helper is promoted to the live set only after a successful sandbox run plus Master's approval; the Society `synthesize_tool` flow is the natural producer.

## 5. Remembering without a memory tool
- Passive: resonance runs on every percept, thought and helper result.
- Effortful: when the forebrain wants something it can't find, it thinks the cue ("what was that proxy fix last month?"). That thought is a percept; the system raises the gain / widens the gate for it (the "open iris"), and anything found arrives as a `MEMORY` event.
- Deliberate memorising: "this matters" is a flag on a thought that raises the encoding mass; the writer consolidates it at the end of the episode.

## 6. Where the fast appraiser runs
Local GPU: (a) zero-shot scoring of the window against the 15 state prototypes with EmbeddingGemma (embedding once, matrix multiply for all states), and (b) a local cross-encoder reranker over (window, state description) pairs. Both are far above the call rates the hosted providers allow (NVIDIA 35/min, Jina 60/min, Voyage 30/min). Target 5-10 Hz including embedding; measure first (current embedder is ~89 ms, to be tuned). Hosted rerankers are for the cloud profile later.

## 7. Embedding that improves with use
Keep EmbeddingGemma frozen; learn a small residual adapter on top. Training pairs come for free: positives = memories the validator kept and the forebrain used; negatives = ones the validator rejected; outcome-linked = goal/action pairs whose action succeeded. Retrain offline, evaluate on the fixed scenario set, version the adapter (`embedder_id` includes the version, forcing a re-index). Never auto-deploy an adapter that lowers the eval score.

## 8. Build order
1. Typed event stream + rendering (small, unblocks everything; also fixes thought/memory conflation).
2. Chemistry: two pools, inhibition matrix, transformations, mood (pure code, fully unit-testable with scripted scenarios).
3. Appraisal -> impulse loop with the local fast appraiser; wire the existing LLM as the slow reappraiser.
4. Replace `apply_charge` additions with appraisal-plus-charge input.
5. Subconscious helper with read-only helpers and the validator.
6. Skill nodes and sandbox exploration.
7. Adapter learning.
Scenarios to write first (each with expected chemistry over time): shock then reassurance; slow-burning anger that turns to sadness; failure then repair; unresolved confusion turning to fatigue; mood biasing an ambiguous remark.

## 9. Open questions for Master
1. Are the time constants and the inhibition/transformation tables roughly right for the temperament you want, or should Aether be calmer/more reactive overall?
2. Should negative emotions ever be allowed to reach "stuck" levels (hours-long), or must a ceiling and a recovery path exist (my suggestion: ceiling plus idle recovery)?
3. Which helpers should run with no confirmation at all (my suggestion: read-only inside an allowed folder list you name)?
