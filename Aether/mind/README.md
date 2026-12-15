# Aether `mind/` package: guide for any agent working here

Embedding-driven involuntary memory and emotion. Design: `Aether/docs/HINDBRAIN_V2_DESIGN.md` (v2 plan and Master's corrections) and `Aether/docs/MIND_PROPOSAL_EMOTION_AND_SUBCONSCIOUS.md` (emotion dynamics, event stream, iris, deferred helpers). Master's decisions at the top of the proposal win over anything lower in it.

## Run the tests (use the Aether venv, it has the newer transformers the embedder needs)
```
cd Aether
venv/Scripts/python.exe -m pytest -q tests/test_mind_*.py
```
`test_mind_chemistry.py`, `test_mind_memory_decay.py`, `test_mind_validator.py` need no model. `test_mind_resonance.py`, `test_mind_stream.py`, `test_mind_service.py` load EmbeddingGemma 2 on the GPU (about 20 s first time).
Switch the whole mind off with `AETHER_MIND_V2=0` (the old path is still in `core/`).

## Module map (one job each)
| File | Job | Needs a model? |
|---|---|---|
| `config.py` | Every tunable number, as pydantic models (`MindConfig`). Edit values here, not logic. | no |
| `embedder.py` | `Embedder` protocol + EmbeddingGemma 2 backend. Vectors carry `embedder_id`; never compare across ids. | yes |
| `memory_tree.py` | SQLite tree: goal -> action (outcome, lesson). Dedup/potentiation, recall plasticity, slow deterioration (`decay`). | embedder |
| `affect.py` | Charge helpers: felt state minus baseline; mood congruence. | no |
| `chemistry.py` | `Chemistry(EndocrineBasin)`: fast fade, inhibition, `apply_cue` transformation, fatigue, injection budget. | no |
| `iris.py` | `Iris` (overload -> aperture, closes fast / reopens slow) and `LoopGuard` (refractory + habituation). | no |
| `resonance.py` | Percept -> embed -> gate -> surface memories -> inject their emotion once -> recall. The closest match by similarity always keeps a place; mass and mood rank the rest. Uses iris and guard. | embedder |
| `validator.py` | `MemoryValidator` (batched LLM relevance filter) and `ToolValidator` (allowlist, path jail). | llm (optional) |
| `events.py` | Typed event stream (`EventType`, `Origin`), tagged rendering for prompts, and `EventLog` (SQLite ring buffer, `data/mind_events.db`). Wired: S2 chat prompt and heartbeat prompt carry an `<experience_stream>`; `GET /api/aether/events` exposes the log. | no |
| `appraiser.py` | `FastAppraiser` (zero-shot state-of-mind probabilities from the embedder) and `AppraisalLoop` (phasic+sustained impulse into `Chemistry`, cue rules, background thread). | embedder |
| `readout.py` | Felt state of mind from the hormones, by deviation from rest; a resting mind reads as grounded equanimity. Replaces the old absolute-level matrix for the mind. | no |
| `state_examples.py` | Example situations per state; averaged with the description to form each appraiser prototype. Extend here, never copy held-out sentences. | no |
| `writer.py` | `MemoryWriter`: an episode of events -> distilled goal/actions/outcomes/lesson (LLM), verbatim quotes verified against the source text, provenance (`source_ref` = event ids). Writes nothing when no model can distil. | llm |
| `social.py` | `SocialReader` (talk less/more, duration, yes/no from example situations) and `SocialMind` (restraint that fades, hurt/irritation/contrition, wait-then-ask, answers label the decision log). | embedder |
| `stream.py` | `ThoughtStream` loop (percept -> memories -> thought -> embed -> repeat). Reference implementation, tests only. | embedder |
| `topics.py` | `TopicTracker`: after each reply, one small call (route `tracker`) says whether the exchange is still on the topic, which held memories it is still about, and a one-line running summary. `TopicLog` keeps today's topics in `mind_events.db`. | llm |
| `introspection.py` | `Introspection`: about once a day (from the explorer's cycle) she looks back over all her episodes at once, grouped by what they bring to mind, thinks it over (turn 1) and keeps cited reflections and questions (turn 2, route `introspection`). | embedder, llm |
| `service.py` | Process-wide `get_mind()` used by `core/s2_atlas.py` and `core/conscious_heartbeat.py`. Also holds what was just recalled in mind while the talk stays on it, and calls the tracker (`after_reply`). | embedder |

## Invariants (do not break)
1. Models judge states of mind; chemistry only changes through `Chemistry` (`inject_impulse`, `add_charge`, `apply_cue`). Nothing outside it writes `chemicals` directly.
2. A memory injects its emotion once, when it enters the buffer, and only through `LoopGuard` and the iris gain.
3. Memory emotion deteriorates (`MemoryTree.decay`) toward `charge_floor_fraction` of its charge; it never reaches zero. Recall resets the floor.
4. The forebrain has no memory-search tool. Memories arrive by resonance.
5. Vectors from different `embedder_id`s are never compared.
5b. The validator runs *inside* `Resonance.perceive` (the `accept` hook), before any emotion is injected, the buffer is touched or a recall happens. A rejected memory leaves no trace. Its question is "would a thoughtful person be reminded of this?", not "is it useful?".
5c. `readout.read_state` marks entries `dominant`; below `DOMINANT_MIN` it returns the calm state first and callers must not log it as a feeling.
6. All time-dependent classes take an injectable `clock`; tests use a fake clock, never `sleep`.
7. New constants go in `config.py`.
8. Appraisal only *raises* channels toward a state's profile. Lowering comes from fading, mutual inhibition and cues. (Otherwise mild states drag equanimity below rest.)
12. Every LLM pass names a role (`call_llm_gateway(..., role=...)`); `llm_routes.json` maps roles to
    provider:model lists. No code names a provider (`tests/test_llm_routes.py` enforces it).
10. Memories are written only by `MemoryWriter` and by the explorer (`explorer/explorer.py`, what she read: question
    as goal, the reading as action with outcome and lesson; it may also add an update under an old memory it
    contradicts) and by `Introspection` (a reflection: "Looking back over my memories, I noticed: ..." as goal, the
    memories it rests on as its step). `MemoryWriter` covers conversation episodes via `MindService.consolidate_pending`, heartbeat chains via `consolidate_chain`, which falls back to `record_episode` with provenance if no model answers. Episodes end at a quiet gap (`WriterConfig.idle_s`); a failed distillation leaves the events pending and is retried. A quote is kept only if it occurs verbatim in the source events. Dead ends must be recorded as FAILURE actions (the prompt requires it).
9. The appraiser has a `_neutral` pseudo-state (examples in `state_examples.NEUTRAL_EXAMPLES`); when it wins, nothing is injected. Held-out check: `tests/heldout_appraisal_set.py` (HELDOUT and HELDOUT_NEUTRAL).

11. In mutual inhibition a channel suppresses only by what is raised *above its resting level*; a resting mind must not add suppression on top of the fading already in the time constants. (Found by building the visualizer: calm equanimity had been wiping out anger and alarm in seconds.) `docs/visualizer/sim.cjs` mirrors `chemistry.py` and `iris.py`; change both together.

## Visualizer
`docs/cognitive_architecture_visualizer.html` is generated: `venv/Scripts/python.exe scripts/build_visualizer.py` runs the real chemistry, iris, appraiser, resonance maths and memory decay, runs the JavaScript port under Node and refuses to write the page if it differs from the Python (parity check), then fills `docs/visualizer/template.html`. The original page is kept as `cognitive_architecture_visualizer_v1.html`. Rebuild after any change to dynamics or `config.py`.

## Not built yet (see the proposal)
Slow LLM reappraisal (the fast appraiser cannot tell "my error" from "their error", so OWN_ERROR/LOSS cues are unused); spreading activation; distilled-memory writer with `source_ref`; subconscious helpers (deferred); embedding adapter learning; cloud profile.

## Known issues
- Distillation takes about 25 s through the gateway (it cascades through model profiles). Conversations and heartbeat chains (`consolidate_chain_async`) both distil on background threads, so neither waits for it.
- The writer's quality was checked on one realistic episode (dead end, success, quotes, chit-chat skipped); it has not been evaluated on a broader set.
- Dedup now compares goal-text-only vectors (`goal_embedding`); goals written before this column existed fall back to their full vector.
- Live checks done (real LLM, real embedder, temp memory): 3-turn chat at 30 s spacing and a 5-step heartbeat chain. Iris stays below 0.25 at realistic pacing. Heartbeat memory surfacing was exercised live with a matching topic (memories surfaced and shaped the thoughts). NOT yet exercised: the web UI end to end and Telegram.
- Memory mass grows about +0.5 per recall; in a long chat on one topic it could climb toward the cap quickly. Watch item.
- Appraiser accuracy is 29/30 on the held-out set (`tests/heldout_appraisal_set.py`); the one miss is a polite "Sorry, which file did you mean?" read as contrition. The held-out set is small and written by the same author as the examples, so treat the number as a regression guard, not proof.
- `tests/test_conversation_window.py` fails (response score 0.16 vs 0.8) in the old turn arbiter path, unrelated to `mind/`.
- Embedder is about 89 ms per call (fp32); not tuned.

## Remembering in conversation
- **Time sense.** Every surfaced memory carries `when` ("about 3 weeks ago", "about 5 months ago, around May";
  `stream.rough_age`), and the reply prompt carries `<now>`. The prompt describes memory as something that comes
  back on its own; there is no recall tool and no amnesia framing (S2 and heartbeat prompts).
- **The whole story.** A memory comes back as its story (`MindService._story`): each step with how it went, the
  lesson, and words said at the time (quotes), capped at 900 characters. Nothing is summarized at recall.
- **Held in mind.** A memory recalled in conversation stays in the prompt (`still_in_mind`) while the talk is on
  it: the tracker's verdict on the last exchange decides; if it did not answer, a cosine check of her last reply
  plus the new line (`HELD_ON_TOPIC_COSINE`, measured: keeps 64% of on-topic turns, 29% of off-topic). It fades
  after two turns off topic, at most `HELD_MAX_TURNS` after it last came back on its own; at most 3 at once.
- **Today.** `<earlier_today>` in the reply prompt lists today's topics oldest first: the last 8 as their running
  summary, earlier ones by name. This is what lets her recap the morning after those messages left the 10-message
  conversation window.
- **Topic-sized episodes.** `consolidate_pending` also ends an episode where a new topic began, so one memory is
  about one thing (before: chopped every 20 events, e.g. "hill holiday and nginx restart").
- Benchmark: `benchmarks/memory_recall/run_memory_recall.py` (59 turns over a seeded 28-episode life, LLM judge).
  An earlier run: invented memories 0, follow-ups recalled 8/9 (89% of facts used), recap of the morning and of a
  question 45 turns back both right. The judge varies by up to ~0.5 between runs on identical replies.
  The latest run's table is in the top-level README.

## Exploring on her own (`explorer/`, its own process)
Started by the server (`explorer/launcher.py`, one instance, pid in `data/explorer.pid`, log `data/explorer.log`,
stops with the server; `AETHER_EXPLORER=0` turns it off). While Master is away it reads what is new (GitHub release
notes of the projects she runs on, ToolScout, NewsMemory, YTDigest; the suite collects those on the cloud VM, so
while she runs elsewhere they are read from there through the Society API, `feeds.vm_sources`), picks what is related yet not quite known
(curiosity = information gap, release notes and tools first), reads it as herself (and the README or page behind a
thin item), writes what she found into the memory tree (so it surfaces in conversation, with when) and keeps her
own list of open questions (`data/explorer.db`).
- **Her own list.** A question carries the pull of the item that raised it, and its follow-ups (from the explorer
  and from the heartbeat) carry the same pull, so she follows a line of thought unless something new pulls harder.
  At most 12 are open; the weakest, and any she does not get to within 3 days, go dormant (kept, not dropped). A new
  item that bears directly on a dormant question, or on one she found no answer to, opens it again with fresh tries
  and is read for it (`woken` in the cycle). Only her review drops questions: about once a day she merges, drops,
  re-weighs (on the same scale as item interest) and adds up to two new ones. A finding that overturns an old
  lesson revises that memory.
- **Feelings set the pace** (her latest feeling event): eager states halve the wait and the rest, fatigue doubles
  the wait and triples the rest, an unsettled mind stays near Master; three empty cycles in a row and she is bored
  and wanders further (half the interest threshold).
- **Aspirations** (`explorer/config.py` `ASPIRATIONS`, `explorer/aspirations.py`): four never-ending ones (grow
  into myself; family prosperity; systems that run reliably at no cost; grow what I can do). Their topics are what makes a headline
  "connected". Every question is filed under the aspiration whose topics it is closest to (follow-ups inherit; below
  `connected_low` it is plain curiosity). There is no percentage: how one is going is what she found out, is asking
  and is waiting on under it (`GET /api/aether/aspirations`, the cockpit's Aspirations panel).
- **Thinking** (`core/conscious_heartbeat.py`). Her idle thoughts are only about real findings: the newest one from
  the last 3 days that she has not thought over gets a train of up to 3 thoughts (what it means for its aspiration;
  what it changes and what is still unknown; one question worth asking next, which goes on her list as a follow-up).
  She is given only the finding, its source and her memories, and told not to add facts. With nothing new she is
  quiet; a failed model call records no thought; going in circles ends the train without a question.
- **Looking back** (`mind/introspection.py`, `Explorer.look_back`). About once a day (at least 20 h apart, 5 new
  episodes since, 10 in all; numbers in `IntrospectionConfig`) she is shown all her episodes in one prompt, not as a
  conversation: grouped by what they bring to mind (two memories belong together when closer than 90% of all pairs of
  her memories, by her own embedder), each with when, what she felt, how often it came back, dead ends, lesson, and
  the closest memories outside its group. Past ~120k characters the newest since the last look back and the
  weightiest are kept, plus 3 left out at random. Turn 1: she thinks it over freely (what she keeps coming back to,
  what moves her, what she avoids, where her lessons disagree, what matters to her and why, who she is becoming).
  Turn 2: she keeps at most 4 reflections and 2 questions as JSON with the memory labels they rest on. A reflection
  must rest on at least 2 lived memories (earlier reflections do not count), or it is set aside and reported; kept
  ones go into her memory tree and come back by resonance (noticing the same thing again strengthens the old one).
  Questions go on her list. The cycle (`looked_back` / `nothing_kept` / `look_back_failed`) carries what she thought
  and the whole prompt; Inner life shows both. Tried on 67 real episodes (copy of the local memory, 2026-11-01): 44k
  characters, 89 s on `omniroute:auto/smart`, 2 reflections and 1 question, every citation checked by hand and right.
- Budget: 30 explorations a day; reading is done here, anything that has to be run goes to a helper (below).
- **Ways to find things out** (`explorer/methods.py`). For an open question she first picks how herself: a web
  search (Tavily, 20 a day; the best result's page is read too), her own code and docs (stale docs skipped), her
  unread feeds, or a helper. She is shown each way's track record and what she already tried for that question;
  a way that is not set up or whose allowance is spent is not offered. Every try and whether it answered is kept
  (`explorer.db` `tries`). Her related memories come with every question, so they need no way of their own.
- **Her own plan per aspiration** (`Explorer.plan`). About once a day for each aspiration (oldest first) she looks at
  what she found, where she got stuck and what she still asks under it, and says what she knows and does not know.
  Then she picks at most 3 moves: a question (on her list), an experiment (to a helper), a proposal for Master, or an
  ability she lacks. Nothing is planned for her; she is given only the kinds of move. Proposals and missing
  abilities must cite the findings or dead ends they rest on, or they are set aside; they wait for Master
  (`explorer.db` `moves`, status `for_master`; `GET /api/aether/aspirations`). Master answers them in the
  cockpit's Aspirations panel (Accept / Reject, optional note; `POST /api/aether/moves/{id}/answer`); the answer
  goes back on the move, so her next plan sees it, and into her memory, his note as the lesson. She can also
  bring one up herself while they talk (`explorer/asking.py`): up to two waiting moves are in her reply prompt, she
  marks the one she raises, and his next reply is read for an answer, recorded the same way when it is one.
  Nothing reaches him half-explained: each one first gets a plain-language brief (terms explained, choices and what
  they mean, her recommendation, what she could not find out) and a check that it really needs him; otherwise it is
  set aside. Master reads them in full on the "For you" page (`/asks`).
- Thresholds are fractions of the embedder's own similarity scale (`explorer/calibration.py`).
- **Curiosity tree** (`/curiosity`, cockpit header link; `GET /api/aether/curiosity-tree`, `explorer/curiosity_tree.py`):
  what set each question off, follow-ups as branches, the heartbeat chains about each question (every step marked
  deepened / circled / stuck / concluded) and how it ended, built only from `explorer.db`, `thought_traces.db` and
  `mind_tree.db`. Chains link by the `goal_id` in their trace telemetry (older ones by topic text).

- **Inner life** (`/mind`, cockpit header link; `GET /api/aether/inner-log`, `mind/inner_log.py`): every memory
  episode, and one timeline of explorer cycles (with the items she weighed, `considered`), thought steps (with the
  prompt and how each was judged), recalled memories, feelings, conversation and memories written. Read only.

## Handing work to helpers (`explorer/society.py`, Society on the VM)
What reading cannot settle, a Society worker on the cloud VM can try: read pages (`web_fetch`) and run small Python
experiments in an E2B sandbox. Nothing else: no shell on the VM, no Telegram, no spawning, no file writes. Limits: 8
tasks a day and 10 sandbox runs a day on the VM (`DELEGATE_TASKS_PER_DAY`, `DELEGATE_SANDBOX_RUNS_PER_DAY`); 6 a day
from the explorer (`handoffs_per_day`). Off unless `SOCIETY_API_URL` and `SOCIETY_API_TOKEN` are set (Aether/.env).
- **Two ways in.** The explorer asks for a `try_it` task when it reads something it cannot answer; Master can say
  "ask a helper to ..." (reflex intent `DELEGATE_TASK`, `System2Atlas._delegate`). Either way the question waits on her
  list (status `waiting`) and the prompt shows it as `waiting_on_helper`; she says it was handed over only when the VM
  accepted it, and says why when it did not.
- **Coming back.** The explorer polls (even while Master is around) and settles a finished task from what the
  worker's tools returned, not from its summary; with no tool output it is never a finding. A failed task, or one
  silent for 12 hours, gives the question back to her.
- **VM side.** A separate delegation service on the VM (part of the private project, not in this repository) runs
  Aether's tasks one at a time, behind a bearer token. The sandbox key lives only in that service's environment, so
  other workers cannot spend sandbox credit. Tests: `tests/test_explorer_handoff.py`,
  `tests/test_delegate_in_conversation.py`.
- Benchmark: `benchmarks/explorer_quiet_day/run_quiet_day.py` (real feeds plus planted items, then asks her the
  next morning).

## Tempo (speed of the inner life)
`mind/tempo.py` owns the mind's clock. `get_tempo().now()` is mind time: chemistry, iris, loop guard, working-memory
buffer and appraisal all read it, so scaling it changes every time constant at once. `scale` 1.0 is real time,
0.25 "human", 0.05 "dreamlike", 4.0 fast-forward; `pause()` freezes everything; `step()` lets one waiting thought
through. The heartbeat waits with `tempo.sleep()` and `MindService.surface()` calls `tempo.dwell()` between its
stages (hearing, remembering, appraising) so slow motion can be watched. Model and embedder latency is real work and
is not scaled. API: `GET/POST /api/aether/tempo`; the cockpit header has the control. Tests: `tests/test_mind_tempo.py`.
Rule: new time-based mind code must take its clock from `get_tempo().now`, never `time.time()`.

## Addressing gate (should Aether speak?)
`mind/gate.py`, no language model. Order: answer to Aether's open question, push-to-talk, request to talk less, complaint
about silence, memo cue, name as vocative, non-owner voice, then a logistic regression over the EmbeddingGemma vector plus
"Aether spoke in the last 10 s". Speaks at p >= 0.6 plus restraint (see Social mind). Actions: speak, observe, note,
wait (unsure: listening further), ask (still unsure: a question about the closest memory, sent as CLARIFY). Weights: `mind/gate_model.npz`; train with `scripts/train_addressing_gate.py` from `mind/gate_data.py`
(hand-written, English + romanised Tamil). Never train on `tests/heldout_addressing_set.py`. `CognitiveDecisionModel.evaluate`
uses it first (`AETHER_ADDRESS_GATE=0` restores the old LLM/reranker chain). Held-out 50/55 (1 interruption, ~95 ms);
the old chain scored 27/55 with 28 interruptions at ~2.3 s. The data is authored, not recorded: log real decisions and
correct them to grow the set.

## Social mind (restraint, doubt, asking)
`mind/social.py` (examples in `mind/social_data.py`, numbers in `SocialConfig`). No phrase list: `SocialReader` compares an
utterance with example situations (mean of the 3 closest) and needs a margin over everyday neutral speech. It reads
"talk less", "talk more / why were you silent", how long a request is meant (moment, unspecified, today, until told) and
yes/no answers. Romanised Tamil examples are used only in Tanglish mode (the embedder barely separates "pesadha" from
"pesala"). `SocialMind`:
- "Talk less" raises `restraint` toward 1, which fades exponentially (15 min / 1 h / 6 h / 72 h time constants), raises the
  speak threshold toward 0.95 and blocks questions; Aether feels a small hurt (sadness via `inject_impulse`).
- "Talk more" keeps 20% of the restraint. If a request to hold back is behind the silence, Aether is irritated and the
  quote of that request goes into the experience stream as a feeling, so the forebrain can justify itself; otherwise it is
  contrite.
- The embedder barely tells "you kept quiet" from "he kept quiet". While restraint >= 0.30, a line that leans toward a
  complaint without reaching the margin is put to the LLM as one yes/no question (the `gate` route in
  `llm_routes.json`, 4 s timeout, ~0.2 s measured with Groq qwen3.8-27b); no answer means no complaint. Adding examples instead only traded one error for another.
- Unsure (0.30 <= p(speak) < threshold): the first time it waits (20 s window); if the next utterance, judged together with
  the held one, still leaves it unsure, it asks "Are you talking about <closest memory>?" only if a memory is >= 0.55 close,
  restraint <= 0.3 and fewer than 3 questions this hour. The yes/no answer (30 s window) labels the wait and ask rows in the
  decision log, so asking trains the gate.
- Exception to the tempo rule: social time is wall-clock (`clock=time.time`), because "not today" is about the owner's day.
  Restraint survives restarts in `data/social_state.json`; the doubt and the open question do not.
- `CognitiveDecisionModel._wire_gate_to_mind` connects it to the live chemistry, the event stream and `MemoryTree.similarities`
  (read-only, no recall plasticity). It is skipped under pytest.
- Held-out (`tests/heldout_social_set.py`): directives 15/18 with 0 false "talk less", durations 6/6, answers 7/8 ("uh huh"
  is missed). The margin (0.03) was tuned on this set, so it is partly seen; treat as a regression guard. Addressing
  held-out with the social mind: 49/55; the 6 misses have the same classifier probabilities as before.
  Complaints that name what was missed (`COMPLAINTS`, written after the live run): reader alone 11/16, with the LLM
  check while holding back 14/16; the 2 left are look-alikes the reader itself calls "more" ("you should have seen the
  traffic").
- Not built: tone of voice (the reader only sees text), a UI showing restraint, phrasing questions with the LLM (they are a
  fixed template), any check that the forebrain actually uses the justification quote well.
