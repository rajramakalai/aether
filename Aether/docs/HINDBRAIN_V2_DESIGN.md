> **Out of date (2026-10-30).** This describes an earlier design, much of which was removed because it was not real (Jev-Gemma engine, hippocampal working memory, attentional gate, motivation engine and goals, dopamine chains, old memory vault). For what Aether is now and what is pending, read `Aether/docs/AGENT_HANDOVER.md` and `Aether/mind/README.md`.

# Aether Hindbrain v2: involuntary memory & emotion

Status: design draft, not implemented. Supersedes the decision-call-based state of mind (COGNITIVE_ARCHITECTURE §25-26) once built.

## Goal
Memories and emotions should surface *involuntarily* and shape the next thought, instead of being computed by a per-thought LLM decision call. Memories are stored as a causal tree (what caused it, what was done, what the outcome was), and a validator keeps unrelated memories and unsafe tool calls out.

## Decision: new `Aether/mind/` package, not a new repo
The server, UI, TTS, trace store and Telegram bridge are reusable. The memory/affect/decision core (`memory_vault`, `multimodal_vault`, `jev_gemma_engine`, parts of `decision_model`, `state_of_mind`, `conscious_heartbeat`) is tangled and keyword-driven, so it is replaced behind the existing entry points, one stage at a time, with the old path kept until the new one passes its tests.

## Components
1. **Embedder** (`mind/embedder.py`): one interface, `embed(texts|images) -> unit vectors`. Backends: `google/embeddinggemma-2` (Apache-2.0, ungated, 740M multimodal, local GPU) and a remote one (Voyage / NVIDIA NIM) for the CPU-only cloud VM. Every stored vector records `embedder_id`; vectors from different embedders are never compared.
2. **Memory tree** (`mind/memory_tree.py`): nodes are *episodes* with `parent_id`: `goal -> action -> outcome -> lesson`. Each node stores: text, embedding, affect vector (12-d) at the time, Ω (mass), recall count, `caused_by` link, `outcome` (success / failure / pending), `lesson` (refined idea, one or two sentences). Failures stay as dead ends; successes distil into invariants. Replaces `causal_tree_vault.py` (keyword matching) and `MemoryVault.retrieve_salient_memories` (word overlap).
3. **Resonance** (`mind/resonance.py`): for each percept (speech, own thought, sensor event), cosine against all node vectors on the GPU, weighted by Ω and mood-congruence (current hormones vs the node's stored affect). Candidates above a threshold become *intrusions*. No LLM call here.
4. **Affect from memory**: a surfaced node injects its stored affect into the endocrine basin, scaled by activation x Ω. The percept's own gut reaction is a small readout (linear head) on the embedding, trained on affect labels already in the vault. No hash tokenizer, random weights or keyword tables.
5. **State of mind**: read from hormones by the existing matrix (`state_of_mind.translate_chemicals_to_state`). No decision call.
6. **Thought loop** (`mind/stream.py`): the forebrain prompt gets surfaced nodes and the felt state as ambient context; the thought is embedded and fed back as the next percept. Progress signals come from embeddings: *circular repetition* = high cosine to recent thoughts; *deepening* = sustained topical relevance with new content; novelty drives dopamine. Impasse and resolution are recorded explicitly when a step is written to the tree.
7. **Recall changes memory**: each recall raises Ω, increments recall count, and nudges the node's affect toward the current state (reconsolidation).
8. **Validators** (`mind/validator.py`), a cheap LLM gate used at two points:
   - *Memory filter*: only for intrusions that passed the resonance threshold, one batched yes/no call "is this relevant to what is happening now?", with a hard token budget and a cache. If the LLM is unavailable, fall back to a stricter threshold, never to keywords.
   - *Tool gate*: Needle picks a tool and arguments; the validator checks the call against the request, a read-only allowlist, and a path jail (resolved paths must stay under allowed roots) before anything runs. Writes and shell need confirmation.
9. **Writing memories** is the only place an LLM is required on the memory path: it extracts goal/action/outcome/lesson and affect labels from a finished episode.

## Deployment profiles
`AETHER_PROFILE=local-gpu | cloud-cpu` selects the embedder backend, whether the nano-model loads, and which provider chain the validator uses. This replaces the `IS_VM` guessing.

## Build order (each step shippable and tested)
1. Embedder + tests on the local GPU.
2. Memory tree + migration of existing `agent_memories.db` / `multimodal_memories.db` rows (re-embedded).
3. Resonance + intrusions, wired into `s2_atlas` and the heartbeat in place of word-overlap retrieval.
4. Affect injection from memory; drop the random Jev head and keyword bumps.
5. Embedding-based progress signals replace the per-thought progression call.
6. Validator for memories, then for tool calls.
7. Cloud profile.

## Evaluation (written before step 3)
A small fixed set of scenarios: related memory surfaces; unrelated one does not; a dead end is recalled before repeating it; a repeated topic strengthens one node instead of cloning; a reply to Aether's own question is not mistaken for background chatter. Run against old and new retrieval and report both.

## Findings from the first embedder test (2026-10-29, RTX 3060)
- `google/embeddinggemma-2` loads from the HF cache (ungated, 1.5 GB on disk, 1.5 GB VRAM, 768-d). It needs `sentence-transformers>=6.1` and `transformers>=5.21`, so Aether now has its own `Aether/venv` (`--system-site-packages`, gitignored); global Python is untouched.
- Related memories scored 0.82-0.85 against a websocket-proxy query; unrelated ones scored 0.64-0.70. The gap is real but small, so a raw cosine threshold alone will let unrelated memories through. This supports the validator step (design item 8).
- Latency is about 89 ms per single-text call in fp32, slower than the 10 ms assumed above. To be tuned (half precision, batching) before the resonance loop depends on it.
- Installing newer `huggingface-hub` in the venv conflicts with `whisperx` (needs <1.0). Only matters if Aether itself imports whisperx; not checked yet.

## Associative expansion while thinking (design, not built)
Today a percept resonates once, before the thought is written (`ThoughtStream.step`). A human mind keeps doing it mid-thought: the thought itself pulls up neighbours, the reminiscence changes the thought, which pulls up more.

1. **Bursts, not whole thoughts.** The thinker writes one short burst (a sentence, about 25 tokens), not a full paragraph.
2. **Every burst is a percept.** Embed it, run `Resonance.perceive`, and hand the survivors back as ambient context for the next burst. Resonance costs one embedding (tens of ms), no LLM.
3. **Surrounding memories come from the tree, not only from similarity.** A surfaced node activates its parent goal, its sibling actions and its `caused_by` link, with spreading activation that decays by hop (for example 0.5 per hop) and joins the same buffer as direct hits. A lesson reminds you of the failure that caused it, and the failure of the next attempt.
4. **Reminiscence is a prompt mode.** When a node activates strongly (above a second threshold), the next burst is asked to recall it in the first person ("this reminds me of...") instead of merely being told the fact.
5. **The thought ends by settling, not by a counter.** Stop when new bursts stop surfacing anything new (the buffer is saturated), when a burst is circular, or when dopamine falls below the settle line. A hard cap on bursts protects the token budget.
6. **Cost.** Each burst is one LLM call, so a five-sentence thought is five calls. Mitigation: stream tokens and cut at sentence boundaries, resuming from the prefix, or run bursts on a small fast model and keep the large one for the final answer. The validator is invoked once per burst on new intrusions only (it is already cached).
7. **Eval.** A scripted scenario where the second memory is reachable only through the first (not by the original stimulus) must surface by the end of the thought.

## Corrections from Master (2026-10-29): to be folded into the design above
These supersede items 3-5 of "Components" (resonance affect, state of mind, progress signals) where they conflict. Not implemented yet.

1. **Models understand states of mind, not chemistry.** An LLM / decision model / reranker can read a conversation and judge the *state of mind* (curious, wary, warm, frustrated...). It cannot judge hormone levels. So the pipeline is: appraisal model -> state of mind -> deterministic conversion to chemical impulses -> endocrine dynamics. The v2 code built so far reads the state *off* the hormones and never appraises; that direction must be restored (appraisal in, chemistry downstream).
2. **The appraiser is the core and must run many times per second.** That rate is what simulates emotional impulses. Fast decision models / rerankers score the current percept against the state-of-mind candidates continuously, not once per thought. Rate limits matter: the quota ledger caps NVIDIA at 35 requests/min, Jina 60, Voyage 30, which is under 1 call/s; several per second is only reachable with a local model on the GPU.
3. **Emotions persist and interact.** Raised emotions should last (minutes to hours, with a slower mood layer beneath), and can be negated or transformed by conflicting emotions (relief cancels alarm, pride softens contrition, anger can sour into sadness). See "Emotion dynamics: current state" below.
4. **The embedder improves with use.** What and how memories are stored (distilled form, links, outcomes) should feed back into the embedding space over time (for example a learned projection or fine-tune on pairs the system itself judged related or unrelated).
5. **Spreading activation** (previous section) is to be revisited with these in mind; do not build it yet.

### Emotion dynamics: current state (audited)
`core/endocrine_basin.py`: 13 channels with independent exponential decay. Time constants (not half-lives): alarm 45 s (900 s above 0.6), anger 60 s, friction 90 s, pain 120 s, sooth 120 s, sadness 300 s, contrition 300 s, confusion 45 s; equanimity relaxes to 0.85 over 1 h; pride/curious/bonding do not decay at all. Each conversational turn burns a further 20% of the negative channels. The only interaction is opponent-process titration: reassurance quenches alarm and produces a relief rebound. There is no general antagonism, no transformation between emotions, and no slow mood layer. Memory charges in v2 (`mind/affect.apply_charge`) are plain additions.
