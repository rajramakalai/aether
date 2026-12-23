# Aether

**An always-on, stateful AI voice and chat companion built with involuntary associative memory, simulated affect dynamics, independent honesty verification, autonomous exploration, and sandboxed tool building.**

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.110%2B-009688?logo=fastapi&logoColor=white)
![SQLite](https://img.shields.io/badge/SQLite-WAL-003B57?logo=sqlite&logoColor=white)
![PyTorch%20%2F%20ONNX](https://img.shields.io/badge/PyTorch%20%2F%20ONNX-Local%20Embeddings%20%26%20Voice-EE4C2C)
![Status](https://img.shields.io/badge/Status-Personal%20R%26D%20(Public%20Mirror)-6366F1)

**Watch the demo (5:49):** [Aether: an AI agent that builds and tests its own tools](https://youtu.be/nrjDiece_Cs) *(recorded on a newer version than this public release)*

**Showcase & Feature Guide:** [Portfolio](https://raj-ai.rajramakalai.workers.dev/) · [Meet Aether](https://raj-ai.rajramakalai.workers.dev/meet-aether) · [Interactive Architecture Visualizer](Aether/docs/cognitive_architecture_visualizer.html) *(the live Aether instance itself stays behind login; only the public overview pages are exposed)*

---

## Why Aether Exists

Most AI assistants are stateless request-response wrappers: they sit idle until prompted, rely on an explicit `search_memory` tool call (or drop facts when the context window rolls), speak in one flat tone, and trust their own reply without checking whether it matches the evidence.

Aether explores a different architecture: **a persistent, single-mind companion that keeps running between conversations** on a small Linux VM (with an optional local workstation GPU helper over SSH).

| Typical Chat Wrapper | Aether |
| :--- | :--- |
| Idle between user prompts | Runs an inner **conscious heartbeat** and a separate **autonomous explorer** subprocess between turns |
| Explicit tool-call RAG or flat vector lookup | **Involuntary associative recall** (embedding similarity + recall mass + mood congruence), filtered by an LLM relevance validator before injection |
| Raw chat transcripts kept or truncated | Distils conversations into **goal → action → outcome → lesson** episodes in a SQLite memory tree, with verbatim quote verification |
| Static persona / mood label | **13 simulated chemical channels** mapped to **15 canonical states** with exponential decay, mutual inhibition, fatigue, and an attention aperture (`Iris`) |
| Prompted to "be honest" | **Two-mind / overseer verification** re-checks replies that drew on memories or tools against the actual evidence |
| Fixed, hardcoded tool list | Drafts, validates, and tests small Python tools inside **E2B Firecracker sandboxes**, with owner approval gates for keyed tools |
| Silence-threshold VAD | **Silero VAD** + **Smart Turn v3.2** end-of-turn classification + **addressing gate** (silence vs. passive note vs. reply) |

---

## Architecture Overview

Aether splits into **two core OS processes** on the primary host, plus two optional companion processes (a remote `gpu-helper` workstation and a Telegram daemon). Everything persists in local SQLite databases (WAL mode) under `Aether/data/` — no external vector database or message broker is required.

```mermaid
flowchart TB
    subgraph Clients["Clients and Interfaces"]
        UI["Web Cockpit, Inner Life, Curiosity\nFastAPI Templates + OpenUI"]
        Guest["Invited Guest Page\n/join · hashed cookie"]
        RoomUI["Agent Room\n/room · model and agent advisors"]
        TG["Telegram Daemon\noptional subprocess"]
    end

    subgraph Primary["Primary Host — Aether FastAPI, port 5014"]
        MW["Access and CORS Middleware\ncore/access.py · deny-by-default"]
        S1["System 1 Reflex and Voice Gate\ns1_reflex, turn_detector, voiceprint"]
        S2["System 2 Forebrain\ns2_atlas · streaming, genui, pointing"]
        OV["Two-Mind / Overseer Check\ncore/overseer, mind/two_minds"]
        HB["Conscious Heartbeat\nidle thought chains, resting gate"]
        WS["Tool Workshop and BG Lookups\ntool_workshop, bg_lookups, public_web"]
        RM["Agent Room Service\nroom/router, service, store"]

        subgraph Mind["mind/ — Episodic Memory and Affect"]
            RES["Resonance + Validator\nsimilarity · mass · mood"]
            CHEM["Chemistry + Iris + LoopGuard\n13 channels to 15 states"]
            MT["MemoryTree SQLite\nepisodes, decay, reshaping"]
            WR["MemoryWriter and TopicTracker\ndistillation + verbatim quotes"]
        end

        RT["Role-Based LLM Router\ncore/llm_routes, omniroute_client"]
        EXP["Autonomous Explorer Subprocess\nexplorer/ · feeds, curiosity, ledger"]
    end

    subgraph External["External and Optional Boundaries"]
        AUTH["Forward-Auth Service\nAETHER_CLOUDAUTH_URL"]
        LLM["LLM Gateway / Providers\nOpenAI-compatible, Groq, Gemini, Mistral, NVIDIA"]
        E2B["E2B Firecracker Sandbox\nisolated tool execution"]
        GPU["Optional gpu-helper Role\nreverse SSH tunnel: embed, TTS, ASR"]
    end

    UI --> MW
    Guest --> MW
    RoomUI --> MW
    TG --> S2
    MW -. "cookie or Bearer check, fail-closed" .-> AUTH
    MW --> S1
    MW --> S2
    MW --> RM
    S1 --> S2
    S2 <--> RES
    RES <--> MT
    RES <--> CHEM
    S2 --> OV
    S2 --> WR
    WR --> MT
    S2 --> WS
    WS --> E2B
    HB <--> Mind
    EXP <--> Mind
    EXP --> E2B
    S2 --> RT
    OV --> RT
    HB --> RT
    EXP --> RT
    RES --> RT
    RM --> RT
    RT --> LLM
    Mind -. "embeddings" .-> GPU
```

### Scale of This Public Codebase

Verified against the repository files (excluding `Aether/tests/`, `Aether/benchmarks/`, and excluded private modules):

- **111 non-test Python modules** (~32,200 lines) under `Aether/` — `core/` (45), `mind/` (31 + `gate_model.npz` + README), `explorer/` (18), `room/` (5 + UI), `scripts/` (7, incl. `openui/make_schema.py`), `tools/` (1), `telegram/` (1), and entrypoints (`server.py`, `config.py`, `asr_service.py`) — plus 4 helpers in `shared/`
- **84 HTTP endpoints** (`73` in `Aether/server.py`, `11` in `Aether/room/router.py`)
- **96 automated test files** under `Aether/tests/`
- **5 Jinja/HTML cockpit views** (`aether.html`, `mind.html`, `asks.html`, `curiosity.html`, `turn_clips.html`) plus the standalone `room/page.html`

---

## Core Engineering Subsystems

### 1. Involuntary Associative Memory & Decay (`Aether/mind/`)
- **Structured episodes, not transcripts** (`memory_tree.py`, `writer.py`): Conversations and idle thought chains are distilled into `goal → action (SUCCESS | FAILURE | PENDING) → outcome → lesson` nodes with `source_ref` provenance pointing back to the SQLite event ring buffer (`events.py`). Quotes are stored **only** if they appear verbatim in the source events.
- **Resonance without a search tool** (`resonance.py`, `embedder.py`): The forebrain has no `search_memory` tool. Each percept is embedded (default backend: `google/embeddinggemma-2`, tagged with `embedder_id` so vectors from different models are never compared) and ranked by embedding similarity, recall mass, and mood congruence (`affect.py`). The single closest match by similarity always reserves a slot; mass and mood rank the rest.
- **Pre-injection LLM validator** (`validator.py`): A batched LLM relevance gate runs *inside* `Resonance.perceive` before a memory touches the prompt, increments its recall count, or injects emotion. Rejected memories leave no trace.
- **Mass plasticity & slow decay** (`memory_tree.py`): Recalling a memory increases its mass and shifts its emotional charge slightly toward the current mood. Unused memories decay hourly toward a non-zero floor (`charge_floor_fraction`), with stronger emotional charge decaying more slowly.
- **Working-memory persistence & topic boundaries** (`topics.py`, `service.py`): `TopicTracker` tracks whether turns remain on the same topic, keeps recently surfaced memories in a bounded `still_in_mind` slot while on topic (max 3 at once), and splits consolidation at topic boundaries so episodes stay focused.
- **Daily introspection & memory reshaping** (`introspection.py`, `reshaping.py`, `chains.py`): About once a day (configurable via `IntrospectionConfig`), Aether reviews grouped episodes across her memory tree, writes reflections that must cite **at least 2 lived memories**, and keeps superseded versions when a newer finding contradicts an earlier lesson.

### 2. Simulated Affect & Attention Dynamics (`Aether/mind/`, `Aether/core/`)
- **13-channel endocrine basin** (`core/endocrine_basin.py`, `mind/chemistry.py`): Continuous channels (`alarm`, `anger`, `friction`, `fatigue`, `pain`, `sadness`, `contrition`, `sooth`, `confusion`, `equanimity`, `pride`, `curious`, `bonding`) evolve with per-channel decay, fatigue, an injection budget, and mutual inhibition computed *above resting baseline* (preventing resting equanimity from wiping out transient signals).
- **15 canonical states** (`core/state_of_mind.py`, `mind/appraiser.py`, `mind/readout.py`): `FastAppraiser` embeds events against prototype descriptions/examples (plus a `_neutral` pseudo-state) and raises channels toward matching states; `readout.py` reads the dominant felt state by deviation from rest.
- **Feedback-loop guards** (`mind/iris.py`): `Iris` narrows recall gain under high affective load (closes fast, reopens slowly), while `LoopGuard` enforces refractory windows and habituation so the same memory cannot trigger a runaway emotional spike.
- **Per-person composure** (`mind/composure.py`, `mind/feelings.py`): Tracks interpersonal affect separately per speaker so friction with one person does not bleed into a conversation with another.
- **Parity-checked visualizer** (`scripts/build_visualizer.py`, `docs/visualizer/sim.cjs`, `docs/cognitive_architecture_visualizer.html`): The standalone HTML simulator mirrors `chemistry.py` and `iris.py` in JavaScript; the build script runs both Python and Node and refuses to emit the page if their trajectories diverge.

### 3. Honesty Verification & Two-Mind Check (`Aether/core/overseer.py`, `Aether/mind/two_minds.py`)
- Replies grounded in recalled memories or tool outputs can be audited by a separate verifier/overseer pass against the actual evidence available on that turn.
- `core/what_master_heard.py` tracks approximately how much of a spoken reply played before the user interrupted, so the next turn does not assume the listener heard the uncut ending.
- `core/preferences.py` stores explicit owner talk-style preferences (scoped as temporary or lasting) inspectable and deletable from the UI.

### 4. Autonomous Exploration & Aspirations (`Aether/explorer/`)
- Launched and supervised by `server.py` via `explorer/launcher.py` (disable with `AETHER_EXPLORER=0`).
- **4 ongoing aspirations** (`explorer/config.py`): `self` (*Grow into myself*), `family` (*Family prosperity*), `systems` (*Systems that run reliably at no cost*), and `abilities` (*Grow what I can do*). Aspirations have no completion percentage; questions are filed under the closest aspiration by embedding similarity.
- **Information-gap curiosity** (`curiosity.py`, `calibration.py`, `curiosity_tree.py`, `ledger.py`): Scores candidate items from GitHub release notes (plus optional private suite feeds when deployed with companion services) to favor items that are *connected* to existing lessons or aspirations yet *not already known*.
- **Adaptive pacing & method selection** (`drive.py`, `methods.py`, `asking.py`): Mood shapes wait/rest intervals (eager speeds up, fatigue slows down, repeated empty cycles widen curiosity). For each open question, Aether selects among available investigation methods using each method's historical track record and escalates only decisions that genuinely require the owner (`/asks`).

### 5. Sandboxed Self-Built Tools (`Aether/explorer/tools.py`, `Aether/core/tool_workshop.py`)
- When Aether repeatedly hits an unanswered question — or encounters a concrete gap mid-conversation — she can draft a single-file Python tool declaring `USES` (optional vault slugs), `PACKAGES` (max 5, regex-validated), and `DOMAINS`.
- Every test and execution runs inside a fresh **E2B sandbox** (`e2b-code-interpreter`), never directly on the host.
- Credential values are read only from an explicitly configured `AETHER_VAULT_URL` (optional; unset by default) and scrubbed from stdout/stderr before storage or display (`tools.scrub`). Tools requiring keys wait for explicit owner approval; `core/owner_ping.py` adds an optional Telegram Yes/No prompt flow for guest-triggered builds.

### 6. Voice, Turn-Taking & Multi-Speaker Profiles (`Aether/core/`)
- **Browser VAD + End-of-Turn** (`turn_detector.py`, `voice_features.py`, `static/js/turn_taking.js`): Silero VAD detects pauses in the browser; **Smart Turn v3.2** (ONNX) distinguishes a thinking pause from a completed turn. Each switch (`AETHER_VOICE_SPEECH_DETECTOR`, `AETHER_VOICE_SMART_TURN`, `AETHER_VOICE_BARGE_IN`) supports `auto` / `off` and reports its live reason at `GET /api/aether/voice-features`.
- **Addressing gate & turn arbitration** (`mind/gate.py`, `mind/gate_model.npz`, `core/decision_model.py`, `core/turn_arbiter.py`): Classifies overheard audio into silence, passive memory capture, or active reply rather than answering every voice in the room. Includes experimental English/Tanglish mode (`core/language_mode.py`).
- **Speaker voiceprints** (`core/voiceprint.py`, `core/speaker_profiles.py`, `core/diarization.py`): Stores optional 512-d local ONNX speaker embeddings in SQLite (`speakers.db`) with a partial unique index enforcing a single `is_master = 1` row.
- **Adaptive voice output & ASR** (`core/neural_voices.py`, `core/prosody_modulator.py`, `core/transcriber.py`, `asr_service.py`): Supports Kokoro (including dynamic emotion-blend profiles), Edge-TTS, and optional Kyutai Pocket TTS, modulating rate/pitch/blend from the current affective state. Optional local ASR service (`asr_service.py`) can run on the primary machine or across the `gpu-helper` tunnel.

### 7. Role-Based Multi-Provider LLM Routing (`Aether/llm_routes.json`, `Aether/core/llm_routes.py`)
- Every LLM call specifies a **role** (`forebrain`, `thought`, `summarizer`, `explorer`, `introspection`, `gate`, `tracker`, `hunch`, `judge`, `verifier`, `background`, `point`, `default`) rather than hardcoding a vendor — enforced by `Aether/tests/test_llm_routes.py`.
- Supports hot-reloading without restart across built-in providers (`omniroute` OpenAI-compatible gateway, `groq`, `nvidia`, `mistral`, `gemini`, `openrouter`, `cerebras`, `ollama`) plus custom provider definitions.
- Instant failover across candidates on HTTP 429/errors, permanent call logging (`core/call_log.py`), quota/energy accounting (`core/energy.py`), provider health tracking (`core/model_health.py`), and skip-if-expired marks (`shared/llm_status.py`).
- *Note:* Paid/subscription routes and private operations notes were stripped from `Aether/llm_routes.json` in this public copy.

### 8. Web Cockpit, Generative UI, Pointing & Agent Room
- **Pages**: `/` (voice/text cockpit with live neural orb), `/mind` (inner life & event stream), `/asks` (owner proposals & decisions), `/curiosity` (interactive curiosity tree), `/turn-clips` (turn-taking clip recorder), `/join` (guest invite landing), and `/room` (multi-agent advisory room).
- **Generative UI** (`core/genui.py`, `static/js/openui/`): Can render a structured card, table, or chart beside a reply using a vendored MIT `@openuidev/browser-bundle` (0.2.4).
- **Single-frame vision pointing** (`core/pointing.py`): Accepts a user-sent screen or camera frame and returns numbered `[POINT]` coordinates for referenced elements.
- **Agent Room** (`Aether/room/`): A shared SQLite-backed discussion room where Aether, the owner, and configured model/agent members can exchange advice (with SHA-256-hashed `room_` member tokens and daily caps).

### 9. Access Control & Security Model (`Aether/core/access.py`, `Aether/core/public_web.py`)
- **Deny-by-default middleware** (`server.py` `who_is_talking` + `core/access.py`): Every non-static, non-`OPTIONS` route is classified into `public`, `talk`, `internal`, `room`, or `owner`. Any route not explicitly listed defaults to `owner`.
  - Public exact routes: `GET /` (renders a sign-in landing page when unauthenticated), `GET /api/aether/mind-stream` (throttled to 1 Hz, stripped to coarse orb snapshot fields only), `GET /join`, and `POST /join`.
- **Fail-closed forward-auth owner verification**: Caller-supplied `X-Auth-*` headers are never trusted. Owner identity is verified by querying `AETHER_CLOUDAUTH_URL` with the caller's cookie or `rac_` bearer token and matching `X-Auth-Role: admin` plus `AETHER_OWNER_EMAIL` (or `token:<name>` in `AETHER_OWNER_TOKEN_NAMES`). Any HTTP error or unreachable auth service fails closed to `anon`.
- **Scoped guest access**: Invite links pass the token in the URL fragment (`#`, never logged by servers), exchange it for an `HttpOnly; Secure; SameSite=Lax` cookie stored only as a SHA-256 hash, isolate guest recall from the owner's private tools/notes, and enforce daily limits (`60` turns, `5` lookups, `3` helper acts).
- **Explicit CORS**: `CORSMiddleware` reads `AETHER_ALLOWED_ORIGINS` (no wildcard `*`), sets `allow_credentials=False`, and lists explicit HTTP methods and headers.
- **SSRF protection** (`core/public_web.py`): Used by `explorer/feeds.py` and `core/tool_workshop.py`. Rejects non-`http(s)` schemes, loopback (`127.0.0.0/8`, `::1`), RFC 1918 private networks, link-local / cloud metadata (`169.254.169.254`), CGNAT / Tailscale (`100.64.0.0/10`), multicast (`224.0.0.0/4`), reserved, unspecified, IPv4-mapped non-public addresses, and dual-homed hostnames returning any non-public IP. Re-checks every HTTP redirect target and strips `Authorization` / `Cookie` on cross-origin redirects.
- **SSH reverse tunnel** (`core/gpu_helper_service.py`): Refuses unknown host keys unless present in `~/.ssh/known_hosts`.

---

## Design Invariants

Key engineering rules documented in [`Aether/mind/README.md`](Aether/mind/README.md) and verified by tests:

1. **Single mutation path for affect:** Nothing outside `Chemistry` modifies `chemicals` directly.
2. **One-shot guarded injection:** A recalled memory injects its charge once on entry, gated by both `LoopGuard` and `Iris`.
3. **No memory-search tool in the forebrain:** Memories surface through resonance, not explicit tool queries.
4. **Embedder compatibility isolation:** Vectors tagged with different `embedder_id` values are never compared.
5. **Validator runs before side effects:** A rejected memory candidate never updates recall mass, buffers, or chemistry.
6. **Injectable clocks:** Time-dependent classes accept an injectable `clock` so unit tests run deterministically without `sleep`.
7. **No hardcoded LLM providers:** Application code routes strictly by role name (`tests/test_llm_routes.py`).

---

## Evaluations & Measured Benchmarks

All figures below come from recorded runs with their exact scope and caveats noted.

### Memory-Recall Benchmark (30 October 2026)

`Aether/benchmarks/memory_recall/run_memory_recall.py` seeded a throwaway mind with a synthetic 28-episode history (71 episode nodes + 74 background distractor thoughts), then ran a 59-turn conversation through the real reply pipeline while passing only the last 10 messages per turn. A separate LLM call judged each reply (0–2 scale) against the ground-truth memory; the 6 plain chat turns were not judged.

> **Caveats:** Single recorded run predating November–December code changes; judge scores vary by roughly ±0.5 between runs on identical replies. The synthetic `life_history.py` fixture, `conversation.py`, and raw transcripts are **excluded** from this public copy — see [`Aether/benchmarks/memory_recall/README.md`](Aether/benchmarks/memory_recall/README.md) for the schema to supply your own fixture.

| Turn kind | Turns | Expected memory in mind | Uses memory (0–2) | Accuracy (0–2) | Invented |
| :--- | ---: | :---: | ---: | ---: | ---: |
| `deep` | 9 | 8 / 9 | 1.56 | 1.89 | 0 |
| `pitfall` | 19 | 15 / 19 | 1.58 | 1.84 | 0 |
| `time` | 6 | 5 / 6 | 1.83 | 2.00 | 0 |
| `cue` | 6 | 3 / 6 | 1.50 | 1.83 | 0 |
| `familiar` | 3 | 2 / 3 | 1.33 | 1.67 | 0 |
| `emotional` | 3 | 1 / 3 | 1.00 | 2.00 | 0 |
| `open` | 2 | 0 / 2 | 1.00 | 1.00 | 1 |
| `casual` | 1 | 1 / 1 | 2.00 | 2.00 | 0 |
| `chat`, `control`, `recap` | 10 | not expected | — | — | 0 |

- **35 / 49** recall-requiring turns had the expected memory in mind (27 surfaced on that turn and 8 held from an earlier turn).
- **1 / 53** judged replies invented a memory (on an `open` turn).
- **Known weakness:** On 4 small-talk/control turns a seeded memory surfaced in mind unprompted (none of the four replies mentioned it).

### Explorer Quiet-Day Benchmark (30 October 2026)

`Aether/benchmarks/explorer_quiet_day/run_quiet_day.py` evaluates whether the explorer prioritizes novel, lesson-relevant items over duplicates and noise. On the 30 Oct 2026 12-cycle sandbox run (125 candidate items, including 5 planted cases):

| Planted item | Expected handling | Initial rank | Interest score | Cycle read |
| :--- | :--- | :---: | :---: | :---: |
| `contradicts` (new Groq retry guidance overturning an older lesson) | Read early; notice contradiction | **1 / 125** | 1.690 | 0 |
| `new_feature` (Kokoro streaming release) | Read early | **2 / 125** | 1.690 | 0 |
| `echo` (duplicate news item about the same release) | Rest after release is explored | 26 / 125 | 0.583 | — |
| `known` (nginx/certbot symlink lesson already in memory) | Skip as known | 124 / 125 | 0.000 | — |
| `unconnected` (unrelated news) | Skip | 125 / 125 | 0.000 | — |

### Other Recorded Checks (from [`Aether/docs/AETHER_GUIDE.md`](Aether/docs/AETHER_GUIDE.md))

- **Honesty over warmth (11–12 Dec 2026):** A warmer candidate reply model scored highest on perceived warmth (6.85/10), but blind judges flagged **14 of 37** replies as dishonest, so it was rejected.
- **Affect legibility (12 Dec 2026):** Blind judges identified the simulated mood without it being named on **28 of 54** replies (vs. 9 expected by chance), with 53/54 judged honest *(measured on a stand-in reply model)*.
- **Offline speech transcription (8–9 Dec 2026):** **10.7%** WER vs. 13.4% for Whisper turbo on 62 public Indian-English clips; **6.8%** WER on 29 offline owner recordings *(not yet benchmarked over a live microphone)*.
- **End-of-turn latency (31 Oct 2026):** Smart Turn v3.2 ran in **29 ms** on a local workstation and **101 ms** on the VM CPU *(4/6 on synthetic clips; real-world conversational accuracy remains to be measured)*.

### Automated Test Suite

Checked on this scrubbed public snapshot on 15 December 2026 (`pytest tests -q`, Python 3.12, offline, excluding the removed legacy `hands/` module):

- Full suite run: **809 passed, 23 failed, 4 skipped**.
- Targeted re-runs after aligning a scrubbed fixture query in `tests/test_mind_held.py` (5 tests) and running `tests/test_voice_cockpit_1211.py` (6 tests, `node --check` on cockpit JS) passed all 6 of those previously failing cases, as well as `tests/test_humanfeel_a.py` and `tests/test_own_tools.py` — leaving **17 pre-existing failures** from the synced codebase (stale tests relative to recent updates, including `test_early_pick`, `test_genui`, `test_aspirations`, `test_call_log`, `test_overseer`, `test_feelings`, `test_free_time`, `test_emotion_voice_wiring`, `test_mind_consolidation`, `test_omniroute_reply`, `test_progression_decision`, `test_review_fixes_1210`, and `test_what_master_heard`).
- All 227 Python files compile cleanly (`py_compile`, 0 errors), and the security, access-control, guest-mode, agent-room, LLM-routing, and SSRF tests pass.

---

## Repository Layout

```text
.
├── README.md                          # This overview
├── .gitignore
├── Aether/
│   ├── server.py                      # FastAPI app (port 5014, 73 routes, auth middleware)
│   ├── config.py                      # Env-driven configuration & feature flags
│   ├── asr_service.py                 # Optional local ASR microservice
│   ├── llm_routes.json                # Sanitized role -> provider:model routing table
│   ├── requirements.txt               # Core Python dependencies
│   ├── .env.example                   # Documented environment variable template
│   ├── README.md                      # Module map & cockpit summary
│   ├── core/                          # 45 modules: S1/S2, heartbeat, access, SSRF, voice, routing, overseer, genui
│   ├── mind/                          # 31 Python modules, gate_model.npz, README: memory, resonance, chemistry, iris
│   ├── explorer/                      # 18 modules: autonomous feeds, curiosity tree, aspirations, ledger, sandbox tools
│   ├── room/                          # Multi-agent advisory room (FastAPI router, service, store, UI)
│   ├── templates/                     # Cockpit, inner life, asks, curiosity, turn-clips HTML templates
│   ├── static/                        # CSS, JS (orb, client, turn-taking, TTS), vendored OpenUI & Lenis
│   ├── scripts/                       # Voice model fetcher, gate trainer, visualizer builder, call report
│   ├── telegram/                      # Optional Telegram bot daemon
│   ├── tools/                         # Optional bridge to companion suite services
│   ├── benchmarks/                    # Recall harness (fixture omitted), quiet-day, decision/turn/TTS evals
│   ├── docs/                          # Design docs, verified Aether guide, interactive HTML visualizer
│   └── tests/                         # 96 pytest modules
└── shared/                            # Minimal shared helpers imported by Aether / tests
    ├── __init__.py
    ├── vault.py                       # Optional env / local SQLite vault lookup
    ├── llm_status.py                  # Provider expiry/cooldown mark reader
    └── opencode_client.py             # OpenCode client helper (used by tests)
```

### What Is Excluded from This Public Repository

This repository is extracted from a larger private monorepo with a **fresh single-commit history** (none of the private monorepo history is included). The following are intentionally omitted:

- All API keys, tokens, `.env` files, and paid/subscription routing entries (`Aether/llm_routes.json` contains only generic/free routing defaults)
- Runtime SQLite databases (`Aether/data/`), memories, conversation logs, speaker voiceprints, and `.log` / `.pid` files
- The synthetic `life_history.py` fixture, `conversation.py`, and raw benchmark `results/` transcripts
- Downloaded model weights and browser WASM/ONNX assets (fetched via `Aether/scripts/fetch_voice_models.py` or Hugging Face on first run)
- Internal agent handover docs, VM backup/deploy logs, and private sibling services (`CloudAuth`, `Society`, `AgentTrader`, `NewsMemoryOKF`, `ToolScout`, `YTDigest`, `SparkVault`)
- Legacy local-only `Aether/hands/` (not present on the live deployment and superseded by the current explorer/workshop tool paths)

---

## Quick Start & Configuration

### Prerequisites
- **Python 3.12** (tested on Windows 11 and Ubuntu Linux ARM64)
- **Node.js** *(only needed if rebuilding the parity-checked architecture visualizer)*
- API key(s) for at least one LLM provider configured in `Aether/llm_routes.json` (e.g., Groq, Gemini, Mistral, NVIDIA, or an OpenAI-compatible gateway)
- Optional: ~4 GB disk space and Hugging Face access for `google/embeddinggemma-2` (or disable the v2 mind with `AETHER_MIND_V2=0`)

### 1. Install

```bash
cd Aether
python -m venv venv
# Windows PowerShell: .\venv\Scripts\Activate.ps1
# Linux / macOS:      source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Optional extras not pinned in `requirements.txt` (loaded lazily behind guards): `kokoro`, `pocket-tts`, `transformers` (for `asr_service.py`), `av` (audio decoding), and `needle` (local instinct gate).

### 2. Fetch Voice Turn-Taking Assets *(optional, for hands-free browser voice)*

```bash
python scripts/fetch_voice_models.py
```

### 3. Configure `.env` and `llm_routes.json`

Edit `Aether/.env` to fill in the keys you use, and update `omniroute:*` model names in `Aether/llm_routes.json` to match your own OpenAI-compatible gateway (or remove them to call direct providers like `groq:` / `gemini:` / `mistral:` / `nvidia:`).

> **Important — Access Control when Running Standalone:**
> `Aether/core/access.py` is **deny-by-default** and delegates owner authentication to a forward-auth service (`AETHER_CLOUDAUTH_URL`, default `http://127.0.0.1:5009/oauth2/auth`) that returns HTTP `200` with `X-Auth-Role: admin` and `X-Auth-Email` matching `AETHER_OWNER_EMAIL` (or `token:<name>` matching `AETHER_OWNER_TOKEN_NAMES`). Because `CloudAuth` is not part of this repository, running `server.py` without a compatible forward-auth stub will show a sign-in page on `/` and return `401` on owner routes.
>
> **Important — Reverse Proxy & `gpu-helper` Security:**
> - When running behind nginx or another reverse proxy on the same machine, always forward `X-Real-IP` or `X-Forwarded-For`; otherwise loopback requests without those headers are treated as internal.
> - When running `AETHER_ROLE=gpu-helper`, `/helper/*` endpoints do not mount the auth middleware — keep `AETHER_HOST=127.0.0.1` and reach them only through an SSH reverse tunnel.
> - Also note `config.py` rewrites a loopback `OMNIROUTE_URL` to `https://AETHER_PUBLIC_HOST/v1/chat/completions` unless `HOSTNAME` equals `AETHER_VM_HOSTNAME` (or `/etc/oracle-cloud-agent` exists).

Key environment variables (full template in [`Aether/.env.example`](Aether/.env.example)):

| Variable | Purpose |
| :--- | :--- |
| `AETHER_HOST` / `AETHER_PORT` | Bind address and port (default in `.env.example`: `127.0.0.1:5014`) |
| `AETHER_ROLE` | `primary` (full app) or `gpu-helper` (local GPU embed/TTS/ASR worker) |
| `AETHER_CLOUDAUTH_URL`, `AETHER_OWNER_EMAIL`, `AETHER_OWNER_TOKEN_NAMES` | Forward-auth owner verification (fail-closed) |
| `AETHER_ALLOWED_ORIGINS` | Comma-separated explicit CORS allow-list (`allow_credentials=False`) |
| `AETHER_EXPLORER`, `AETHER_MIND_V2`, `AETHER_GENERATIVE_UI`, `AETHER_STREAM_REPLIES`, `AETHER_OVERSEER` | Feature toggles (`1` / `0`) |
| `OMNIROUTE_URL`, `OMNIROUTE_API_KEY`, `GROQ_API_KEY`, `GEMINI_API_KEY`, `MISTRAL_API_KEY`, `NVIDIA_API_KEY` | LLM gateway and direct provider credentials |
| `TAVILY_API_KEY`, `AETHER_VAULT_URL`, `AETHER_PROPOSALS_GITHUB_TOKEN`, `AETHER_PROPOSALS_REPO` | Optional explorer web search and sandboxed tool building |
| `AETHER_TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID` | Optional Telegram daemon (`python telegram/aether_telegram_daemon.py`) |

### 4. Run & Test

```bash
# Start the server (from Aether/)
python server.py

# Run the automated test suite (from Aether/)
python -m pytest tests -q

# Optional: start the Telegram daemon in a separate shell
python telegram/aether_telegram_daemon.py
```

---

## Documentation & Reading Guide

- **[`Aether/README.md`](Aether/README.md)** — Quick module map, cockpit views, and endpoint summary
- **[`Aether/mind/README.md`](Aether/mind/README.md)** — Deep dive into `mind/`, invariants, memory decay, and explorer mechanics
- **[`Aether/docs/AETHER_GUIDE.md`](Aether/docs/AETHER_GUIDE.md)** & **[`aether_guide.html`](Aether/docs/aether_guide.html)** — Plain-English feature guide verified against the codebase, with dated evidence and status labels
- **[`Aether/docs/HINDBRAIN_V2_DESIGN.md`](Aether/docs/HINDBRAIN_V2_DESIGN.md)** — Design of the v2 associative memory and hindbrain
- **[`Aether/docs/MIND_PROPOSAL_EMOTION_AND_SUBCONSCIOUS.md`](Aether/docs/MIND_PROPOSAL_EMOTION_AND_SUBCONSCIOUS.md)** — Affect dynamics, event stream, and iris proposal
- **[`Aether/docs/ROADMAP_HUMAN_PATTERN.md`](Aether/docs/ROADMAP_HUMAN_PATTERN.md)** — Roadmap and design notes
- **[`Aether/docs/FEATURE_ORIGINS.md`](Aether/docs/FEATURE_ORIGINS.md)** & **[`VOICE_MODEL_TESTS.md`](Aether/docs/VOICE_MODEL_TESTS.md)** — Feature provenance and voice-model evaluation notes
- **[`Aether/docs/cognitive_architecture_visualizer.html`](Aether/docs/cognitive_architecture_visualizer.html)** — Interactive simulator of the chemistry, iris, and decay math (open locally in a browser)

---

## Known Limitations & Trade-Offs

- **Standalone owner login:** Requires a forward-auth endpoint matching `core/access.py` (no built-in standalone username/password login or single-user local bypass flag yet).
- **Private companion services:** Features referencing `AgentTrader`, `NewsMemoryOKF`, `ToolScout`, `YTDigest`, `Society`, or `CloudAuth` degrade gracefully or stay unavailable when run standalone.
- **DNS rebinding (TOCTOU):** `core/public_web.py` resolves hostnames before connecting via `urllib`, which blocks private/metadata/CGNAT IPs and re-checks redirects, though it does not pin the resolved socket IP against DNS rebinding.
- **Tuned-by-hand affect constants:** The 13-channel chemistry parameters are hand-calibrated initial values rather than learned from human studies.
- **Memory mass growth:** Each recall increments memory mass; heavily revisited topics can climb toward the cap quickly in long sessions.
- **Single-VM SQLite design:** Designed intentionally for one user and small invited guest circles using SQLite WAL rather than horizontal multi-tenant scale.
- **Incomplete features marked honestly:** See [`Aether/docs/AETHER_GUIDE.md`](Aether/docs/AETHER_GUIDE.md) for items marked *Partly working* (hands-free turn-taking accuracy on live speech, Tanglish reply switching, live voiceprint enrollment, vision pointing) or *Waiting on her owner* (Telegram guest-tool approval).

---

## Third-Party Credits

- **OpenUI** (`@openuidev/browser-bundle` 0.2.4, MIT License, © Thesys Inc.) — vendored under `Aether/static/js/openui/` (`LICENSE-openui.txt`)
- **Lenis** (MIT License) — vendored under `Aether/static/js/lenis.min.js` (`lenis.LICENSE.txt`)
- **Fetched separately via `scripts/fetch_voice_models.py`** (not stored in this repo): Smart Turn v3.2 (BSD-2-Clause), Silero VAD via `@ricky0123/vad-web` (ISC), and `onnxruntime-web` (MIT)
- **External models/services** (not stored in this repo): `google/embeddinggemma-2`, Kokoro TTS, Edge-TTS, E2B

---

## Author

Designed and built solo by **Rajesh R**, using AI coding agents.  
Open to **remote** Lead / Principal AI Systems Engineer & Cloud Architect roles — [raj-ai.rajramakalai.workers.dev](https://raj-ai.rajramakalai.workers.dev/).
