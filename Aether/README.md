# Aether

> For the full project overview, architecture, access model, and benchmarks, see the [root README](../README.md).

Aether is a voice companion for Master: she talks (voice or text), remembers what she lived through, explores what
is new on her own while he is away, and thinks over what she found. This file lists what exists and works; the
details of her mind are in `mind/README.md`.

## What runs

```
Aether/
├── server.py                 # FastAPI on port 5014: chat, voice, the cockpit, her state
├── config.py                 # ports, voices, keys (from .env or the Tool Vault)
├── core/
│   ├── s1_reflex.py          # instant reply filler and tool intent (regex rules)
│   ├── s2_atlas.py           # the reply: recalls memories, runs a tool, calls the LLM
│   ├── conscious_heartbeat.py# idle thoughts: thinks over real findings, asks one next question
│   ├── decision_model.py     # should she speak? (addressing gate, turn arbiter)
│   ├── diarization.py        # who is speaking, by voice pitch
│   ├── turn_detector.py      # has he finished, or only paused? (Smart Turn v3.2, CPU)
│   ├── voice_features.py     # which turn-taking features are on here, and why not
│   ├── omniroute_client.py   # the one door to language models (routes in llm_routes.json)
│   ├── endocrine_basin.py, state_of_mind.py   # the chemistry and named feelings the mind uses
│   ├── thought_trace_store.py# every thought and turn, with its prompt and model call
│   └── prosody_modulator.py, instinct.py, telemetry_bus.py, ...
├── mind/                     # memory tree, recall, feelings, topics, tempo (see mind/README.md)
├── explorer/                 # her own exploring: feeds, questions, aspirations, helpers on the VM
├── tools/suite_bridge.py     # AgentTrader, NewsMemory, ToolScout (read on the cloud VM), compute vault
├── telegram/                 # her Telegram bot (AETHER_TELEGRAM_BOT_TOKEN)
└── templates/, static/       # the cockpit and the curiosity tree
```

## What she does

- **Talks.** Voice in (browser speech recognition, push-to-talk or hands-free) and out (Kokoro or Edge-TTS). An
  addressing gate decides whether speech was meant for her; other voices in the room are noted, not answered.
- **Takes turns** (hands-free mode). A speech detector in the browser (Silero VAD) finds each pause; Smart Turn
  (`core/turn_detector.py`) hears from the voice whether he finished or is still thinking, so a mid-sentence pause no
  longer ends his turn. Talking over her stops her, once the cockpit's echo test has passed for that microphone.
  Files come from `scripts/fetch_voice_models.py`; each feature can be switched off (`AETHER_VOICE_SPEECH_DETECTOR`,
  `AETHER_VOICE_SMART_TURN`, `AETHER_VOICE_BARGE_IN` = `off`) and anything missing reports itself off.
- **Remembers** (`mind/`). Conversations become episodes in a memory tree (what was wanted, what was done, how it
  went, the lesson). They come back on their own when something resonates, with a sense of when. The cockpit's
  Memory button shows them.
- **Explores** (`explorer/`). While Master is away she reads new release notes, ToolScout tools, news and YouTube
  summaries (collected on the cloud VM), asks herself questions about what is related yet unknown, and records what
  she finds. What reading cannot settle she can hand to a helper worker on the VM.
- **Aspirations.** Four never-ending ones (grow into myself; family prosperity; systems that run reliably at no
  cost; grow what I can do). Every question is filed under the one it serves; each shows what she found out and is still asking under
  it. There is no percentage.
- **Thinks.** Her idle thoughts are about real findings only: what one means for its aspiration, what is still
  unknown, and one question to ask next. With nothing new she is quiet.
- **Tools in conversation.** AgentTrader portfolio, NewsMemory headlines and ToolScout search (live, from the VM),
  delegation to a helper ("ask a helper to ...").

## Cockpit

`http://127.0.0.1:5014`: orb and feelings (from the mind's chemistry), what she is doing right now, her thoughts as
they happen, her aspirations, chat with voice controls, the thought inspector (every thought and turn with its
prompt and model call), her memory, and the curiosity tree (`/curiosity`).
`/mind` (Inner life): every memory she gathers, and a live log of what her mind does (exploring with what she
weighed, each thought with what it was given and how it was judged, memories coming back, feelings, conversation).

## Main endpoints

| Endpoint | Purpose |
| :--- | :--- |
| `POST /api/aether/reflex`, `/deliberate` | a conversation turn (filler, then the reply) |
| `POST /api/aether/arbitrate`, `/arbitrate-audio` | should she speak, and who is speaking |
| `POST /api/aether/ambient` | overheard speech: noted as a percept, recalls memories, no reply |
| `GET /api/aether/neural-state` | what she is thinking over now (or why she is quiet), feelings, load |
| `GET /api/aether/aspirations` | aspirations with findings, open questions and hand-offs under each |
| `GET /api/aether/memories` | the episodes in her memory tree |
| `GET /api/aether/curiosity-tree` | questions, thoughts and outcomes as a tree |
| `GET /api/aether/inner-log` | what her mind did, newest first (`since`, `limit`) |
| `GET /api/aether/thought-traces`, `/thought-chains` | recorded thoughts and turns |
| `GET /api/aether/telemetry-stream` | live thoughts and answers (SSE) |
| `GET/POST /api/aether/tempo`, `/language-mode` | speed of her inner life; English or Tanglish |
| `GET /api/aether/tts` | speech |
| `GET /api/aether/voice-features` | which turn-taking features are on here, and why the others are not |
| `POST /api/aether/end-of-turn` | finished or paused? (body: float32 samples at 16 kHz) |
| `GET /turn-clips`, `GET/POST /api/aether/turn-clips` | record your own finished/unfinished clips; Smart Turn's score on them |

## Run and test

```powershell
cd Aether
./venv/Scripts/python.exe scripts/fetch_voice_models.py   # once: turn-taking model files (pinned, checksummed)
./venv/Scripts/python.exe server.py
./venv/Scripts/python.exe -m pytest tests -q
./venv/Scripts/python.exe benchmarks/turn_detector_eval.py  # Smart Turn speed here, and accuracy on your clips
```
