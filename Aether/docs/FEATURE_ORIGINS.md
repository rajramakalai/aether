# Aether: where each feature came from

A map from each feature to the idea, video, repo or paper behind it, what was decided, and where the code is.
Scanned on 2026-11-04 from 24 Aether session transcripts (28 Oct to 4 Nov), the git history and the code.

**Add a row whenever a feature or a new source comes in.**

## How to read this

**Status**

| Label | Meaning |
| :--- | :--- |
| Live | The code is on the VM. It may still be lightly used; see the notes |
| Built, not live | Written and tested, but not running for real |
| Tested, not adopted | Tried or researched, and not used |
| Idea | Discussed only |

**Origin**: "Your idea" means you described it in a session. Where a source inspired it, the source is linked.

**Limits of this log**
- Work before 28 Oct (Antigravity) and the Qoder UI work (1 to 3 Nov) isn't in these transcripts. For Qoder, see `UI_WORK_LOG.md`.
- For most YouTube links, only the title could be read, so the notes rest on the title and other sources.
- "Live" means the code is deployed. It doesn't mean the feature has been proven in daily use.

## The sources, at a glance

| Source | What it gave Aether | Result |
| :--- | :--- | :--- |
| [EmbeddingGemma 2 video](https://www.youtube.com/watch?v=anPsS6huQk0), [docs](https://ai.google.dev/gemma/docs/embeddinggemma) | The embedder behind involuntary recall | **In use** |
| [Sparrow-2 video](https://www.youtube.com/watch?v=E7MjlfJQkJM), [Tavus blog](https://www.tavus.io/blog/sparrow-2) | The idea of knowing when to listen, wait or speak | Inspiration only; closed model |
| [pipecat-ai/smart-turn](https://github.com/pipecat-ai/smart-turn), [model](https://huggingface.co/pipecat-ai/smart-turn-v3) | Judging from your voice whether you've finished | **In use** |
| [ricky0123/vad](https://github.com/ricky0123/vad) | Silero speech detection in the browser | **In use** |
| [Hermes Agent docs](https://hermes-agent.nousresearch.com/docs) | Tool registry design; the skills idea | Registry in unmerged work; skills not built |
| `pi` coding agent | Agent loop design | In unmerged work |
| [OpenClicky](https://github.com/prasanthsasikumar/openclicky), [HeyClicky](https://heyclicky.com/changelog) | A fast decision step, and sending the screen each turn | In unmerged work |
| [Lenis](https://lenis.dev/) | Smooth scrolling | **In use** |
| [React Bits](https://reactbits.dev/get-started/index) | Style of effects | Effects written by hand; library not installed |
| [OpenRouter limits](https://openrouter.ai/docs/api-reference/limits) | 1,000 free requests a day after buying 10 credits | **In use** |
| [LFM3](https://www.liquid.ai/blog/lfm3), [Omni video](https://www.youtube.com/watch?v=dF4DpO8f6Ew) | Possible small local model | Tested, not adopted |
| [imajev](https://github.com/mohit67890/imajev), Jev 1.14 | Decision models that can say "unknown" | Idea used; models not adopted |
| [Selective Attention System paper](https://arxiv.org/abs/2604.08412) | Detecting speech aimed at a device | Looked up; paper body couldn't be read |
| [Unsloth decision model guide](https://unsloth.ai/docs/basics/train-your-own-decision-model-with-unsloth) | Training your own decision model | Not adopted yet; too little real data |
| [Dory video](https://www.youtube.com/watch?v=vSCYL8ySh9g), [TurboQuant](https://research.google/blog/turboquant-redefining-ai-efficiency-with-extreme-compression/) | Looped transformers and memory compression | Researched only |

## Mind and memory

| Feature | The concept | Origin | Status | Code | First seen |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Involuntary memory | Memories surface by themselves instead of being fetched by a tool call | Your idea, your forebrain and hindbrain concept; [EmbeddingGemma 2 video](https://www.youtube.com/watch?v=anPsS6huQk0) | Live | `mind/resonance.py`, `mind/service.py` | 28 Oct |
| Memory tree | A goal, what was done, the outcome and the lesson, not raw chat | Your idea | Live | `mind/memory_tree.py`, `mind/writer.py` | 28 Oct |
| Memory validator | A second model rejects unrelated memories before they surface | Your idea | Live | `mind/validator.py` | 28 Oct |
| Emotion chemistry | State of mind becomes simulated chemical signals, because models don't feel chemistry | Your idea | Live | `mind/chemistry.py`, `mind/appraiser.py`, `mind/readout.py` | 28 Oct |
| Iris | When feelings and memories overwhelm her, focus narrows to the thought at hand, with no circular loops | Your concept | Live | `mind/iris.py` | 28 Oct |
| Emotional memory fades | Live feelings fade fast; emotion in a memory wears down slowly but never fully goes | Your idea | Live | `mind/` | 28 Oct |
| Mind clock | Slow, pause or step her inner life to watch it | Your idea | Live | `mind/tempo.py` | 29 Oct |
| Sense of time | Each memory carries a rough sense of how long ago it happened | Your idea, after a benchmark showed she had almost none | Live | `mind/`, commit `414b1d9` | 29 Oct |
| Memories that stay in mind | A surfaced memory stays while the topic lasts, with the topic tracked | Your idea | Live | `mind/topics.py`, `414b1d9` | 29 Oct |
| Remembering, not searching | The reply prompt treats memories as her own; the "amnesia" wording was removed | Your idea | Live | `core/s2_atlas.py` | 29 Oct |
| Looking back | A sense of self from her memories rather than her code | Your idea ("philosophy", "a sense of self") | Live | `mind/introspection.py`, `4f79f62` | 1 Nov |

## Thinking and exploring

| Feature | The concept | Origin | Status | Code | First seen |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Autonomous explorer | Her own process explores while you're away, out of curiosity | Your idea | Live | `explorer/explorer.py` | 29 Oct |
| Three aspirations | Never-ending aspirations with tasks under them: Grow into myself, Family prosperity, Systems that run reliably at no cost | Your idea | Live | `explorer/config.py`, `explorer/aspirations.py` | 30 Oct |
| Curiosity tree | See one thought lead to the next; a live view of what she's on | Your idea | Live | `explorer/curiosity_tree.py`, `/curiosity` | 30 Oct |
| Curiosity frontier | A question she passes over rests instead of dying | Your idea | Live | `1c2f1d2` | 30 Oct |
| Drive | A line of thought that keeps hitting dead ends loses drive, and she moves on | Your idea | Live | `explorer/drive.py`, `6c20dab` | 31 Oct |
| A mind that doesn't idle | Something is always going on in her mind | Your idea and standing rule | Live, but see the daily limit below | `e99d5f8` | 31 Oct |
| Idle thoughts | Trains of thought over real findings | Earlier design, narrowed on 30 Oct | Live | `core/conscious_heartbeat.py` | 30 Oct |
| Second reading | A stronger model rereads a finding before she keeps it | 31 Oct session, after you offered to spend on quality | Live | `61222e2` | 31 Oct |
| Self-knowledge | She knows what she's made of and what she can reach | Your idea | Live | `explorer/self_knowledge.py`, `6f6a4fe` | 1 Nov |
| Builds her own tools | She drafts tools, tests them in E2B sandboxes and proposes them for review | Your idea | Live | `explorer/tools.py`, `45eea60`; a private proposals repo | 1 Nov |
| Helpers | She hands work to Society workers, with results taken only from real tool output | Your idea | Live | `explorer/society.py`, `43dc5ab` | 30 Oct |
| Proposals explained in full | She brings you researched requests; you aren't her researcher | Your rule | Live | `explorer/asking.py`, `69cdb60` | 30 Oct |

**Daily limit:** her exploring still stops once it reaches 200 cycles a day unless you raise it in LLM Settings.

## Conversation and honesty

| Feature | The concept | Origin | Status | Code | First seen |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Should she speak | Rules plus a small classifier, with no LLM, per your request | Your idea | Live; gate has barely been used on the VM | `mind/gate.py` | 29 Oct |
| Restraint and hurt | "Don't pester me today" raises her reluctance, which fades; blame after silence is answered | Your idea | Live | `mind/social.py` | 29 Oct |
| Unsure, so wait or ask | Addressing is a belief with an "unsure" outcome, not a yes or no | Your idea; "unknown" output seen in [imajev](https://github.com/mohit67890/imajev) | Live, without that model | `mind/gate.py`, `mind/social.py` | 29 Oct |
| Tanglish mode | A separate mode you can switch on | Your idea | Live | `core/language_mode.py` | 29 Oct |
| She never lies | She says "I can't" or "I don't know"; a claim about a helper must be real | Your rule | Live | `core/s2_atlas.py` | 4 Nov |

## Voice

| Feature | The concept | Origin | Status | Code | First seen |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Knowing when you've finished | A pause triggers a check of the last 8 seconds of your voice | [Sparrow-2](https://www.youtube.com/watch?v=E7MjlfJQkJM) as the idea; [Smart Turn](https://github.com/pipecat-ai/smart-turn) as the model | Live; can cut off hesitant speech | `core/turn_detector.py`, `static/js/turn_taking.js`, `5c59ced` | 31 Oct |
| Finding pauses | Silero speech detection in the browser | [ricky0123/vad](https://github.com/ricky0123/vad) | Live | `static/js/turn_taking.js` | 31 Oct |
| Interrupting her | Talking over her stops her, after an echo test for your mic | Sparrow-2 discussion | Live; needs the echo test | `static/js/turn_taking.js` | 31 Oct |
| Turn clips | Record your own clips to measure accuracy | 31 Oct session | Live; no clips recorded yet | `/turn-clips`, `benchmarks/turn_detector_eval.py` | 31 Oct |
| Honest voice fixes | Words heard are always shown; push-to-talk works; English-only fallback voice | Your bug report | Live | `static/js/voice_arbiter.js`, `tts_player.js`, `8e53bb2` | 4 Nov |

## Models and infrastructure

| Feature | The concept | Origin | Status | Code | First seen |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Role-based routing | Each part of her mind has its own model list, not tied to one provider | Your idea | Live | `core/llm_routes.py`, `llm_routes.json`, `414b1d9` | 29 Oct |
| OmniRoute key per app | Exact usage per app, plus a block list of models that never answer | Your choice over building a router | Live | `scripts/omniroute_app_keys.js`, `dcf1247` | 4 Nov |
| Free models first | OpenRouter free models first; paid Gemini key last | Your idea; [OpenRouter limits](https://openrouter.ai/docs/api-reference/limits) | Live | `scripts/omniroute_free_models.js`, `dcf1247` | 4 Nov |
| Usage, Settings, Quota pages | Who used which provider, and marking a provider expired | Your idea | Live | `CloudAuth/llm_usage.py`, `llm_settings.py`, `llm_quota.py` | 4 Nov |
| One Aether on the VM | The VM is her home; your PC lends its GPU | Your decision | Live; GPU helper runs only when started | `core/roles.py`, `1b8d256` | 31 Oct |
| Cockpit and theme pages | Talk, Watch and Deep views, six colour themes | Your idea; [Lenis](https://lenis.dev/), [React Bits](https://reactbits.dev/get-started/index) | Live | `static/js/cockpit.js`, `a88f96e`, `0b6c3d8` | 4 Nov |
| Telegram bot | A separate Aether bot | Your idea | Built, not live | `telegram/aether_telegram_daemon.py` | 30 Oct |

## Built, but not merged or live

| Feature | The concept | Origin | Where it is |
| :--- | :--- | :--- | :--- |
| Tools during chat | Read links, search, recall and hand off during a conversation | Tool registry after [Hermes Agent](https://hermes-agent.nousresearch.com/docs), loop after `pi`, both followed as designs and not copied; fast decision step after [OpenClicky](https://github.com/prasanthsasikumar/openclicky) | **Uncommitted** in worktree `aether-autonomy-memory-5f8ff6`, `Aether/hands/` |
| Share Screen | She reads your screen on each turn while it's on | [HeyClicky](https://heyclicky.com/changelog) and OpenClicky | **Uncommitted**, same worktree, `static/js/screen_share.js` |

In that session's test, Mistral Nemo picked the right tool on 28 of 28 turns, Cactus Needle on 16 and Jeff on 14. It favoured Mistral, because the expected answers and its tool guidance were tuned first.

## Tested or researched, not adopted

| Source | What was checked | Conclusion | Date |
| :--- | :--- | :--- | :--- |
| [LFM3](https://www.liquid.ai/blog/lfm3), [Omni video](https://www.youtube.com/watch?v=dF4DpO8f6Ew) | Thought writing and the speak decision | Fast, but only reliable for narrow jobs. The video's claim of beating larger models didn't match Liquid's own model card on RealWorldQA | 29 Oct, 4 Nov |
| Cactus Needle | Choosing tools | 16 of 28 in the test above. The gate is still in the code | 3 Nov |
| Jeff | Choosing tools and memories | 14 of 28 on tools, mostly choosing "no tool" | 3 Nov |
| Jev 1.14 | Choosing the next memory | 34.0% against 27.7% for plain similarity, on simulated memories only | 3 Nov |
| Memory chains | Walking from memory to memory by embeddings | Plain walks lock into loops. No method tested passed the bar | 3 Nov |
| [Unsloth guide](https://unsloth.ai/docs/basics/train-your-own-decision-model-with-unsloth) | Training your own decision model | Possible on your RTX 3060, but too little real data, and it wouldn't save credits | 4 Nov |
| [Dory](https://www.youtube.com/watch?v=vSCYL8ySh9g) | Looped transformers | A real idea with vendor-only numbers. It buys task performance with more compute | 3 Nov |
| [TurboQuant](https://research.google/blog/turboquant-redefining-ai-efficiency-with-extreme-compression/) | Memory compression | Researched only | 3 Nov |
| [HeyClicky real-time graphics video](https://www.youtube.com/watch?v=YlW_-hdw7hs) | Live overlays | For OpenClicky and ARLens, not Aether. Only the title could be read | 30 Oct |
| [Ming 3.0 TTS video](https://www.youtube.com/watch?v=8CANF-qcIos), [model](https://huggingface.co/inclusionAI/Ming-3.0-tts-0.5B) | A possible voice for her | Tested, not adopted for live speech: 0.3x real time on the RTX 3060 and 0.07x on 2 CPU threads. Results in `VOICE_MODEL_TESTS.md` | 5 Nov |
| Speech emotion models | Hearing emotion in your voice | Searched only; nothing built | 29 Oct |
| [Selective Attention System](https://arxiv.org/abs/2604.08412) | Detecting speech aimed at a device | Paper body couldn't be read. The linked repo `attentionlabs/robot-engage` now returns 404 | 29 Oct |

## Ideas waiting

| Idea | Why it's waiting | Origin | Date |
| :--- | :--- | :--- | :--- |
| Unexplained change sparks curiosity | You said to leave it for a later phase | Your idea | 1 Nov |
| Sleep-like reset when frustrated | You deferred it; whether she really gets stuck is unproven | Your idea | 3 Nov |
| Skills she writes from experience | Suggested from Hermes, not built | [Hermes skills](https://hermes-agent.nousresearch.com/docs/user-guide/features/skills) | 31 Oct |
| Hesitation-aware listening | Waiting on your go-ahead. Would use a confidence-based wait, pauses and filler words | Your bug report; Sparrow-2 | 4 Nov |
| Second-model truth check | Adds delay and uses tokens; your call | 4 Nov session | 4 Nov |
| Voice print for who's speaking | Pitch can't tell two adult men apart | Handover notes | 30 Oct |
| Your own router | Parked in favour of OmniRoute, unless model lists can't fix failures | Your idea | 29 Oct, 4 Nov |
| Curiosity graph instead of a tree | Discussed only | Your question | 1 Nov |

## Older science references

These come from `COGNITIVE_ARCHITECTURE.md`. That document is marked out of date and much of its design was removed, so treat these as **inspiration, not validation**. You asked on 28 Oct that the pioneers be framed that way.

| Idea | Reference | Related Aether concept today |
| :--- | :--- | :--- |
| Two memory systems, fast and slow | Marr 1971; McClelland, McNaughton and O'Reilly 1995 | Episodes and distilled lessons |
| Offline memory replay | Buzsáki 1989, 2015 | Looking back; sleep idea |
| Somatic markers | Damasio 1994, 1996; Bechara et al. 1997 | Feelings attached to memories |
| Learning by repeated use | Hebb 1949; Bliss and Lømo 1973 | Memory mass grows with recall |
| Dopamine and wanting | Schultz et al. 1997; Berridge and Robinson 1998 | Drive |
| Active inference | Friston 2010 | Curiosity, loosely |
| Attention zoom lens, lateral inhibition | Eriksen and St. James 1986; Crick 1984; Hartline and Ratliff | Iris |
| Hormones acting across the body | Cannon 1932; Selye 1956 | Chemistry |
| Episodic buffer | Baddeley 2000 | Memories held in mind |

## Where to find the original conversations

| Dates | Session | What's in it |
| :--- | :--- | :--- |
| 28 to 29 Oct | `eccae3e0` | Your vision for the mind, chemistry, iris, Tanglish question |
| 29 Oct | `4d21a29e` | Orb, mind clock, LFM3, speak gate |
| 29 Oct | `7c716ecc` | Belief and restraint, cut-off replies, sense of time |
| 29 to 30 Oct | `880805dc` | Explorer, routing, Society, aspirations |
| 30 Oct | `c15c0062` | Curiosity frontier, her plans, "not her researcher" |
| 30 to 31 Oct | `11c04d5a` | OpenClicky and the AR idea |
| 31 Oct | `291793bf` | Sparrow-2 and Smart Turn |
| 31 Oct to 1 Nov | `4904c316`, `bc145df0` | Never idle, paid key, Hermes, self-knowledge, own tools |
| 1 to 3 Nov | `f6ab647f` | Sense of self, chat tools, screen sharing, Needle and Jeff test |
| 3 Nov | `b0417940` | Dory and looped models |
| 4 Nov | `48f6cd35` | Honesty, cockpit, LLM pages, quota, this log |
| 4 Nov | `a59124e4` | LFM3-Omni and Unsloth |
