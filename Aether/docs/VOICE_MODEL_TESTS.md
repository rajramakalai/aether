# Aether: voice model tests

Results of trying speech models for her voice. Add a section for each new model or machine.

## Ming 3.0 TTS 0.5B, tested 2026-11-05

**Verdict: too slow for live conversation on this hardware. Kokoro stays. Ming's expressive features still need a listening test.**

Source: [Ray Codes video](https://www.youtube.com/watch?v=8CANF-qcIos), [model](https://huggingface.co/inclusionAI/Ming-3.0-tts-0.5B), [code](https://github.com/inclusionAI/Ming-3.0-tts). The video's captions weren't available, so its claims were tested from its title only.

**Test machine:** RTX 3060 12 GB, 12 logical CPU threads, Windows. Ming ran on torch 2.6 CUDA 12.4 without `flash-attn`, which has no ready Windows wheel. Kokoro ran on Aether's torch 2.8. Each model ran on the same lines, in a separate process.

### Speed

"Real-time" is seconds of speech made per second of work; below 1.0x, speech takes longer to make than to play.

| Engine | Where | Short reply (2.7 s of speech) | Real-time |
| :--- | :--- | :--- | :--- |
| Kokoro | RTX 3060 | 0.13 s | About 20x |
| Kokoro | CPU, 12 threads | 0.97 s | About 2.7x |
| Kokoro | CPU, 2 threads | 1.89 s | About 1.4x |
| Edge-TTS | Microsoft's cloud | 0.6 to 1.3 s to first audio, streaming | Streams |
| **Ming** | RTX 3060 | **9.8 s** | **0.3x** |
| **Ming** | CPU, 12 threads, 32-bit | **30.7 s** | **0.09x** |
| **Ming** | CPU, 2 threads, 32-bit | **38.1 s** | **0.07x** |

Longer lines on the GPU were about the same or a little better: 8.5 s of speech took 22 s (0.39x), and expressive lines ran at 0.30x.

### Memory and disk

| | Ming | Kokoro |
| :--- | :--- | :--- |
| Graphics memory | 3.05 GB peak | 0.76 GB peak |
| System memory on CPU | 7.54 GB peak | Not measured |
| Disk | 2.8 GB model, plus a separate 4.7 GB environment because of pinned versions | Small model |

### What else was found

- **"Runs on CPU" is only partly true.** The shipped code fails on CPU in 16-bit with a data-type error. It ran in 32-bit after a one-line change in the test script, but it took 11 to 14 times longer than the speech itself.
- **The `cfg` setting made no difference to speed** with a built-in voice. A short line took 9.4 to 9.7 s at each setting.
- **No streaming**, so she can't start speaking until the whole line is ready.
- **Not tested:** `flash-attn` on Linux, or faster GPUs. A Linux GPU machine could be quicker, but reaching real time would need more than three times this speed.

### Clarity, as heard by speech recognition

`faster-whisper` base.en, so this is a rough check of clarity, not of how pleasant a voice is.

| Line | Ming | Kokoro | Edge-TTS |
| :--- | :--- | :--- | :--- |
| Rajesh | "Rajas" | Right | Right |
| OmniRoute | "Omnirout" | Right | "Om near out" |
| Bengaluru, Oracle VM | Right | Right | Right |
| Plain sentences | Right | Right | Right |

One Ming run of the short line was heard as "I **hurt** you clearly". Sigh, laughter and emotion can't be judged this way, and the Tanglish and Hindi samples weren't checked by recognition, so all of those need listening.

### Decision

- **Live replies:** not Ming. A one-sentence reply would add about 10 seconds of silence.
- **Possible later use:** pre-generated lines, such as greetings or a designed voice for her, if the samples sound clearly better.
- **Her live voice:** keep Kokoro with Edge-TTS as the fallback.

### If another machine becomes available

| Machine | What to run | Why |
| :--- | :--- | :--- |
| Another CPU-only Oracle VM | **Kokoro, not Ming** | Kokoro beat real time on 2 x86 threads here. Ming would need 14 s of work for each second of speech and about 7.5 GB of memory. ARM speed is unmeasured, so test first |
| A machine with a strong GPU | Rerun Ming with `flash-attn` | The only setup likely to change this verdict |

To rerun: copy `benchmarks/tts_eval/` to the machine, clone the Ming repo beside it, download the model to `models/ming-0.5b` and run from inside the repo folder:

```bash
python ../eval_ming.py cuda
python ../eval_ming2.py cpu 2
python ../eval_current.py
```

The scripts expect a `tts_eval` folder holding `Ming-3.0-tts/`, `models/ming-0.5b/` and themselves. Use Ming's pinned requirements in a separate environment. `eval_current.py` runs in Aether's own environment and writes to `out/` beside it. Each script stops itself at a time limit.
