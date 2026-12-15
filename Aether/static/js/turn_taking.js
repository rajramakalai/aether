/**
 * Turn-taking for hands-free talk: when has Master finished, and is he talking over Aether?
 *
 * Silero VAD (@ricky0123/vad-web, files in /static/vendor/vad from scripts/fetch_voice_models.py) runs on the mic
 * stream VoiceArbiter already holds. Each time he pauses, the turn so far is sent to /api/aether/end-of-turn
 * (Smart Turn, core/turn_detector.py): "complete" ends the turn, "incomplete" keeps listening, and a pause that
 * goes on past MAX_WAIT_MS ends it anyway. Without Smart Turn, a fixed pause ends the turn (SILENCE_ONLY_MS).
 *
 * While Aether speaks, barge-in watches for steady, confident speech (BARGE_IN_*). It is allowed only after this
 * browser's echo test passed with the same microphone: her own voice through the speakers must not set it off.
 *
 * GET /api/aether/voice-features decides which of these run; anything off leaves VoiceArbiter as it was.
 */

const VAD_ASSETS = '/aether/static/vendor/vad/';
const PAUSE_MS = 400;            // a pause this long asks Smart Turn
const SILENCE_ONLY_MS = 900;     // without Smart Turn, a pause this long ends the turn
const MAX_WAIT_MS = 2500;        // "incomplete", then silence this long: the turn ends anyway
const TURN_WINDOW_S = 8;         // Smart Turn hears the last 8 s
const BARGE_IN_PROB = 0.85;      // per-frame speech probability while she speaks
const BARGE_IN_FRAMES = 8;       // 8 frames of 32 ms in a row (~0.25 s)
const ECHO_TEST_KEY = 'aether.echoTest';
const ECHO_TEST_MIN_S = 2.0;     // the test counts only if this much of her voice played

function concatSamples(chunks) {
    const total = chunks.reduce((n, c) => n + c.length, 0);
    const out = new Float32Array(total);
    let at = 0;
    for (const c of chunks) { out.set(c, at); at += c.length; }
    return out;
}

/** Median F0 over voiced 64 ms frames of 16 kHz audio (70-420 Hz), the same autocorrelation VoiceArbiter uses. */
function estimatePitchOf(samples, sampleRate = 16000) {
    const size = 1024;
    const minLag = Math.floor(sampleRate / 420);
    const maxLag = Math.floor(sampleRate / 70);
    const starts = [];
    for (let s = 0; s + size <= samples.length; s += size) starts.push(s);
    const step = Math.max(1, Math.floor(starts.length / 40));  // at most ~40 frames
    const pitches = [];
    for (let k = 0; k < starts.length; k += step) {
        const frame = samples.subarray(starts[k], starts[k] + size);
        let sumSq = 0;
        for (let i = 0; i < size; i++) sumSq += frame[i] * frame[i];
        if (Math.sqrt(sumSq / size) < 0.010) continue;
        let bestLag = -1, bestCorr = 0;
        for (let lag = minLag; lag <= maxLag; lag++) {
            let corr = 0;
            for (let i = 0; i < size - lag; i++) corr += frame[i] * frame[i + lag];
            if (corr > bestCorr) { bestCorr = corr; bestLag = lag; }
        }
        if (bestLag > 0 && bestCorr > 0.20 * sumSq) pitches.push(sampleRate / bestLag);
    }
    if (!pitches.length) return 0.0;
    pitches.sort((a, b) => a - b);
    return Math.round(pitches[Math.floor(pitches.length / 2)]);
}

function readEchoTest() {
    try { return JSON.parse(localStorage.getItem(ECHO_TEST_KEY) || 'null'); } catch (e) { return null; }
}

function writeEchoTest(result) {
    try { localStorage.setItem(ECHO_TEST_KEY, JSON.stringify(result)); } catch (e) {}
}

async function fetchVoiceFeatures() {
    try {
        const res = await fetch('/api/aether/voice-features');
        if (res.ok) return await res.json();
    } catch (e) {
        console.warn('[Turn-taking] could not read voice features:', e);
    }
    const off = { on: false, reason: 'could not reach /api/aether/voice-features' };
    return { speech_detector: off, smart_turn: off, barge_in: off };
}

class TurnTaker {
    /**
     * options: features (from fetchVoiceFeatures), deviceId, isAgentSpeaking(), isAgentAudible(), onSpeechStart(),
     * onTurnEnd({reason, probability, ms, pitchHz, seconds, samples}), onBargeIn(), onStatus(text)
     */
    constructor(options) {
        this.features = options.features;
        this.deviceId = options.deviceId || 'default';
        this.isAgentSpeaking = options.isAgentSpeaking || (() => false);  // about to speak, speaking, or settling
        this.isAgentAudible = options.isAgentAudible || this.isAgentSpeaking;  // her audio is actually playing
        this.onSpeechStart = options.onSpeechStart || (() => {});
        this.onTurnEnd = options.onTurnEnd || (() => {});
        this.onBargeIn = options.onBargeIn || (() => {});
        this.onStatus = options.onStatus || (() => {});

        this.vad = null;
        this.chunks = [];          // speech segments of the turn so far
        this.inTurn = false;
        this.turnSeq = 0;          // a Smart Turn answer for an older pause is ignored
        this.waitTimer = null;
        this.loudFrames = 0;
        this.echoTest = null;      // set while runEchoTest is listening
    }

    get smartTurnOn() { return !!this.features.smart_turn?.on; }

    get bargeInAllowed() {
        if (!this.features.barge_in?.on) return false;
        const test = readEchoTest();
        return !!(test && test.passed && test.deviceId === this.deviceId);
    }

    async start(stream) {
        if (!window.vad || !window.ort) throw new Error('speech detector scripts did not load');
        this.vad = await vad.MicVAD.new({
            model: 'v5',
            baseAssetPath: VAD_ASSETS,
            onnxWASMBasePath: VAD_ASSETS,
            startOnLoad: false,
            redemptionMs: this.smartTurnOn ? PAUSE_MS : SILENCE_ONLY_MS,
            preSpeechPadMs: 300,
            minSpeechMs: 250,
            positiveSpeechThreshold: 0.5,
            negativeSpeechThreshold: 0.35,
            // VoiceArbiter owns the stream: the VAD must not stop its tracks.
            getStream: async () => stream,
            pauseStream: async () => {},
            resumeStream: async () => stream,
            onFrameProcessed: (probs) => this._frame(probs),
            onSpeechStart: () => this._speechStart(),
            onSpeechEnd: (audio) => this._speechEnd(audio),
        });
        await this.vad.start();
    }

    async destroy() {
        this._clearWait();
        this.turnSeq++;
        if (this.vad) {
            try { await this.vad.destroy(); } catch (e) {}
            this.vad = null;
        }
    }

    _clearWait() {
        if (this.waitTimer) { clearTimeout(this.waitTimer); this.waitTimer = null; }
    }

    _frame(probs) {
        const speaking = this.isAgentSpeaking();
        if (this.echoTest && this.isAgentAudible()) {
            this.echoTest.maxProb = Math.max(this.echoTest.maxProb, probs.isSpeech);
            this.echoTest.frames++;
        }
        if (!speaking) { this.loudFrames = 0; return; }
        this.loudFrames = probs.isSpeech >= BARGE_IN_PROB ? this.loudFrames + 1 : 0;
        if (this.loudFrames === BARGE_IN_FRAMES) {
            if (this.echoTest) {
                this.echoTest.triggered = true;
            } else if (this.bargeInAllowed) {
                this._clearWait();
                this.turnSeq++;
                this.inTurn = true;  // this segment, when it ends, is his turn
                this.chunks = [];
                this.onBargeIn();
            }
        }
    }

    _speechStart() {
        if (this.isAgentSpeaking()) return;  // her voice, or a barge-in (handled per frame)
        this._clearWait();
        this.turnSeq++;
        if (!this.inTurn) {
            this.inTurn = true;
            this.chunks = [];
            this.onSpeechStart();
        }
    }

    async _speechEnd(audio) {
        // A segment that began while she spoke (her voice) is not his turn, unless it was a barge-in.
        if (this.isAgentSpeaking() || !this.inTurn) return;
        this.chunks.push(audio);
        const seq = ++this.turnSeq;
        if (!this.smartTurnOn) {
            this._finish('silence', null);
            return;
        }
        const turn = concatSamples(this.chunks);
        const tail = turn.subarray(Math.max(0, turn.length - TURN_WINDOW_S * 16000));
        let verdict = null;
        try {
            const res = await fetch('/api/aether/end-of-turn', {
                method: 'POST',
                headers: { 'Content-Type': 'application/octet-stream' },
                body: tail,
            });
            if (res.ok) verdict = await res.json();
            else this.onStatus(`Smart Turn failed (${res.status}); ending on silence`);
        } catch (e) {
            this.onStatus('Smart Turn unreachable; ending on silence');
        }
        if (seq !== this.turnSeq) return;  // he spoke again meanwhile
        if (!verdict) { this._finish('silence', null); return; }
        if (verdict.complete) {
            this._finish('complete', verdict);
        } else {
            this.onStatus(`Listening — sounds unfinished (${Math.round(verdict.probability * 100)}% done)`);
            this.waitTimer = setTimeout(() => {
                if (seq === this.turnSeq) this._finish('timeout', verdict);
            }, MAX_WAIT_MS);
        }
    }

    _finish(reason, verdict) {
        this._clearWait();
        const turn = concatSamples(this.chunks);
        this.chunks = [];
        this.inTurn = false;
        this.onTurnEnd({
            reason,
            probability: verdict ? verdict.probability : null,
            ms: verdict ? verdict.ms : null,
            pitchHz: estimatePitchOf(turn),
            seconds: turn.length / 16000,
            samples: turn,  // the whole turn at 16 kHz, for nano (/api/aether/transcribe)
        });
    }

    /**
     * Plays a sentence in Aether's voice and watches whether it would count as Master talking over her.
     * speak(onDone) must start her speech and call onDone when it ends. Saves the result for this microphone.
     */
    runEchoTest(speak) {
        return new Promise((resolve) => {
            this.echoTest = { triggered: false, maxProb: 0, frames: 0 };
            speak(() => {
                const heardSeconds = this.echoTest.frames * 0.032;
                const result = {
                    // Passing needs her voice actually played (2 s at least) and never mistaken for his.
                    passed: heardSeconds >= ECHO_TEST_MIN_S && !this.echoTest.triggered,
                    heardSeconds: Math.round(heardSeconds * 10) / 10,
                    maxProb: Math.round(this.echoTest.maxProb * 100) / 100,
                    deviceId: this.deviceId,
                    at: new Date().toISOString(),
                };
                this.echoTest = null;
                writeEchoTest(result);
                resolve(result);
            });
        });
    }
}
