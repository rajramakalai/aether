/**
 * Affective TTS Player
 * Neural Audio Stream playback with fallback to Browser Web Speech Synthesis.
 * Synchronizes audio frequency energy into the Affective Neural Orb and prevents speaker loopback.
 */

/**
 * What Master heard (design doc 07): splits a reply at the last whole sentence that had played by `share` (0..1 of
 * the text). A sentence cut halfway counts as unheard. Returns {said, unsaid}.
 */
function splitAtShare(text, share) {
    text = text || '';
    const pos = Math.max(0, Math.min(1, share)) * text.length;
    const sentences = text.match(/[^.!?]*[.!?]+["'”’)\]]*\s*|[^.!?]+$/g) || [text];
    let said = '';
    for (const s of sentences) {
        if (said.length + s.trimEnd().length > pos + 1) break;
        said += s;
    }
    return { said: said.trim(), unsaid: text.slice(said.length).trim() };
}

class TTSPlayer {
    constructor(options = {}) {
        this.orb = options.orb || null;
        this.voice = options.voice || "kokoro:blend_adaptive";
        this.mode = options.mode || "edge"; // "edge" (backend neural stream) or "browser" (SpeechSynthesis)

        this.audioEl = new Audio();
        this.audioContext = null;
        this.analyser = null;
        this.sourceNode = null;
        this.playing = false;
        this.animFrameId = null;

        this.onPrepare = options.onPrepare || (() => {});
        this.onStart = options.onStart || (() => {});
        this.onEnd = options.onEnd || (() => {});
        this.onVoiceFailed = options.onVoiceFailed || (() => {});
        this.onCut = options.onCut || (() => {});   // doc 07: her voice stopped before the end
        this.text = '';          // what she is saying now
        this.browserVoice = false;
        this.boundaryChar = 0;   // browser voice: where the word being spoken starts
        this.active = false;   // from speak() until she has finished or been stopped, including while audio loads
        this.turn = 0;         // an older speak() whose audio fails must not start talking over a newer one
        this._finishCb = null;

        this.initAudioBinding();
    }

    initAudioBinding() {
        // "playing", not "play": "play" fires as soon as play() is called, while the audio may be a minute from arriving.
        this.audioEl.onplaying = () => {
            this.playing = true;
            this.onStart();
            this.trackVoiceEnergy();
        };

        this.audioEl.onended = () => {
            this.playing = false;
            this.active = false;
            if (this.orb) this.orb.setAudioEnergy(0.0);
            this._settleFinish();
            this.onEnd();
        };

        // A failed load also rejects play(), and speak() handles that; this is for audio breaking off once started.
        this.audioEl.onerror = (e) => {
            console.warn("Audio element error during playback:", e);
            if (!this.playing) {
                this._settleFinish();
                return;
            }
            const cut = this.cutRecord('broke_off');
            this.playing = false;
            this.active = false;
            if (this.orb) this.orb.setAudioEnergy(0.0);
            this._settleFinish();
            this.onEnd();
            this.onCut(cut);
        };
    }

    /**
     * How far her voice got, measured from playback. Only what reached the speaker is known, not what Master took in.
     * precision: "none_played" (stopped before audio started), "word" (browser voice, from its word boundaries),
     * "sentence" (audio of known length, split by time), "unknown" (streamed audio whose length is not known yet).
     */
    heard() {
        const text = this.text || '';
        if (!this.playing) return { share: 0, precision: 'none_played', played_s: 0, total_s: null };
        if (this.browserVoice) {
            return { share: text.length ? this.boundaryChar / text.length : 0, precision: 'word', played_s: null, total_s: null };
        }
        const played = this.audioEl.currentTime || 0;
        const total = this.audioEl.duration;
        if (!isFinite(total) || !(total > 0)) {
            return { share: null, precision: 'unknown', played_s: Math.round(played * 10) / 10, total_s: null };
        }
        return { share: played / total, precision: 'sentence',
                 played_s: Math.round(played * 10) / 10, total_s: Math.round(total * 10) / 10 };
    }

    /** What was cut, before the player is reset: {text, cause, share, precision, played_s, total_s}. */
    cutRecord(cause) {
        return { text: this.text, cause, ...this.heard() };
    }

    setupAudioContext() {
        if (this.audioContext) return;
        try {
            const AudioCtx = window.AudioContext || window.webkitAudioContext;
            this.audioContext = new AudioCtx();
            this.sourceNode = this.audioContext.createMediaElementSource(this.audioEl);
            this.analyser = this.audioContext.createAnalyser();
            this.analyser.fftSize = 128;

            this.sourceNode.connect(this.analyser);
            this.analyser.connect(this.audioContext.destination);
        } catch (e) {
            console.warn("Could not bind AudioContext to audio element:", e);
        }
    }

    trackVoiceEnergy() {
        if (!this.analyser || !this.playing) return;

        const dataArray = new Uint8Array(this.analyser.frequencyBinCount);
        const loop = () => {
            if (!this.playing || !this.analyser) return;

            this.analyser.getByteFrequencyData(dataArray);
            let sum = 0;
            for (let i = 0; i < dataArray.length; i++) {
                sum += dataArray[i];
            }
            const avg = sum / dataArray.length;
            const normalized = (avg / 90.0) * 1.2;

            if (this.orb) {
                this.orb.setAudioEnergy(normalized);
            }

            this.animFrameId = requestAnimationFrame(loop);
        };
        loop();
    }

    async speak(text, prosody = {}, onFinished = null) {
        if (!text || text.trim().length === 0) return;
        this.halt(); // Stop any previous utterance
        const turn = ++this.turn;
        this.active = true;
        this.text = text;
        this.browserVoice = false;
        this.boundaryChar = 0;

        // Notify arbiter immediately to pause microphone before audio starts downloading
        this.onPrepare();

        if (this.mode === "edge") {
            try {
                this.setupAudioContext();
                if (this.audioContext && this.audioContext.state === 'suspended') {
                    await this.audioContext.resume();
                }

                // Query backend TTS streaming endpoint with dynamic emotion & actor delivery
                const emotionParam = prosody.emotion ? `&emotion=${encodeURIComponent(prosody.emotion)}` : '';
                const url = `/api/aether/tts?text=${encodeURIComponent(text)}&voice=${encodeURIComponent(prosody.voice || this.voice)}&rate=${encodeURIComponent(prosody.rate_pct || "default")}&pitch=${encodeURIComponent(prosody.pitch || "default")}${emotionParam}`;
                this.audioEl.src = url;

                this._finishCb = onFinished || null;

                await this.audioEl.play();
                return;
            } catch (err) {
                if (turn !== this.turn || err.name === 'AbortError') return;   // stopped, or a newer sentence took over
                console.warn("Neural audio streaming failed, falling back to browser SpeechSynthesis:", err);
                this.onVoiceFailed();
            }
        }

        // Fallback: Browser Web SpeechSynthesis
        this.speakBrowser(text, prosody, onFinished);
    }

    speakBrowser(text, prosody = {}, onFinished = null) {
        if (!window.speechSynthesis) {
            this.active = false;
            this.onEnd();
            return;
        }

        window.speechSynthesis.cancel();
        const utterance = new SpeechSynthesisUtterance(text);
        this.browserVoice = true;
        this.boundaryChar = 0;
        utterance.onboundary = (e) => { if (e.name !== 'sentence') this.boundaryChar = e.charIndex; };
        utterance.rate = prosody.rate || 1.0;

        const voices = window.speechSynthesis.getVoices();
        // English voices only: Edge lists "Natural" voices for every language, and the first one is not English.
        const english = voices.filter(v => v.lang.toLowerCase().startsWith('en'));
        const preferredVoice = english.find(v => v.name.includes('Ava') || v.name.includes('Jenny')) ||
                               english.find(v => v.lang.includes('en-IN') || v.lang.includes('en-US')) ||
                               english[0];
        utterance.lang = 'en-IN';
        if (preferredVoice) {
            utterance.voice = preferredVoice;
        }

        utterance.onstart = () => {
            this.playing = true;
            this.onStart();
            if (this.orb) this.orb.setAudioEnergy(0.65);
        };

        this._finishCb = onFinished || null;
        utterance.onend = () => {
            this.playing = false;
            this.active = false;
            if (this.orb) this.orb.setAudioEnergy(0.0);
            this._settleFinish();
            this.onEnd();
        };

        utterance.onerror = () => {
            this.playing = false;
            if (!this.active) {
                this._settleFinish();
                return;     // cancelled by stop(), which has already reported the end
            }
            this.active = false;
            this._settleFinish();
            this.onEnd();
        };

        window.speechSynthesis.speak(utterance);
    }

    /**
     * Something cut her off: silence now, and she is no longer "speaking".
     * cause: "barge_in" (the speech detector heard someone over her) or "pressed" (Master pressed to talk).
     */
    stop(cause = 'pressed') {
        const wasActive = this.active;
        const cut = wasActive ? this.cutRecord(cause) : null;
        this.halt();
        if (wasActive) this.onEnd();
        if (cut) this.onCut(cut);
    }

    _settleFinish() {
        const cb = this._finishCb;
        this._finishCb = null;
        if (cb) {
            try { cb(); } catch (e) {}
        }
    }

    halt() {
        this.turn++;
        this.active = false;
        this.playing = false;
        this._settleFinish();
        if (this.audioEl) {
            this.audioEl.pause();
            this.audioEl.removeAttribute('src');
            this.audioEl.load(); // Stop network buffering and audio immediately
        }
        if (window.speechSynthesis) {
            window.speechSynthesis.cancel();
        }
        if (this.animFrameId) {
            cancelAnimationFrame(this.animFrameId);
            this.animFrameId = null;
        }
        if (this.orb) {
            this.orb.setAudioEnergy(0.0);
        }
    }

    isPlaying() {
        return this.playing;
    }

    /** Speaking, or still waiting for the audio to arrive. */
    isBusy() {
        return this.active;
    }
}
