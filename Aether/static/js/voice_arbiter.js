/**
 * Voice Activity Arbiter & Turn-Taking Engine
 * Web Audio API real-time FFT energy extraction, en-IN Web Speech STT,
 * Microphone Device Selector (with NVIDIA Broadcast detection), and Absolute Acoustic Mute during Speech.
 */

class VoiceArbiter {
    constructor(options = {}) {
        this.lang = options.lang || 'en-IN';
        this.orb = options.orb || null;
        this.ttsPlayer = options.ttsPlayer || null;

        this.onInterim = options.onInterim || (() => {});
        this.onFinal = options.onFinal || (() => {});
        this.onAmbientOverhear = options.onAmbientOverhear || (() => {});
        this.onArbitrate = options.onArbitrate || null;
        this.onListeningChange = options.onListeningChange || (() => {});
        this.onTurnStatus = options.onTurnStatus || (() => {});
        this.onBargeIn = options.onBargeIn || (() => {});

        // Hands-free turn-taking (turn_taking.js): finals are held until the turn ends.
        this.voiceFeatures = null;
        this.turnTaker = null;
        this.heldText = '';
        this.pendingInterim = '';
        this.turnOver = false;
        this.turnPitchHz = 0.0;
        this.flushTimer = null;

        // His words from Cohere nano (POST /api/aether/transcribe) instead of the browser's recogniser, whose words are
        // kept only as the fallback. Hands-free: the speech detector's turn audio. Push-to-talk: the press, recorded.
        this.nanoPending = false;  // a hands-free turn is with nano
        this.pressRecorder = null; // push-to-talk: {proc, chunks, rate} while held
        this.pressJob = null;      // push-to-talk: {web, webDone, nano, settled} for the last press

        this.isListening = false;
        this.selectedDeviceId = null;
        this.echoShieldEnabled = true;
        this.isMutedForTTS = false;
        this.isPushToTalk = true; // Default to Push-to-Talk to completely eliminate speaker-mic feedback!
        this.isDirectAddressing = false; // True from the press until recognition has delivered that press's words
        this.pttHeld = false;
        this.lastInterim = '';
        this.heardWords = false;

        this.audioContext = null;
        this.analyser = null;
        this.micStream = null;
        this.recognition = null;
        this.animFrameId = null;

        this.initRecognition();
    }

    async enumerateAudioDevices(selectEl) {
        if (!navigator.mediaDevices || !navigator.mediaDevices.enumerateDevices) return;
        try {
            // First check if labels are visible. If not, request temporary mic permission to unlock labels!
            let devices = await navigator.mediaDevices.enumerateDevices();
            let audioInputs = devices.filter(d => d.kind === 'audioinput');

            const hasLabels = audioInputs.some(d => d.label && d.label.length > 0);
            if (!hasLabels) {
                try {
                    const tempStream = await navigator.mediaDevices.getUserMedia({ audio: true });
                    tempStream.getTracks().forEach(t => t.stop());
                    devices = await navigator.mediaDevices.enumerateDevices();
                    audioInputs = devices.filter(d => d.kind === 'audioinput');
                } catch (e) {
                    console.warn("Microphone permission prompt skipped or denied:", e);
                }
            }

            if (selectEl && audioInputs.length > 0) {
                selectEl.innerHTML = '';
                let nvidiaFound = false;

                audioInputs.forEach((device, index) => {
                    const opt = document.createElement('option');
                    opt.value = device.deviceId;
                    let label = device.label || `Microphone ${index + 1}`;

                    if (label.toLowerCase().includes('nvidia') || label.toLowerCase().includes('broadcast')) {
                        label = `🛡️ ${label} (Recommended)`;
                        opt.selected = true;
                        this.selectedDeviceId = device.deviceId;
                        nvidiaFound = true;
                    } else if (label.toLowerCase().includes('voicemeeter')) {
                        label = `🎛️ ${label}`;
                    } else if (label.toLowerCase().includes('usb') || label.toLowerCase().includes('headset')) {
                        label = `🎧 ${label}`;
                    }

                    opt.textContent = label;
                    selectEl.appendChild(opt);
                });

                selectEl.addEventListener('change', async (e) => {
                    this.selectedDeviceId = e.target.value;
                    if (this.isListening) {
                        this.stopListening();
                        await this.startListening();
                    }
                });
            }
        } catch (err) {
            console.warn("Could not enumerate audio devices:", err);
        }
    }

    initRecognition() {
        const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
        if (!SpeechRecognition) {
            console.warn("Web Speech API not supported in this browser. Fallback mode active.");
            return;
        }

        this.recognition = new SpeechRecognition();
        this.recognition.continuous = true;
        this.recognition.interimResults = true;
        this.recognition.lang = this.lang;

        this.recognition.onstart = () => {
            this.isListening = true;
            this.onListeningChange(true);
            if (this.orb) this.orb.setAffectiveState("ACTIVE_PERCEPTUAL_LISTENING");
        };

        this.recognition.onend = () => {
            // If we intentionally muted for TTS, DO NOT auto-restart!
            if (this.isMutedForTTS) {
                return;
            }

            if (this.isListening) {
                try {
                    this.recognition.start();
                } catch (e) {
                    this.isListening = false;
                    this.onListeningChange(false);
                }
            } else {
                this.finishPress();
                this.onListeningChange(false);
            }
        };

        this.recognition.onresult = (event) => {
            // Absolute Echo Shield: If assistant is speaking, discard all recognition!
            if (this.isMutedForTTS || (this.ttsPlayer && this.ttsPlayer.isPlaying())) {
                return;
            }

            let interimText = '';
            let finalText = '';

            for (let i = event.resultIndex; i < event.results.length; ++i) {
                const transcript = event.results[i][0].transcript;
                if (event.results[i].isFinal) {
                    finalText += transcript;
                } else {
                    interimText += transcript;
                }
            }

            this.lastInterim = interimText;
            if (finalText.trim()) this.heardWords = true;

            if (interimText) {
                if (!this.isPushToTalk || this.isDirectAddressing) {
                    this.onInterim(interimText);
                }
            }

            if (this.turnTaker) {
                this.holdForTurnEnd(finalText, interimText);
                return;
            }

            if (this.pressJob && !this.pressJob.webDone) {
                // Push-to-talk with nano: these words wait in case nano does not answer.
                if (finalText.trim()) this.pressJob.web = `${this.pressJob.web} ${finalText.trim()}`.trim();
                this.pressJob.interim = interimText.trim();
                return;
            }

            if (finalText && finalText.trim().length > 1) {
                const cleanedText = finalText.trim();
                const estimatedPitch = this.estimateCurrentPitch();

                if (this.onArbitrate) {
                    this.onArbitrate(cleanedText, estimatedPitch, this.isDirectAddressing);
                } else if (this.isPushToTalk && !this.isDirectAddressing) {
                    // Passive Overhearing: room chatter overheard without pressing spacebar
                    console.log("[Passive Overhearing]", cleanedText);
                    this.onAmbientOverhear(cleanedText);
                } else {
                    this.onFinal(cleanedText);
                }
            }
        };

        this.recognition.onerror = (event) => {
            if (event.error === 'not-allowed') {
                this.stopListening();
            }
        };
    }

    /** Recognition has ended after a push-to-talk release: its last words have arrived, or never will. */
    finishPress() {
        const unfinished = this.lastInterim.trim();
        this.lastInterim = '';
        const job = this.pressJob;
        if (job && !job.webDone) {
            if (!job.web && job.interim && job.interim.length > 1) job.web = job.interim;
            job.webDone = true;
            this.heardWords = false;
            this.settlePress(job);
            if (this.isPushToTalk && !this.pttHeld) this.isDirectAddressing = false;
            return;
        }
        if (this.isDirectAddressing && this.isPushToTalk) {
            if (!this.heardWords && unfinished.length > 1) {
                // Released before recognition settled on a final: what it had so far is what he said.
                if (this.onArbitrate) this.onArbitrate(unfinished, this.estimateCurrentPitch(), true);
                else this.onFinal(unfinished);
            } else if (!this.heardWords) {
                this.onTurnStatus('Push-to-talk: no words came through. Hold while you speak.');
            }
        }
        this.heardWords = false;
        if (this.isPushToTalk && !this.pttHeld) this.isDirectAddressing = false;
    }

    async loadVoiceFeatures() {
        this.voiceFeatures = await fetchVoiceFeatures();
        return this.voiceFeatures;
    }

    /** Recognition's words wait here until the speech detector says the turn is over. */
    holdForTurnEnd(finalText, interimText) {
        if (finalText && finalText.trim()) {
            this.heldText = `${this.heldText} ${finalText.trim()}`.trim();
        }
        this.pendingInterim = interimText.trim();
        if (this.turnOver && !this.pendingInterim) {
            this.flushHeldTurn();
        } else if (this.heldText && !this.turnTaker.inTurn && !this.turnOver && !this.flushTimer && !this.nanoPending) {
            // Words the speech detector never heard as speech (too quiet): do not hold them forever.
            this.flushTimer = setTimeout(() => this.flushHeldTurn(), 1500);
        }
    }

    /** Nano in use: on here (voice-features), and English (it has no Tamil, so Tanglish stays with the browser). */
    get nanoOn() {
        return !!this.voiceFeatures?.transcriber?.on && this.lang === 'en-IN';
    }

    /** {text, heard, source, ms} from nano, or null (too short, or no copy of nano answered). */
    async transcribeAudio(samples) {
        if (!samples || samples.length < 0.3 * 16000) return null;
        const ctrl = typeof AbortController !== 'undefined' ? new AbortController() : null;
        const timer = ctrl ? setTimeout(() => ctrl.abort(), 19000) : null;
        try {
            const res = await fetch('/api/aether/transcribe', {
                method: 'POST',
                headers: { 'Content-Type': 'application/octet-stream' },
                body: samples,
                signal: ctrl ? ctrl.signal : undefined,
            });
            if (res.ok) return await res.json();
            console.warn('[Nano] transcribe failed:', res.status, await res.text());
        } catch (e) {
            console.warn('[Nano] transcribe unreachable:', e);
        } finally {
            if (timer) clearTimeout(timer);
        }
        return null;
    }

    /** Identify speaker directly from raw 16 kHz float32 PCM samples (for browser-STT turns when nano is off). */
    async identifySpeakerAudio(samples) {
        if (!samples || samples.length < 0.75 * 16000) return null;
        const ctrl = typeof AbortController !== 'undefined' ? new AbortController() : null;
        const timer = ctrl ? setTimeout(() => ctrl.abort(), 5000) : null;
        try {
            const res = await fetch('/api/aether/identify-speaker', {
                method: 'POST',
                headers: { 'Content-Type': 'application/octet-stream' },
                body: samples,
                signal: ctrl ? ctrl.signal : undefined,
            });
            if (res.ok) return await res.json();
        } catch (e) {
            console.warn('[SpeakerID] identify-speaker failed:', e);
        } finally {
            if (timer) clearTimeout(timer);
        }
        return null;
    }

    deliver(text, pitch, isDirect, speaker = null) {
        if (!text || text.length <= 1) return;
        if (this.onArbitrate) this.onArbitrate(text, pitch, isDirect, speaker);
        else this.onFinal(text);
    }

    turnEnded(info) {
        this.turnPitchHz = info.pitchHz;
        this.turnSpeaker = null;
        const how = info.reason === 'complete' ? `finished (${Math.round(info.probability * 100)}%, ${info.ms} ms)`
            : info.reason === 'timeout' ? 'pause ran long' : 'pause';
        this.onTurnStatus(`Turn ended: ${how}`);
        if (this.nanoOn && info.samples && info.samples.length >= 0.3 * 16000) {
            this.nanoPending = true;
            clearTimeout(this.flushTimer);
            this.flushTimer = null;
            const direct = this.isDirectAddressing;
            this.transcribeAudio(info.samples).then(async (r) => {
                this.nanoPending = false;
                if (r && r.text) {
                    // Nano's words replace the browser's for this turn (and carry voiceprint speaker info).
                    clearTimeout(this.flushTimer);
                    this.flushTimer = null;
                    this.heldText = '';
                    this.pendingInterim = '';
                    this.turnOver = false;
                    this.turnPitchHz = 0.0;
                    this.onTurnStatus(`Heard by nano (${r.source === 'helper' ? 'PC GPU' : 'VM'}, ${r.ms} ms)`);
                    this.deliver(r.text, info.pitchHz || this.estimateCurrentPitch(), direct, r.speaker || null);
                } else {
                    this.onTurnStatus('Nano did not answer; using the browser\'s words');
                    if (info.samples && info.samples.length >= 0.75 * 16000) {
                        this.turnSpeaker = await this.identifySpeakerAudio(info.samples);
                    }
                    this.endTurnWithBrowserWords();
                }
            });
            return;
        }
        if (info.samples && info.samples.length >= 0.75 * 16000 && this.voiceFeatures?.speaker_id?.on) {
            this.identifySpeakerAudio(info.samples).then((spk) => {
                this.turnSpeaker = spk;
                this.endTurnWithBrowserWords();
            });
            return;
        }
        this.endTurnWithBrowserWords();
    }

    endTurnWithBrowserWords() {
        this.turnOver = true;
        if (this.heldText && !this.pendingInterim) {
            this.flushHeldTurn();
        } else {
            // Recognition is still finishing the last words.
            clearTimeout(this.flushTimer);
            this.flushTimer = setTimeout(() => this.flushHeldTurn(), 1500);
        }
    }

    flushHeldTurn() {
        clearTimeout(this.flushTimer);
        this.flushTimer = null;
        const text = `${this.heldText} ${this.pendingInterim}`.trim();
        const pitch = this.turnPitchHz || this.estimateCurrentPitch();
        const speaker = this.turnSpeaker || null;
        this.heldText = '';
        this.pendingInterim = '';
        this.turnOver = false;
        this.turnPitchHz = 0.0;
        this.turnSpeaker = null;
        if (text.length <= 1) return;
        if (this.onArbitrate) {
            this.onArbitrate(text, pitch, this.isDirectAddressing, speaker);
        } else {
            this.onFinal(text);
        }
    }

    async startTurnTaking() {
        if (!this.voiceFeatures?.speech_detector?.on || this.isPushToTalk || !this.micStream) return;
        const taker = new TurnTaker({
            features: this.voiceFeatures,
            deviceId: this.selectedDeviceId || 'default',
            isAgentSpeaking: () => this.isMutedForTTS || !!(this.ttsPlayer && this.ttsPlayer.isPlaying()),
            isAgentAudible: () => !!(this.ttsPlayer && this.ttsPlayer.isPlaying()),
            onTurnEnd: (info) => this.turnEnded(info),
            onBargeIn: () => {
                console.log('[Barge-In] Master spoke over Aether. Stopping her speech.');
                if (this.ttsPlayer) this.ttsPlayer.stop('barge_in');
                this.resumeNow();
                this.onBargeIn();
            },
            onStatus: (text) => this.onTurnStatus(text),
        });
        try {
            await taker.start(this.micStream);
            if (!this.isListening || this.isPushToTalk || this.turnTaker) {  // stopped, or switched, meanwhile
                await taker.destroy();
                return;
            }
            this.turnTaker = taker;
            this.onTurnStatus(taker.smartTurnOn ? 'Turn-taking: Smart Turn' : 'Turn-taking: pause only');
        } catch (e) {
            console.warn('[Turn-taking] speech detector failed to start:', e);
            this.onTurnStatus(`Speech detector failed: ${e.message || e}; using the browser's end of speech`);
            await taker.destroy();
        }
    }

    async stopTurnTaking() {
        const taker = this.turnTaker;
        this.turnTaker = null;
        clearTimeout(this.flushTimer);
        this.flushTimer = null;
        this.heldText = '';
        this.pendingInterim = '';
        this.turnOver = false;
        if (taker) await taker.destroy();
    }

    /** After a barge-in: listen again at once, without the settle delay. */
    resumeNow() {
        this.isMutedForTTS = false;
        if (this.isListening && this.recognition) {
            try { this.recognition.start(); } catch (e) {}
        }
    }

    /**
     * Estimates fundamental frequency (F0) pitch using normalized autocorrelation on Web Audio PCM buffer.
     * Tuned for biological vocal registers (70 Hz to 420 Hz).
     */
    estimateCurrentPitch() {
        if (!this.analyser || !this.audioContext) return 0.0;
        try {
            const buffer = new Float32Array(this.analyser.fftSize);
            this.analyser.getFloatTimeDomainData(buffer);

            const sr = this.audioContext.sampleRate || 48000;
            let sumSq = 0;
            for (let i = 0; i < buffer.length; i++) {
                sumSq += buffer[i] * buffer[i];
            }
            const rms = Math.sqrt(sumSq / buffer.length);
            if (rms < 0.010) return 0.0; // Silence or micro-ambient noise

            const minLag = Math.floor(sr / 420); // ~420 Hz
            const maxLag = Math.floor(sr / 70);  // ~70 Hz
            if (maxLag >= buffer.length) return 0.0;

            let bestLag = -1;
            let bestCorr = 0;

            for (let lag = minLag; lag <= maxLag; lag++) {
                let corr = 0;
                for (let i = 0; i < buffer.length - lag; i++) {
                    corr += buffer[i] * buffer[i + lag];
                }
                if (corr > bestCorr) {
                    bestCorr = corr;
                    bestLag = lag;
                }
            }

            if (bestLag > 0 && bestCorr > 0.20 * sumSq) {
                return Math.round(sr / bestLag);
            }
        } catch (e) {
            console.warn("Client pitch autocorrelation error:", e);
        }
        return 0.0;
    }

    pauseForTTS() {
        this.isMutedForTTS = true;
        if (this.recognition) {
            try {
                this.recognition.abort(); // Immediately cancels speech recognition engine and purges buffer
            } catch (e) {}
        }
    }

    resumeAfterTTS() {
        // Wait 500ms for room acoustics and speaker resonance to fully settle
        setTimeout(() => {
            this.isMutedForTTS = false;
            if (this.isListening && !this.isPushToTalk && this.recognition) {
                try {
                    this.recognition.start();
                } catch (e) {}
            }
        }, 500);
    }

    async startListening() {
        // USER BARGE-IN: If user triggers mic (Spacebar / button), immediately cut Aether!
        if (this.ttsPlayer && this.ttsPlayer.isBusy()) {
            console.log("[User Interrupt] Stopping Aether speech immediately.");
            this.ttsPlayer.stop();
        }
        this.isMutedForTTS = false;

        if (this.isListening) return;

        // 1. Initialize Web Audio Context with Hardware Echo Cancellation and Noise Suppression
        try {
            const AudioCtx = window.AudioContext || window.webkitAudioContext;
            this.audioContext = new AudioCtx();

            const audioConstraints = {
                echoCancellation: true,
                noiseSuppression: true,
                autoGainControl: true
            };
            if (this.selectedDeviceId) {
                audioConstraints.deviceId = { exact: this.selectedDeviceId };
            }

            this.micStream = await navigator.mediaDevices.getUserMedia({ audio: audioConstraints, video: false });

            const source = this.audioContext.createMediaStreamSource(this.micStream);
            this.analyser = this.audioContext.createAnalyser();
            this.analyser.fftSize = 1024; // 512 frequency bins + sufficient lag resolution for 70Hz F0
            this.analyser.smoothingTimeConstant = 0.65;
            source.connect(this.analyser);
            if (this.isPushToTalk && this.isDirectAddressing && this.nanoOn) this.startPressRecorder(source);

            this.trackAudioEnergy();
            this.startTurnTaking();
        } catch (err) {
            console.warn("Microphone access for FFT visualizer failed:", err);
        }

        // 2. Start Speech Recognition
        if (this.recognition) {
            try {
                this.recognition.lang = this.lang;
                this.recognition.start();
            } catch (e) {
                console.error("Failed to start speech recognition:", e);
            }
        }
        this.isListening = true;
        this.isMutedForTTS = false;
    }

    /** Push-to-talk with nano: keeps the press's audio, and the browser's words for this press only as a fallback. */
    startPressRecorder(source) {
        const proc = this.audioContext.createScriptProcessor(4096, 1, 1);
        const rec = { proc, chunks: [], rate: this.audioContext.sampleRate };
        proc.onaudioprocess = (e) => rec.chunks.push(new Float32Array(e.inputBuffer.getChannelData(0)));
        source.connect(proc);
        proc.connect(this.audioContext.destination);  // a ScriptProcessor runs only when connected; it outputs silence
        this.pressRecorder = rec;
        this.pressJob = { web: '', interim: '', webDone: !this.recognition, nano: undefined, settled: false };
    }

    /** The held press as 16 kHz mono (averaged down from the mic's rate). */
    stopPressRecorder() {
        const rec = this.pressRecorder;
        this.pressRecorder = null;
        if (!rec) return null;
        try { rec.proc.disconnect(); } catch (e) {}
        const total = rec.chunks.reduce((n, c) => n + c.length, 0);
        const ratio = rec.rate / 16000;
        const out = new Float32Array(Math.floor(total / ratio));
        let i = 0, acc = 0, n = 0, next = ratio, pos = 0;
        for (const c of rec.chunks) {
            for (let k = 0; k < c.length; k++, pos++) {
                acc += c[k]; n++;
                if (pos + 1 >= next && i < out.length) { out[i++] = acc / n; acc = 0; n = 0; next += ratio; }
            }
        }
        return out.subarray(0, i);
    }

    /** Push-to-talk: nano's words when it answers, else the browser's once its recognition has finished. */
    settlePress(job) {
        if (job.settled || job.nano === undefined) return;
        if (job.nano && job.nano.text) {
            job.settled = true;
            this.onTurnStatus(`Heard by nano (${job.nano.source === 'helper' ? 'PC GPU' : 'VM'}, ${job.nano.ms} ms)`);
            this.deliver(job.nano.text, job.pitch, true, job.nano.speaker || job.speaker || null);
        } else if (job.webDone) {
            job.settled = true;
            const text = (job.web || job.interim || '').trim();
            if (text.length > 1) this.deliver(text, job.pitch, true, job.speaker || null);
            else this.onTurnStatus('Push-to-talk: no words came through. Hold while you speak.');
        }
        if (job.settled && this.pressJob === job) this.pressJob = null;
    }

    stopListening() {
        this.isListening = false;
        this.isMutedForTTS = false;
        const job = this.pressJob;
        const pressAudio = this.stopPressRecorder();
        if (job && job.nano === undefined) {
            job.pitch = pressAudio ? estimatePitchOf(pressAudio) : 0.0;
            if (pressAudio && pressAudio.length >= 0.3 * 16000) {
                this.transcribeAudio(pressAudio).then(async (r) => {
                    job.nano = r;
                    if (!r && pressAudio.length >= 0.75 * 16000 && this.voiceFeatures?.speaker_id?.on) {
                        job.speaker = await this.identifySpeakerAudio(pressAudio);
                    }
                    this.settlePress(job);
                });
            } else {
                job.nano = null;
                this.settlePress(job);
            }
        }
        this.stopTurnTaking();
        if (this.recognition) {
            try { this.recognition.stop(); } catch (e) {}
        }
        if (this.micStream) {
            this.micStream.getTracks().forEach(t => t.stop());
            this.micStream = null;
        }
        if (this.animFrameId) {
            cancelAnimationFrame(this.animFrameId);
            this.animFrameId = null;
        }
        if (this.orb) {
            this.orb.setMultiBandAudio(0.0, 0.0, 0.0);
        }
        this.onListeningChange(false);
    }

    trackAudioEnergy() {
        if (!this.analyser || !this.isListening) return;

        const numBins = this.analyser.frequencyBinCount;
        const dataArray = new Uint8Array(numBins);
        let prevSpectrum = new Float32Array(numBins);

        const updateLoop = () => {
            if (!this.isListening || !this.analyser) return;

            this.analyser.getByteFrequencyData(dataArray);

            let sumTotal = 0;
            let weightedSum = 0;
            let bassSum = 0;
            let midSum = 0;
            let trebleSum = 0;
            let fluxSum = 0;
            let diffSum = 0;

            for (let i = 0; i < numBins; i++) {
                const val = dataArray[i];
                sumTotal += val;
                weightedSum += val * i;

                if (i <= 3) {
                    bassSum += val; // Sub-bass & Bass: 0 - 550 Hz
                } else if (i <= 18) {
                    midSum += val;  // Midrange: 550 Hz - 3.1 kHz
                } else if (i <= 55) {
                    trebleSum += val; // High Treble / Transients: 3.1 kHz - 9.5 kHz
                }

                // Spectral flux (change from last frame)
                fluxSum += Math.abs(val - prevSpectrum[i]);
                prevSpectrum[i] = val;

                // Roughness / Dissonance (adjacent bin variance)
                if (i > 0) {
                    diffSum += Math.abs(val - dataArray[i - 1]);
                }
            }

            const rms = Math.min(1.5, (sumTotal / numBins) / 65.0);
            const bass = Math.min(2.0, (bassSum / 4.0) / 65.0);
            const mid = Math.min(2.0, (midSum / 15.0) / 65.0);
            const treble = Math.min(2.0, (trebleSum / 37.0) / 45.0);

            // Psychoacoustic Normalized Indicators (0.0 to 1.0)
            const centroid = sumTotal > 0 ? Math.min(1.0, (weightedSum / (sumTotal * numBins))) : 0.5;
            const flux = Math.min(1.0, (fluxSum / numBins) / 40.0);
            const dissonance = sumTotal > 0 ? Math.min(1.0, (diffSum / sumTotal) * 2.2) : 0.1;
            const bassRatio = sumTotal > 0 ? Math.min(1.0, (bassSum / sumTotal) * 2.0) : 0.3;
            const trebleRatio = sumTotal > 0 ? Math.min(1.0, (trebleSum / sumTotal) * 2.5) : 0.2;

            this.latestPsychoacoustics = {
                rms: parseFloat(rms.toFixed(3)),
                spectral_centroid: parseFloat(centroid.toFixed(3)),
                spectral_flux: parseFloat(flux.toFixed(3)),
                dissonance: parseFloat(dissonance.toFixed(3)),
                bass_ratio: parseFloat(bassRatio.toFixed(3)),
                treble_ratio: parseFloat(trebleRatio.toFixed(3)),
                bass: parseFloat(bass.toFixed(3)),
                mid: parseFloat(mid.toFixed(3)),
                treble: parseFloat(treble.toFixed(3))
            };

            // Feed multi-band energy to orb (60 FPS)
            if (this.orb && (!this.ttsPlayer || !this.ttsPlayer.isPlaying())) {
                this.orb.setMultiBandAudio(bass, mid, treble);
            }

            this.animFrameId = requestAnimationFrame(updateLoop);
        };
        updateLoop();
    }
}
