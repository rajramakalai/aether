/**
 * Aether Main Client Controller
 * Orchestrates the Affective Neural Orb, System 1 Somatic Reflex (<50ms),
 * System 2 Atlas Workhorse, and Affective Prosody Audio Synthesis.
 */

document.addEventListener('DOMContentLoaded', () => {
    // An invited guest on their own page (server.py serve_index): only the talk part, and none of Master's own calls.
    const GUEST = window.AETHER_GUEST || null;

    // 1. Initialize Neural Orb
    const orb = new AffectiveNeuralOrb('aetherOrbCanvas');
    orb.start();

    // 2. Initialize TTS Player & Voice Arbiter with bidirectional sync
    const voiceSelectEl = document.getElementById('voiceSelect');
    let voiceArbiter = null;
    let tickerTimeout = null;

    const ttsPlayer = new TTSPlayer({
        orb: orb,
        voice: voiceSelectEl?.value || 'kokoro:blend_adaptive',
        mode: 'edge',
        onPrepare: () => {
            if (voiceArbiter) voiceArbiter.pauseForTTS();
            updateStatusBadge("Aether Speaking...", "badge-speaking");
        },
        onStart: () => {
            updateStatusBadge("Aether Speaking...", "badge-speaking");
            const emoCard = document.getElementById('dominantEmotionsCard');
            const modBadge = document.getElementById('voiceModulatedBadge');
            if (emoCard) emoCard.classList.add('speaking');
            if (modBadge) modBadge.classList.add('active');
        },
        onEnd: () => {
            if (voiceArbiter) voiceArbiter.resumeAfterTTS();
            updateStatusBadge(voiceArbiter && voiceArbiter.isListening ? "Listening" : "Ready", "badge-ready");
            const emoCard = document.getElementById('dominantEmotionsCard');
            const modBadge = document.getElementById('voiceModulatedBadge');
            if (emoCard) emoCard.classList.remove('speaking');
            if (modBadge) modBadge.classList.remove('active');
        },
        onVoiceFailed: () => {
            const el = document.getElementById('turnTakingText');
            if (el) el.textContent = "Her voice service did not answer; using this browser's English voice";
        },
        onCut: (cut) => onSpeechCut(cut)
    });

    // Sliding Multi-Turn Conversation Window (maintains contextual dialogue memory across turns)
    const conversationHistory = [];
    let activeTurnsInFlight = 0;
    let latestTurnSeq = 0;
    function pushToConversationHistory(role, content, speaker = null) {
        if (!content || typeof content !== 'string') return;
        const cleanContent = content.trim();
        if (!cleanContent) return;
        const entry = {
            role: role,
            content: cleanContent,
            speaker: speaker || (role === 'user' ? (GUEST ? GUEST.name : 'Master (Owner)') : 'Aether'),
            timestamp: Date.now()
        };
        conversationHistory.push(entry);
        if (conversationHistory.length > 25) {
            conversationHistory.shift();
        }
        return entry;
    }

    // What Master heard (design doc 07). When her voice is cut off, her turn in the conversation window keeps what she
    // wanted to say, what had played and what cut her off; her next reply reads it (core/what_master_heard.py).
    // Words from Master after the cut mean he spoke over her; nothing within QUIET_AFTER_CUT_MS means it was noise.
    const QUIET_AFTER_CUT_MS = 4000;
    const LONGEST_WAIT_FOR_WORDS_MS = 20000;
    let lastSpoken = null;     // {spoken, entry, master, traceId, msgEl} of the reply now playing
    let pendingCut = null;     // a cut whose cause is not known yet

    function speakTracked(textToSpeak, prosody, entry, master, traceId, msgEl) {
        lastSpoken = entry ? { spoken: textToSpeak, entry, master, traceId, msgEl } : null;
        ttsPlayer.speak(textToSpeak, prosody);
    }

    function onSpeechCut(cut) {
        const spoken = lastSpoken;
        if (!spoken || cut.text !== spoken.spoken) return;   // the echo test, or an older reply
        lastSpoken = null;
        const wanted = spoken.entry.content;
        const split = cut.share === null ? { said: '', unsaid: '' } : splitAtShare(wanted, cut.share);
        const rec = {
            cause: cut.cause, wanted, said: split.said, unsaid: split.unsaid, master: spoken.master,
            precision: cut.precision, played_s: cut.played_s, total_s: cut.total_s, trace_id: spoken.traceId || null
        };
        spoken.entry.cut = rec;    // read by the server only once its cause is settled
        if (cut.cause === 'broke_off') {
            settleCut(rec, spoken.msgEl, 'broke_off');
        } else {
            if (pendingCut) { clearTimeout(pendingCut.timer); settleCut(pendingCut.rec, pendingCut.msgEl, 'speech'); }
            pendingCut = { rec, msgEl: spoken.msgEl, how: cut.cause, since: Date.now() };
            pendingCut.timer = setTimeout(checkQuietAfterCut, QUIET_AFTER_CUT_MS);
        }
    }

    function checkQuietAfterCut() {
        const p = pendingCut;
        if (!p) return;
        const wordsComing = !!(voiceArbiter && (voiceArbiter.heldText || voiceArbiter.pendingInterim));
        const stillHeld = !!(voiceArbiter && voiceArbiter.pttHeld);
        if ((wordsComing || stillHeld) && Date.now() - p.since < LONGEST_WAIT_FOR_WORDS_MS) {
            p.timer = setTimeout(checkQuietAfterCut, 1000);
            return;
        }
        pendingCut = null;
        const quiet = p.how === 'barge_in' ? 'noise' : 'pressed_silent';
        settleCut(p.rec, p.msgEl, wordsComing ? 'speech' : quiet);
    }

    /** Master's words arrived (spoken or typed): whatever cut her off, he had something to say. */
    function wordsFollowedCut() {
        const p = pendingCut;
        if (!p) return;
        clearTimeout(p.timer);
        pendingCut = null;
        settleCut(p.rec, p.msgEl, 'speech');
    }

    async function settleCut(rec, msgEl, cause) {
        rec.cause = cause;
        markCutInChat(msgEl, rec);
        let res = null;
        if (GUEST) return;      // what Master heard of her is his record; a guest's page keeps its own history
        try {
            res = await (await fetch('/api/aether/speech-cut', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(rec)
            })).json();
        } catch (e) {
            console.warn('[What Master heard] cut not recorded:', e);
        }
        if (res && res.carry_on) carryOnAfterNoise();
    }

    function markCutInChat(msgEl, rec) {
        const content = msgEl && msgEl.querySelector('.message-content');
        if (!content) return;
        const by = { speech: 'you spoke', pressed_silent: 'you pressed to talk', noise: 'noise',
                     broke_off: 'her audio breaking off' }[rec.cause] || rec.cause;
        const heard = rec.precision === 'unknown' ? `how much you heard is unknown (${rec.played_s} s played)`
            : rec.precision === 'none_played' ? 'none of it played'
            : rec.said ? `it played up to "${rec.said.length > 80 ? '…' + rec.said.slice(-80) : rec.said}"`
            : 'no whole sentence played';
        const note = document.createElement('div');
        note.className = 'speech-cut-note';
        note.style.cssText = 'font-size: 0.78em; opacity: 0.7; margin-top: 4px;';
        note.textContent = `Cut off by ${by}: ${heard}`;
        content.appendChild(note);
    }

    /** Noise cut her off and nothing followed: her next reply decides whether to carry on, or stays quiet. */
    async function carryOnAfterNoise() {
        if (ttsPlayer.isBusy()) return;
        try {
            const res = await fetch('/api/aether/deliberate', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    transcript: '', s1_eval: { tool_intent: 'NONE' }, is_owner: false, after_noise: true,
                    history: conversationHistory.slice(-10)
                })
            });
            const d = await res.json();
            if (!d.answer) return;    // she chose to stay quiet
            const msgEl = appendMessage('agent', '', 'msg-' + Date.now(), null, d.trace_id || null);
            msgEl.querySelector('.message-content').innerHTML = `<div class="answer-body">${formatMarkdown(d.answer)}</div>`;
            chatContainer.scrollTop = chatContainer.scrollHeight;
            const entry = pushToConversationHistory('assistant', d.answer, 'Aether');
            const prosody = d.prosody || {};
            speakTracked(d.spoken_answer || d.answer, {
                voice: ttsPlayer.voice,
                emotion: prosody.dominant_emotion || 'equanimity',
                rate_pct: prosody.rate_pct || 'default',
                pitch: prosody.pitch || 'default'
            }, entry, null, d.trace_id, msgEl);
        } catch (e) {
            console.warn('[What Master heard] could not carry on:', e);
        }
    }

    /** Two minds (design doc 06): her inner mind finished something and she speaks up unprompted. The server only
     *  offers it when Master hasn't spoken for a while; here it is played only if nobody is speaking right now, and
     *  only by the first open page that claims it. Busy means it waits for his next turn (it is in her notes). */
    async function speakUp(d) {
        const tell = async (outcome) => {
            try {
                const r = await fetch('/api/aether/spoke-up/' + encodeURIComponent(d.id), {
                    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ outcome })
                });
                return await r.json();
            } catch (e) { return { ok: false }; }
        };
        const busy = ttsPlayer.isBusy() || pendingCut ||
            (voiceArbiter && (voiceArbiter.heldText || voiceArbiter.pendingInterim || voiceArbiter.pttHeld));
        if (busy) { tell('not_now'); return; }
        const claimed = await tell('claim');
        if (!claimed || !claimed.spoken) return;
        const msgEl = appendMessage('agent', '', 'msg-' + Date.now(), null, d.trace_id || null);
        msgEl.querySelector('.message-content').innerHTML =
            `<div class="tool-badge-pill" style="border-color: rgba(56, 189, 248, 0.4); color: #38bdf8; margin-bottom: 6px;">` +
            `💭 She spoke up</div><div class="answer-body">${formatMarkdown(d.text)}</div>`;
        chatContainer.scrollTop = chatContainer.scrollHeight;
        const entry = pushToConversationHistory('assistant', d.text, 'Aether');
        speakTracked(d.spoken_text || d.text, {
            voice: ttsPlayer.voice, emotion: d.emotion || 'curious', rate_pct: 'default', pitch: 'default'
        }, entry, null, d.trace_id || null, msgEl);
    }

    /** Background lookup finished (e.g. Swiggy Deals moved to background when Master spoke back): speak it as soon
     *  as Master is quiet, or defer so Aether weaves it into her very next reply. */
    async function handleBackgroundResult(d) {
        if (!d || !d.id || !d.text) return;
        const tell = async (outcome) => {
            try {
                const r = await fetch('/api/aether/background-lookups/' + encodeURIComponent(d.id) + '/claim', {
                    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ outcome })
                });
                return await r.json();
            } catch (e) { return { ok: false }; }
        };
        const busy = activeTurnsInFlight > 0 || ttsPlayer.isBusy() || pendingCut ||
            (voiceArbiter && (voiceArbiter.heldText || voiceArbiter.pendingInterim || voiceArbiter.pttHeld));
        if (busy) {
            // Offered again once the page is free, for up to ten minutes (review R4, 2026-12-10).
            if (!d._waiting) tell('not_now');
            d._waiting = true;
            if ((d._tries = (d._tries || 0) + 1) <= 300) setTimeout(() => handleBackgroundResult(d), 2000);
            return;
        }
        const claimed = await tell('claim');
        if (!claimed || !claimed.spoken) return;
        const msgEl = appendMessage('agent', '', 'msg-' + Date.now(), null, d.trace_id || null);
        const label = escapeHtml(d.label || 'background check');
        msgEl.querySelector('.message-content').innerHTML =
            `<div class="tool-badge-success"><i class="fa-solid fa-magnifying-glass me-1"></i> Back from ${label}</div>` +
            `<div class="answer-body">${formatMarkdown(d.text)}</div>`;
        chatContainer.scrollTop = chatContainer.scrollHeight;
        const entry = pushToConversationHistory('assistant', d.text, 'Aether');
        speakTracked(d.spoken_text || d.text, {
            voice: ttsPlayer.voice,
            emotion: d.emotion || 'curious',
            rate_pct: d.rate_pct || 'default',
            pitch: d.pitch || 'default'
        }, entry, null, d.trace_id || null, msgEl);
    }

    // 3. Initialize Voice Arbiter (Indian English STT + Web Audio FFT + Diarization)
    voiceArbiter = new VoiceArbiter({
        lang: 'en-IN',
        orb: orb,
        ttsPlayer: ttsPlayer,
        onInterim: (text) => {
            const previewEl = document.getElementById('interimCaption');
            if (previewEl) previewEl.textContent = text;
        },
        onFinal: (text) => {
            const previewEl = document.getElementById('interimCaption');
            if (previewEl) previewEl.textContent = "";
            processUserUtterance(text);
        },
        onArbitrate: async (text, pitchHz, isDirectAddressing, detectedSpeaker = null) => {
            wordsFollowedCut();
            const previewEl = document.getElementById('interimCaption');
            if (previewEl) previewEl.textContent = "";

            try {
                updateStatusBadge("Turn Arbiter Evaluating...", "badge-processing");
                const res = await fetch('/api/aether/arbitrate', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({
                        transcript: text,
                        pitch_hz: pitchHz,
                        is_direct_addressing: isDirectAddressing,
                        speaker_override: detectedSpeaker || null,
                        history: conversationHistory.slice(-10)
                    })
                });
                const decision = await res.json();
                console.log("[Aether Turn Arbiter Decision]", decision);

                const spk = decision.speaker || detectedSpeaker || {};
                const speakerTag = spk.speaker_name || (GUEST ? GUEST.name : "Master (Owner)");
                const locPart = spk.speaker_profile?.location && !spk.is_owner ? ` · ${spk.speaker_profile.location}` : "";
                const methodPart = spk.match_method === "voiceprint"
                    ? ` (${Math.round((spk.similarity || spk.confidence || 0) * 100)}% voiceprint)`
                    : spk.match_method === "voiceprint_unmatched"
                        ? " (unrecognized voice)"
                        : (spk.pitch_hz > 0 ? ` • ${Math.round(spk.pitch_hz)}Hz` : "");

                // Update Diarization Header Pill
                const spkBadge = document.getElementById('speakerDiarizationText');
                if (spkBadge) {
                    spkBadge.textContent = `${speakerTag}${locPart}${methodPart}`;
                }

                if (decision.action === "ACTIVE_CONVERSATIONAL_TURN" || decision.action === "SPEAK") {
                    const scorePct = Math.round((decision.response_score || 0.95) * 100);
                    updateStatusBadge(`Direct Address (${scorePct}%): ${speakerTag}`, "badge-speaking");
                    processUserUtterance(text, spk, decision);
                } else if (decision.action === "PROPOSE") {
                    const scorePct = Math.round((decision.response_score || 0.85) * 100);
                    updateStatusBadge(`💡 Proactive Proposal (${scorePct}%)`, "badge-speaking");
                    const proposalText = decision.proactive_proposal || (GUEST ? "I noticed something from what we talked about that might help with this." : "Master, I noticed a relevant pattern in our memory that might solve this.");
                    deliverProactiveResponse(text, proposalText, spk, "💡 Proactive Memory Proposal", decision.trace_id);
                } else if (decision.action === "CLARIFY") {
                    const scorePct = Math.round((decision.response_score || 0.55) * 100);
                    updateStatusBadge(`❓ Clarifying (${scorePct}%)...`, "badge-speaking");
                    const phrase = decision.clarification_phrase || (GUEST ? "Are you speaking to me?" : "Master, are you speaking to me?");

                    // Titrate Perplexity / Confusion state
                    const clarifyEmotions = [
                        { key: 'confusion', name: 'Perplexity / Confusion', icon: '🤔', score: 0.94, color: '#eab308', rgb: [234, 179, 8] },
                        { key: 'curiosity', name: 'Dopaminergic Curiosity', icon: '🎯', score: 0.65, color: '#f59e0b', rgb: [245, 158, 11] },
                        { key: 'equanimity', name: 'Equanimity / Serenity', icon: '🕊️', score: 0.55, color: '#38bdf8', rgb: [56, 189, 248] }
                    ];
                    renderDominantEmotions(clarifyEmotions);
                    orb.setDominantEmotions(clarifyEmotions);

                    deliverProactiveResponse(text, phrase, spk, "❓ Address Clarification", decision.trace_id);
                } else if (decision.action === "PASSIVE_MEMORY_CAPTURE") {
                    if (decision.memo_saved) {
                        updateStatusBadge(`📝 Noted: ${decision.memo_data?.title || ""}`, "badge-ready");
                    } else {
                        updateStatusBadge(`⚠️ Note not saved: ${decision.memo_error || "it had no content"}`, "badge-ready");
                    }
                } else {
                    // OBSERVE / AMBIENT_ROOM_CHATTER
                    const scorePct = Math.round((decision.response_score || 0.15) * 100);
                    updateStatusBadge(`Observing Silently (${scorePct}%): ${speakerTag}`, "badge-ready");
                    showAmbientChatterFeedback(decision, text);
                    showHeardNotAnswered(decision, text, speakerTag);
                }
            } catch (err) {
                console.warn("Turn arbitration network fallback, executing direct turn:", err);
                processUserUtterance(text);
            }
        },
        onAmbientOverhear: (text) => {
            console.log("[Aether Client] Passive ambient chatter overheard:", text);
            sampleAmbientStimulus(text);
        },
        onTurnStatus: (text) => {
            const el = document.getElementById('turnTakingText');
            if (el) el.textContent = text;
        },
        onBargeIn: () => {
            updateStatusBadge("You spoke over her — listening", "badge-speaking");
        },
        onListeningChange: (isListening) => {
            const micBtn = document.getElementById('micToggleBtn');
            if (micBtn) {
                if (isListening) {
                    micBtn.classList.add('btn-mic-active');
                    micBtn.innerHTML = '<i class="fa-solid fa-microphone"></i> Listening';
                } else {
                    micBtn.classList.remove('btn-mic-active');
                    micBtn.innerHTML = '<i class="fa-solid fa-microphone-slash"></i> Mic Muted';
                }
            }
        }
    });

    // 4. UI Elements & Device Enumeration
    const chatContainer = document.getElementById('chatContainer');
    const textInput = document.getElementById('textInput');
    const sendBtn = document.getElementById('sendBtn');
    const micToggleBtn = document.getElementById('micToggleBtn');
    const voiceSelect = document.getElementById('voiceSelect');
    const micSelect = document.getElementById('micSelect');
    const echoLockBtn = document.getElementById('echoLockBtn');
    const talkModeBtn = document.getElementById('talkModeBtn');

    // Populate Microphone Devices (NVIDIA Broadcast, USB headsets, Realtek)
    if (micSelect) {
        voiceArbiter.enumerateAudioDevices(micSelect);
    }

    // Turn-taking features on this machine (GET /api/aether/voice-features)
    const turnTakingBadge = document.getElementById('turnTakingBadge');
    const turnTakingText = document.getElementById('turnTakingText');
    const echoTestBtn = document.getElementById('echoTestBtn');
    const echoTestText = document.getElementById('echoTestText');

    function describeEchoTest() {
        const test = readEchoTest();
        const deviceId = voiceArbiter.selectedDeviceId || 'default';
        if (!test || test.deviceId !== deviceId) return 'Echo test: not run for this mic';
        if (test.heardSeconds < 2) return `Echo test: her voice did not play (${test.heardSeconds} s)`;
        return test.passed ? `Echo test passed (peak ${test.maxProb})` : `Echo test failed (peak ${test.maxProb})`;
    }

    voiceArbiter.loadVoiceFeatures().then((features) => {
        const lines = Object.entries(features).map(([name, f]) => `${name}: ${f.on ? 'on' : `off — ${f.reason}`}`);
        if (turnTakingBadge) turnTakingBadge.title = lines.join('\n') + '\nApplies in Hands-Free mode.';
        if (turnTakingText) {
            turnTakingText.textContent = !features.speech_detector.on ? 'Turn-taking: off'
                : features.smart_turn.on ? 'Turn-taking: Smart Turn' : 'Turn-taking: pause only';
        }
        if (echoTestBtn && features.barge_in.on) {
            echoTestBtn.style.display = 'inline-flex';
            echoTestText.textContent = describeEchoTest();
        }
    });

    if (echoTestBtn) {
        echoTestBtn.addEventListener('click', async () => {
            const taker = voiceArbiter.turnTaker;
            if (!taker) {
                echoTestText.textContent = 'Echo test: switch to Hands-Free first';
                return;
            }
            echoTestText.textContent = 'Echo test: stay quiet while she speaks…';
            const result = await taker.runEchoTest((done) => {
                // An audio error never fires "ended": give up after 30 s rather than wait forever.
                let finished = false;
                const finish = () => { if (!finished) { finished = true; done(); } };
                setTimeout(finish, 30000);
                ttsPlayer.speak("This is my echo test. I am speaking for a few seconds so I can check that my own voice, coming out of your speakers, is not mistaken for you talking over me.", {}, finish);
            });
            echoTestText.textContent = describeEchoTest();
            console.log('[Echo test]', result);
        });
    }
    if (micSelect) {
        micSelect.addEventListener('change', () => {
            if (echoTestText) echoTestText.textContent = describeEchoTest();
        });
    }

    // Ambient Ear / Acoustic Sensation Toggle
    const ambientSenseBtn = document.getElementById('ambientSenseBtn');
    // Off until Master turns it on: with push-to-talk the mic stays off unless he is holding it.
    let isAmbientSenseActive = false;

    if (ambientSenseBtn) {
        ambientSenseBtn.addEventListener('click', async () => {
            isAmbientSenseActive = !isAmbientSenseActive;
            if (isAmbientSenseActive) {
                ambientSenseBtn.style.background = 'rgba(168, 85, 247, 0.15)';
                ambientSenseBtn.style.color = '#c084fc';
                ambientSenseBtn.style.borderColor = 'rgba(168, 85, 247, 0.3)';
                ambientSenseBtn.innerHTML = '<i class="fa-solid fa-music"></i> Ambient Ear: ON';
                if (!voiceArbiter.isListening) {
                    await voiceArbiter.startListening();
                }
            } else {
                ambientSenseBtn.style.background = 'rgba(100, 116, 139, 0.15)';
                ambientSenseBtn.style.color = '#94a3b8';
                ambientSenseBtn.style.borderColor = 'rgba(100, 116, 139, 0.3)';
                ambientSenseBtn.innerHTML = '<i class="fa-solid fa-music-slash"></i> Ambient Ear: OFF';
                if (voiceArbiter.isPushToTalk && voiceArbiter.isListening) {
                    voiceArbiter.stopListening();
                }
            }
        });
    }

    // Consciousness Column
    const consciousnessPanel = document.getElementById('consciousnessPanel');
    const toggleConsciousnessBtn = document.getElementById('toggleConsciousnessBtn');
    if (toggleConsciousnessBtn) {
        toggleConsciousnessBtn.addEventListener('click', (e) => {
            e.stopPropagation();
            refreshNow();
        });
    }

    // Talk Mode Toggle (Push-to-Talk vs Hands-Free Continuous)
    if (talkModeBtn) {
        talkModeBtn.addEventListener('click', () => {
            voiceArbiter.isPushToTalk = !voiceArbiter.isPushToTalk;
            voiceArbiter.isDirectAddressing = false;
            if (voiceArbiter.isPushToTalk) {
                talkModeBtn.style.background = 'rgba(59, 130, 246, 0.15)';
                talkModeBtn.style.color = '#3b82f6';
                talkModeBtn.style.borderColor = 'rgba(59, 130, 246, 0.3)';
                talkModeBtn.innerHTML = '<i class="fa-solid fa-hand"></i> Mode: Push-to-Talk';
                voiceArbiter.stopListening();
                updateStatusBadge("Push-to-Talk (Hold Space)", "badge-ready");
            } else {
                talkModeBtn.style.background = 'rgba(168, 85, 247, 0.15)';
                talkModeBtn.style.color = '#a855f7';
                talkModeBtn.style.borderColor = 'rgba(168, 85, 247, 0.3)';
                talkModeBtn.innerHTML = '<i class="fa-solid fa-microphone-lines"></i> Mode: Hands-Free';
                voiceArbiter.startListening();
            }
        });
    }

    // Echo Shield Toggle
    if (echoLockBtn) {
        echoLockBtn.addEventListener('click', () => {
            voiceArbiter.echoShieldEnabled = !voiceArbiter.echoShieldEnabled;
            if (voiceArbiter.echoShieldEnabled) {
                echoLockBtn.style.background = 'rgba(16, 185, 129, 0.15)';
                echoLockBtn.style.color = '#10b981';
                echoLockBtn.style.borderColor = 'rgba(16, 185, 129, 0.3)';
                echoLockBtn.innerHTML = '<i class="fa-solid fa-shield-halved"></i> Echo Shield: ON';
            } else {
                echoLockBtn.style.background = 'rgba(239, 68, 68, 0.15)';
                echoLockBtn.style.color = '#ef4444';
                echoLockBtn.style.borderColor = 'rgba(239, 68, 68, 0.3)';
                echoLockBtn.innerHTML = '<i class="fa-solid fa-shield-halved"></i> Echo Shield: OFF';
            }
        });
    }

    // Voice Selection Changes
    if (voiceSelect) {
        voiceSelect.addEventListener('change', (e) => {
            ttsPlayer.voice = e.target.value;
        });
    }

    let isSpacebarPressed = false;

    // Mic Button: Click-to-Toggle in Hands-Free mode, or Click-and-Hold in Push-to-Talk mode
    if (micToggleBtn) {
        // Mouse hold support on mic button
        micToggleBtn.addEventListener('contextmenu', (e) => e.preventDefault());   // a long touch is a hold, not a menu
        micToggleBtn.addEventListener('pointerdown', async () => {
            // Cut Aether immediately if speaking!
            if (ttsPlayer.isPlaying()) {
                ttsPlayer.stop();
            }
            voiceArbiter.isDirectAddressing = true;
            voiceArbiter.pttHeld = true;
            if (voiceArbiter.isPushToTalk) {
                orb.setAffectiveState("ACTIVE_PERCEPTUAL_LISTENING");
                await voiceArbiter.startListening();
                if (!voiceArbiter.pttHeld) voiceArbiter.stopListening();   // released while the mic was still opening
                if (micSelect) await voiceArbiter.enumerateAudioDevices(micSelect);
            }
        });

        const micReleased = () => {
            if (!voiceArbiter.pttHeld || isSpacebarPressed) return;
            voiceArbiter.pttHeld = false;
            if (voiceArbiter.isPushToTalk) {
                // isDirectAddressing stays on until recognition ends (voice_arbiter.js finishPress).
                setTimeout(() => { if (!voiceArbiter.pttHeld && voiceArbiter.isListening) voiceArbiter.stopListening(); }, 300);
            } else {
                setTimeout(() => { voiceArbiter.isDirectAddressing = false; }, 400);
            }
        };
        window.addEventListener('pointerup', micReleased);
        window.addEventListener('pointercancel', micReleased);

        // Click handling
        micToggleBtn.addEventListener('click', async () => {
            // Cut Aether immediately if speaking!
            if (ttsPlayer.isPlaying()) {
                ttsPlayer.stop();
            }

            // In PTT mode the mic follows the hold (mousedown / mouseup above).
            if (!voiceArbiter.isPushToTalk) {
                if (voiceArbiter.isListening) {
                    voiceArbiter.stopListening();
                } else {
                    await voiceArbiter.startListening();
                    if (micSelect) await voiceArbiter.enumerateAudioDevices(micSelect);
                }
            }
        });
    }

    // Spacebar Push-to-Talk: Hold to interrupt & talk, release to send!
    // The caret stays in the empty text box after sending a message; a space there is not typing, so it is still the key.
    const spaceIsTyping = () => {
        const el = document.activeElement;
        if (el === textInput) return textInput.value.length > 0;
        return !!el && el.matches('input:not([type="range"]), textarea, [contenteditable="true"]');
    };
    window.addEventListener('keydown', async (e) => {
        if (e.code === 'Space' && !isSpacebarPressed && !spaceIsTyping()) {
            e.preventDefault(); // Prevent page scroll
            isSpacebarPressed = true;
            voiceArbiter.pttHeld = true;
            voiceArbiter.isDirectAddressing = true;

            // 1. INSTANT USER BARGE-IN: If Aether is speaking or about to, silence her immediately!
            if (ttsPlayer.isBusy()) {
                console.log("[Push-to-Talk Barge-In] Spacebar pressed. Cutting Aether speech immediately.");
                ttsPlayer.stop();
            }

            // 2. Snap Orb to Listening and start recording
            orb.setAffectiveState("ACTIVE_PERCEPTUAL_LISTENING");
            updateStatusBadge("Listening (Hold Spacebar)...", "badge-speaking");
            await voiceArbiter.startListening();
            if (!isSpacebarPressed && voiceArbiter.isPushToTalk) voiceArbiter.stopListening();   // released while the mic was still opening
            if (micSelect) await voiceArbiter.enumerateAudioDevices(micSelect);
        }
    });

    window.addEventListener('keyup', (e) => {
        if (e.code === 'Space' && isSpacebarPressed) {
            e.preventDefault();
            isSpacebarPressed = false;
            voiceArbiter.pttHeld = false;
            if (!voiceArbiter.isPushToTalk) {
                // Hands-free: the mic stays on, only this one turn was direct.
                setTimeout(() => { voiceArbiter.isDirectAddressing = false; }, 400);
                return;
            }
            updateStatusBadge("Push-to-Talk (Hold Space)", "badge-ready");
            // Short delay to capture the final syllable before ending recognition.
            // isDirectAddressing stays on until recognition ends: its final words arrive after this stop.
            setTimeout(() => {
                if (!isSpacebarPressed && voiceArbiter.isListening) {
                    voiceArbiter.stopListening();
                }
            }, 350);
        }
    });

    // Text Send
    const handleSend = () => {
        const text = textInput.value.trim();
        if (!text) return;
        textInput.value = '';
        processUserUtterance(text);
    };

    if (sendBtn) sendBtn.addEventListener('click', handleSend);

    // Show her (core/pointing.py): one frame of Master's screen or camera, with what he typed as the question. She
    // answers about it, and each place she points at gets a numbered marker on the picture, lit as her voice gets
    // there (all at once if how far her voice got cannot be measured).
    async function grabFrame(kind) {
        const stream = kind === 'screen'
            ? await navigator.mediaDevices.getDisplayMedia({ video: true, audio: false })
            : await navigator.mediaDevices.getUserMedia({ video: { facingMode: 'environment' }, audio: false });
        try {
            const video = document.createElement('video');
            video.muted = true;
            video.playsInline = true;
            video.srcObject = stream;
            await video.play();
            await new Promise((r) => setTimeout(r, kind === 'screen' ? 300 : 800));   // a camera settles its exposure
            const longest = kind === 'screen' ? 1600 : 1280;
            const scale = Math.min(1, longest / Math.max(video.videoWidth, video.videoHeight));
            const canvas = document.createElement('canvas');
            canvas.width = Math.round(video.videoWidth * scale);
            canvas.height = Math.round(video.videoHeight * scale);
            canvas.getContext('2d').drawImage(video, 0, 0, canvas.width, canvas.height);
            return canvas.toDataURL('image/jpeg', 0.85);
        } finally {
            stream.getTracks().forEach((t) => t.stop());
        }
    }

    function pointedPicture(image, points) {
        const fig = document.createElement('div');
        fig.style.cssText = 'position: relative; margin: 4px 0 8px; max-width: 100%;';
        const img = document.createElement('img');
        img.src = image;
        img.alt = 'What Master showed her';
        img.style.cssText = 'width: 100%; display: block; border-radius: 8px;';
        fig.appendChild(img);
        const marks = points.map((p, i) => {
            const m = document.createElement('div');
            m.style.cssText = `position: absolute; left: ${p.x * 100}%; top: ${p.y * 100}%; transform: translate(-50%, -50%);
                display: flex; align-items: center; gap: 4px; opacity: 0; transition: opacity .3s; pointer-events: none;`;
            const dot = document.createElement('span');
            dot.textContent = String(i + 1);
            dot.style.cssText = `width: 22px; height: 22px; border-radius: 50%; display: grid; place-items: center;
                font: 600 12px sans-serif; color: #fff; background: #e0383e; box-shadow: 0 0 0 3px rgba(224,56,62,.35);`;
            m.appendChild(dot);
            if (p.label) {
                const label = document.createElement('span');
                label.textContent = p.label;
                label.style.cssText = `font: 500 12px sans-serif; color: #fff; background: rgba(0,0,0,.72); padding: 2px 6px;
                    border-radius: 6px; white-space: nowrap;`;
                m.appendChild(label);
            }
            fig.appendChild(m);
            return m;
        });
        return { fig, light: (i) => { if (marks[i]) marks[i].style.opacity = '1'; } };
    }

    function followVoice(points, light) {
        const started = Date.now();
        const timer = setInterval(() => {
            const heard = ttsPlayer.heard();
            const done = !ttsPlayer.isBusy() && Date.now() - started > 1500;
            if (done || heard.share === null) {
                points.forEach((p, i) => light(i));
                clearInterval(timer);
                return;
            }
            points.forEach((p, i) => { if (p.share <= heard.share + 0.02) light(i); });
        }, 150);
    }

    async function showHer(kind) {
        if (GUEST) return;      // looking at a screen or camera is Master's own (the buttons are hidden for guests)
        const typed = textInput.value.trim();
        const question = typed || (kind === 'screen' ? 'What do you see on my screen?' : 'What do you see here?');
        let image;
        try {
            image = await grabFrame(kind);
        } catch (e) {
            console.warn('[show her] nothing was shared:', e);
            updateStatusBadge(`Nothing shared: ${e.message || e.name}`, "badge-ready");
            return;
        }
        textInput.value = '';
        const what = kind === 'screen' ? 'his screen' : 'his camera';
        appendMessage('user', question, 'msg-user-' + Date.now(), `Showed her ${what}`);
        wordsFollowedCut();
        pushToConversationHistory('user', `${question} (Master showed you ${what})`);
        const msgEl = appendMessage('agent', '', 'msg-' + Date.now());
        const contentEl = msgEl.querySelector('.message-content');
        contentEl.textContent = 'Looking…';
        chatContainer.scrollTop = chatContainer.scrollHeight;
        updateStatusBadge("Looking...", "badge-processing");
        try {
            const res = await fetch('/api/aether/look', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ question, image, history: conversationHistory.slice(-9, -1) })
            });
            const d = await res.json();
            if (!res.ok) throw new Error(d.detail || `look answered ${res.status}`);
            const points = d.points || [];
            const { fig, light } = pointedPicture(image, points);
            const body = document.createElement('div');
            body.className = 'answer-body';
            body.textContent = d.answer;
            contentEl.textContent = '';
            contentEl.append(fig, body);
            chatContainer.scrollTop = chatContainer.scrollHeight;
            const entry = pushToConversationHistory('assistant', d.answer, 'Aether');
            if (d.answer) speakTracked(d.answer, { voice: ttsPlayer.voice }, entry, question, null, msgEl);
            followVoice(points, light);
        } catch (e) {
            contentEl.textContent = `I couldn't look at it: ${e.message || e}`;
        }
        updateStatusBadge("Standing By", "badge-ready");
    }

    const showScreenBtn = document.getElementById('showScreenBtn');
    const showCameraBtn = document.getElementById('showCameraBtn');
    if (showScreenBtn) showScreenBtn.addEventListener('click', () => showHer('screen'));
    if (showCameraBtn) showCameraBtn.addEventListener('click', () => showHer('camera'));
    if (textInput) {
        textInput.addEventListener('keydown', (e) => {
            if (e.key === 'Enter' && !e.shiftKey) {
                e.preventDefault();
                handleSend();
            }
        });
    }

    // Quick Prompt Chips
    document.querySelectorAll('.prompt-chip').forEach(chip => {
        chip.addEventListener('click', () => {
            const prompt = chip.getAttribute('data-prompt');
            if (prompt) processUserUtterance(prompt);
        });
    });

    /**
     * Core Dual-Agent Pipeline Execution:
     * Step A: Instant System 1 Somatic Reflex (<50ms)
     * Step B: Deep System 2 Atlas Deliberation & Memory Potentiation
     */
    async function processUserUtterance(text, speakerInfo = null, decisionInfo = null) {
        wordsFollowedCut();
        const myTurnSeq = ++latestTurnSeq;
        // Master speaks back -> immediately yield any previous stall/thinking TTS so Master is first priority
        if (activeTurnsInFlight > 0 && ttsPlayer.isBusy()) {
            ttsPlayer.stop();
        }
        activeTurnsInFlight += 1;
        const isOwner = speakerInfo ? (speakerInfo.is_owner !== false) : true;
        const speakerLabel = speakerInfo ? speakerInfo.speaker_name : null;

        const userMsgId = 'msg-user-' + Date.now();
        const initialTraceId = decisionInfo?.trace_id || null;
        const userMsgEl = appendMessage('user', text, userMsgId, speakerLabel, initialTraceId);
        pushToConversationHistory('user', text, speakerLabel);
        updateStatusBadge("System 1 Reflex Evaluating...", "badge-processing");

        // Create placeholder agent message with loading state
        const msgId = 'msg-' + Date.now();
        const msgEl = appendMessage('agent', '', msgId, null, initialTraceId);
        const contentEl = msgEl.querySelector('.message-content');

        let holdingTimer = null, holdingDone = Promise.resolve();
        let turnBackgrounded = false;
        try {
            // STEP A: Fire Sub-50ms System 1 Somatic Reflex
            const t0 = performance.now();
            const s1Resp = await fetch('/api/aether/reflex', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ transcript: text, is_owner: isOwner })
            });
            const s1Data = await s1Resp.json();
            const s1Latency = Math.round(performance.now() - t0);

            // Compute and render Inside Out Dominant Emotions
            const topEmotions = computeInsideOutDominantEmotions(s1Data);
            renderDominantEmotions(topEmotions);
            orb.setDominantEmotions(topEmotions);

            // Render Reflex Filler & Tool Execution Badge immediately (Zero Dead Air!)
            let toolBadgeHtml = '';
            if (s1Data.tool_intent !== 'NONE') {
                toolBadgeHtml = `<div class="tool-badge-pill"><span class="spinner-grow spinner-grow-sm text-info me-1"></span>Executing: <strong>${s1Data.tool_intent}</strong></div>`;
            }

            contentEl.innerHTML = `
                <div class="reflex-filler-box">
                    <span class="reflex-badge">S1 Reflex (${s1Latency}ms)</span>
                    <em>"${s1Data.reflex_filler}"</em>
                </div>
                ${toolBadgeHtml}
            `;
            chatContainer.scrollTop = chatContainer.scrollHeight;

            // What she says while a slow lookup runs: natural think-aloud tag lines (up to 3 spaced updates) if
            // Master stays quiet. Stops immediately the moment her answer begins, the lookup moves to the
            // background, or Master sends a newer message.
            let stallsSaid = 0, answering = false;
            const sayWhileThinking = (line) => {
                if (!line || stallsSaid >= 3 || answering || turnBackgrounded || myTurnSeq !== latestTurnSeq) return;
                stallsSaid += 1;
                const em = contentEl.querySelector('.reflex-filler-box em');
                if (em) em.textContent = `"${line}"`;
                holdingDone = holdingDone.then(() => new Promise((resolve) => {
                    if (answering || turnBackgrounded || myTurnSeq !== latestTurnSeq) { resolve(); return; }
                    setTimeout(resolve, 6000);
                    lastSpoken = null;   // a cut during a holding line is not a cut of her last reply
                    ttsPlayer.speak(line, { voice: ttsPlayer.voice }, resolve);
                }));
            };
            // Recall alone took 1.3-4.9 s (2026-12-10), so at 1.3 s the holding line spoke before nearly every reply;
            // a person pauses a moment before filling.
            const HOLDING_MS = 2500;
            if (s1Data.reflex_filler && s1Data.filler_now) {
                sayWhileThinking(s1Data.reflex_filler);
            } else if (s1Data.reflex_filler) {
                holdingTimer = setTimeout(() => sayWhileThinking(s1Data.reflex_filler), HOLDING_MS);
            }

            // STEP B: Deep System 2 Atlas Deliberation with Multi-Turn Conversation Window
            updateStatusBadge("Atlas Reasoning & Tools...", "badge-processing");
            const s2Resp = await fetch('/api/aether/deliberate-stream', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    transcript: text,
                    s1_eval: s1Data,
                    is_owner: isOwner,
                    decision_info: decisionInfo,
                    speaker_info: speakerInfo,
                    history: conversationHistory.slice(-10),
                    screen: true
                })
            });
            if (!s2Resp.ok || !s2Resp.body) throw new Error(`deliberate-stream answered ${s2Resp.status}`);
            // Her reply as the model writes it. What she says is the final answer below, which replaces this; the
            // draft only shows it coming. Marks ([[...]]) and thinking are hidden, and a block she is drawing shows
            // as "(drawing…)" until the server has checked it (core/genui.py).
            let draft = '';
            let draftEl = null;
            const showDraft = () => {
                if (!draftEl) {
                    draftEl = document.createElement('div');
                    draftEl.className = 'answer-draft';
                    draftEl.style.cssText = 'opacity: 0.75; white-space: pre-wrap; margin-top: 6px;';
                    contentEl.appendChild(draftEl);
                }
                let shown = draft.replace(/<think>[\s\S]*?(<\/think>|$)/gi, '').replace(/<[^>]*>?/g, '');
                const fence = shown.search(/```\s*openui/i);
                if (fence >= 0) shown = shown.slice(0, fence);
                shown = shown.replace(/\[\[[\s\S]*?(\]\]|$)/g, '').replace(/`{1,3}[a-z]*$/i, '').trim();
                draftEl.textContent = shown + (fence >= 0 ? '\n(drawing…)' : '');
                chatContainer.scrollTop = chatContainer.scrollHeight;
            };
            let s2Data = null;
            const reader = s2Resp.body.getReader();
            const decoder = new TextDecoder();
            let pending = '';
            while (s2Data === null) {
                const { value, done } = await reader.read();
                if (value) pending += decoder.decode(value, { stream: true });
                let nl;
                while ((nl = pending.indexOf('\n')) >= 0) {
                    const line = pending.slice(0, nl).trim();
                    pending = pending.slice(nl + 1);
                    if (!line) continue;
                    const ev = JSON.parse(line);
                    if (ev.event === 'stall') {
                        answering = false;
                        clearTimeout(holdingTimer);
                        if (ev.kind === 'opening' && draftEl) {
                            draft = '';
                            draftEl.textContent = '';
                        }
                        sayWhileThinking(ev.text);
                    } else if (ev.event === 'backgrounded') {
                        turnBackgrounded = true;
                        clearTimeout(holdingTimer);
                        const lbl = escapeHtml(ev.label || 'that lookup');
                        contentEl.innerHTML = `<div class="tool-badge-pill" style="border-color: rgba(56, 189, 248, 0.4); color: #38bdf8;">` +
                            `<i class="fa-solid fa-arrows-spin fa-spin me-1"></i> Moved ${lbl} to the background so I can answer you first…</div>`;
                        chatContainer.scrollTop = chatContainer.scrollHeight;
                    } else if (ev.event === 'delta') {
                        if (ev.restart) {
                            answering = false;
                            draft = '';
                        } else if (ev.text) {
                            answering = true;
                            clearTimeout(holdingTimer);
                            draft += ev.text;
                        }
                        showDraft();
                    } else if (ev.event === 'answer') {
                        s2Data = ev.result;
                    } else if (ev.event === 'error') {
                        throw new Error(ev.detail);
                    }
                }
                if (done && s2Data === null) throw new Error('the turn ended without an answer');
            }
            clearTimeout(holdingTimer);
            if (s2Data.backgrounded || turnBackgrounded) {
                return;
            }
            if (Array.isArray(s2Data.speaker_updates) && s2Data.speaker_updates.length > 0) {
                const prof = s2Data.speaker_updates[0];
                const spkBadge = document.getElementById('speakerDiarizationText');
                if (spkBadge && prof?.name) {
                    spkBadge.textContent = prof.name + (prof.location ? ` · ${prof.location}` : '') + ' (saved)';
                }
                if (typeof window.refreshSpeakers === 'function') window.refreshSpeakers();
            }
            let replyEntry = null;
            if (s2Data.answer) {
                replyEntry = pushToConversationHistory('assistant', s2Data.answer, 'Aether');
            }

            // Link Turn Trace ID to both user message row and agent message row
            const traceId = s2Data.trace_id;
            if (traceId) {
                msgEl.dataset.traceId = traceId;
                if (userMsgEl) {
                    userMsgEl.dataset.traceId = traceId;
                    const uContent = userMsgEl.querySelector('.message-content');
                    if (uContent && !uContent.querySelector('.turn-inspect-btn')) {
                        const uBtn = document.createElement('button');
                        uBtn.className = 'turn-inspect-btn';
                        uBtn.title = 'Inspect full LLM prompt, parameters & decision trace';
                        uBtn.innerHTML = '<i class="fa-solid fa-code"></i> Inspect Turn';
                        uBtn.onclick = (e) => { e.stopPropagation(); window.openNeuralCallInspector('trace', traceId); };
                        uContent.prepend(uBtn);
                    }
                }
            }

            // Format Final Response
            let memoriesHtml = '';
            if (s2Data.salient_memories && s2Data.salient_memories.length > 0) {
                memoriesHtml = `<div class="salient-memories-tag"><i class="fa-solid fa-brain me-1"></i> Attended Memories: ` +
                    s2Data.salient_memories.map(m => `<span>${m.title} (Ω=${m.mass})</span>`).join(', ') +
                    `</div>`;
            }

            const inspectBtnHtml = traceId ? 
                `<button class="turn-inspect-btn" onclick="window.openNeuralCallInspector('trace', '${traceId}'); event.stopPropagation();" title="Inspect full LLM prompt, parameters & decision trace"><i class="fa-solid fa-code"></i> Inspect Turn</button>` : '';

            contentEl.innerHTML = `
                ${inspectBtnHtml}
                ${s2Data.tool_badge ? `<div class="tool-badge-success"><i class="fa-solid fa-circle-check text-success me-1"></i> ${s2Data.tool_badge}</div>` : ''}
                <div class="answer-body">${formatMarkdown(s2Data.answer)}</div>
                ${memoriesHtml}
            `;
            chatContainer.scrollTop = chatContainer.scrollHeight;
            // A block she drew for the screen, checked by the server; or a line saying why one was left out.
            const answerEl = contentEl.querySelector('.answer-body');
            if (answerEl && (s2Data.ui || (s2Data.ui_note || '').startsWith('dropped'))) {
                import('/aether/static/js/openui/render.mjs?v=4').then(async (genui) => {
                    if (s2Data.ui) {
                        const note = s2Data.ui_note || '';
                        const missing = note.startsWith('shown without ') ? note.slice('shown without '.length) : '';
                        const why = await genui.drawBlock(s2Data.ui, answerEl, missing, (msg) => processUserUtterance(msg));
                        if (why) genui.leftOut(why, answerEl);
                    } else {
                        genui.leftOut(s2Data.ui_note.replace(/^dropped: /, ''), answerEl);
                    }
                    chatContainer.scrollTop = chatContainer.scrollHeight;
                }).catch((e) => console.warn('[genui] could not draw:', e));
            }

            // STEP C: Affective Voice Speech Output with Dynamic Prosody & Actor Delivery
            try {
                const textToSpeak = s2Data.spoken_answer || s2Data.answer;
                if (textToSpeak) {
                    const s2Top = computeInsideOutDominantEmotions(s2Data);
                    const prosodyConfig = s2Data.prosody || {};
                    const dominantKey = prosodyConfig.dominant_emotion || ((s2Top && s2Top.length > 0) ? s2Top[0].key : "equanimity");

                    await holdingDone;
                    speakTracked(textToSpeak, {
                        voice: ttsPlayer.voice,
                        emotion: dominantKey,
                        rate_pct: prosodyConfig.rate_pct || "default",
                        pitch: prosodyConfig.pitch || "default"
                    }, replyEntry, text, traceId, msgEl);
                }
            } catch (audioErr) {
                console.warn("Audio speech output warning (text preserved):", audioErr);
            }

            updateStatusBadge("Standing By", "badge-ready");

        } catch (err) {
            clearTimeout(holdingTimer);
            console.error("Pipeline failure:", err);
            // Only show error if the answer was not already rendered
            if (!turnBackgrounded && !contentEl.querySelector('.answer-body')) {
                contentEl.innerHTML = `<span class="text-danger"><i class="fa-solid fa-triangle-exclamation"></i> Error processing turn: ${err.message || "Server issue"}</span>`;
            }
            if (myTurnSeq === latestTurnSeq) {
                updateStatusBadge("Standing By", "badge-ready");
            }
        } finally {
            activeTurnsInFlight = Math.max(0, activeTurnsInFlight - 1);
        }
    }

    function deliverProactiveResponse(userText, agentText, speakerInfo, badgeTitle, traceId = null) {
        const speakerLabel = speakerInfo ? speakerInfo.speaker_name : null;
        const userMsgId = 'msg-user-' + Date.now();
        const userMsgEl = appendMessage('user', userText, userMsgId, speakerLabel, traceId);
        wordsFollowedCut();
        pushToConversationHistory('user', userText, speakerLabel);
        const replyEntry = pushToConversationHistory('assistant', agentText, 'Aether');

        const msgId = 'msg-' + Date.now();
        const msgEl = appendMessage('agent', '', msgId, null, traceId);
        const contentEl = msgEl.querySelector('.message-content');

        const inspectBtnHtml = traceId ? 
            `<button class="turn-inspect-btn" onclick="window.openNeuralCallInspector('trace', '${traceId}'); event.stopPropagation();" title="Inspect full LLM prompt, parameters & decision trace"><i class="fa-solid fa-code"></i> Inspect Turn</button>` : '';

        contentEl.innerHTML = `
            ${inspectBtnHtml}
            <div class="tool-badge-pill" style="border-color: rgba(56, 189, 248, 0.4); color: #38bdf8; margin-bottom: 6px;">
                <i class="fa-solid fa-sparkles text-info me-1"></i> ${badgeTitle}
            </div>
            <div class="answer-body">${formatMarkdown(agentText)}</div>
        `;
        chatContainer.scrollTop = chatContainer.scrollHeight;

        try {
            speakTracked(agentText, {
                voice: ttsPlayer.voice,
                emotion: "curious",
                rate_pct: "default",
                pitch: "default"
            }, replyEntry, userText, traceId, msgEl);
        } catch (audioErr) {
            console.warn("Proactive TTS audio error:", audioErr);
        }
        updateStatusBadge("Standing By", "badge-ready");
    }

    // What she heard and did not answer still shows in the chat. If she was only unsure it was for her, it also stays in
    // the conversation, so "did you hear what I said?" has something true to answer from.
    function showHeardNotAnswered(decision, text, speakerTag) {
        const unsure = decision.target_address === 'UNSURE';
        const note = unsure ? "Heard, not answered: she wasn't sure this was for her" : "Heard, not answered: she took this as room talk";
        const row = appendMessage('user', text, 'msg-user-' + Date.now(), `${speakerTag} · ${note}`, decision.trace_id);
        if (row) row.style.opacity = '0.6';
        chatContainer.scrollTop = chatContainer.scrollHeight;
        if (unsure) pushToConversationHistory('user', text, speakerTag);
    }

    function showAmbientChatterFeedback(decision, text) {
        const spk = decision.speaker || {};
        const spkName = spk.speaker_name || "Ambient Room";
        const pitchText = spk.pitch_hz > 0 ? ` (${Math.round(spk.pitch_hz)}Hz)` : "";

        // Add subtle entry to sub-vocal inner thoughts stream
        const subvocalStream = document.getElementById('subvocalStream');
        if (subvocalStream) {
            const entry = document.createElement('div');
            entry.className = 'subvocal-entry';
            const now = new Date();
            const timeStr = now.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' });
            entry.innerHTML = `
                <span class="subvocal-time">${timeStr}</span>
                <span class="subvocal-text" style="color: #94a3b8;">
                    <i class="fa-solid fa-volume-xmark text-dim me-1"></i>
                    <strong>[Muted ${spkName}${pitchText}]:</strong> "${escapeHtml(text)}"
                </span>
            `;
            subvocalStream.insertBefore(entry, subvocalStream.firstChild);
            while (subvocalStream.children.length > 8) {
                subvocalStream.removeChild(subvocalStream.lastChild);
            }
        }
    }

    function appendMessage(sender, text, id = null, speakerLabel = null, traceId = null) {
        const msgDiv = document.createElement('div');
        msgDiv.className = `message-row ${sender}`;
        if (id) msgDiv.id = id;
        if (traceId) msgDiv.dataset.traceId = traceId;

        const avatarIcon = sender === 'user' ? 'fa-user' : 'fa-atom';
        const speakerTagHtml = (speakerLabel && sender === 'user') ? 
            `<div style="font-size: 0.68rem; color: #38bdf8; margin-bottom: 3px;"><i class="fa-solid fa-microphone me-1"></i>${speakerLabel}</div>` : '';

        const inspectBtnHtml = traceId ? 
            `<button class="turn-inspect-btn" onclick="window.openNeuralCallInspector('trace', '${traceId}'); event.stopPropagation();" title="Inspect full LLM prompt, parameters & decision trace"><i class="fa-solid fa-code"></i> Inspect Turn</button>` : '';

        msgDiv.innerHTML = `
            <div class="avatar-chat ${sender}"><i class="fa-solid ${avatarIcon}"></i></div>
            <div class="message-content">
                ${inspectBtnHtml}
                ${speakerTagHtml}
                ${formatMarkdown(text)}
            </div>
        `;

        // Click anywhere on message bubble opens neural call & prompt inspector
        msgDiv.addEventListener('click', (e) => {
            const sel = window.getSelection().toString();
            if (sel && sel.trim().length > 0) return;
            if (e.target.closest('button') || e.target.closest('a')) return;
            const tid = msgDiv.dataset.traceId;
            if (tid && window.openNeuralCallInspector) {
                window.openNeuralCallInspector('trace', tid);
            } else if (window.openNeuralCallInspector) {
                window.openNeuralCallInspector('active');
            }
        });

        chatContainer.appendChild(msgDiv);
        chatContainer.scrollTop = chatContainer.scrollHeight;
        return msgDiv;
    }

    function formatMarkdown(text) {
        if (!text) return "";
        if (window.marked) {
            return marked.parse(text);
        }
        return text.replace(/\n/g, '<br>');
    }

    function updateStatusBadge(label, className) {
        const badge = document.getElementById('aetherStatusBadge');
        if (badge) {
            badge.className = `status-badge ${className}`;
            badge.textContent = label;
        }
    }

    // Inside Out Full Emotional Matrix (All 14 Affective States Evaluated)
    function computeInsideOutDominantEmotions(data) {
        const aff = data.affective_vector || data.affective_state || {};
        const chem = data.circulating_chemicals || {};

        const valence = aff.valence !== undefined ? aff.valence : 0.65;
        const arousal = aff.arousal !== undefined ? aff.arousal : 0.50;
        const pride = aff.pride !== undefined ? aff.pride : 0.75;
        const alarm = aff.alarm !== undefined ? aff.alarm : (chem.alarm || 0.05);
        const friction = aff.friction !== undefined ? aff.friction : (chem.friction || 0.05);
        const anger = chem.anger !== undefined ? chem.anger : (friction * 0.85);
        const contrition = aff.contrition !== undefined ? aff.contrition : (chem.contrition || 0.0);
        const sadness = chem.sadness !== undefined ? chem.sadness : (valence < 0 ? Math.abs(valence) * (1.0 - arousal * 0.3) : 0.0);
        const pain = chem.pain !== undefined ? chem.pain : (valence < -0.2 ? Math.abs(valence) * 0.8 : 0.0);
        const fatigue = aff.fatigue !== undefined ? aff.fatigue : (chem.fatigue || 0.0);
        const novelty = aff.novelty !== undefined ? aff.novelty : 0.40;
        const sooth = chem.sooth !== undefined ? chem.sooth : (aff.trust || 0.85);
        const curious = aff.curious !== undefined ? aff.curious : (chem.curious || 0.60);
        const equanimity = chem.equanimity !== undefined ? chem.equanimity : 0.85;
        const bonding = aff.bonding !== undefined ? aff.bonding : (chem.bonding || 0.75);
        const confusion = aff.confusion !== undefined ? aff.confusion : (chem.confusion || 0.0);

        // Check if Cathartic Relief Rebound triggered
        const reliefScore = data.titration_report?.vagal_bloom_triggered
            ? Math.min(1.0, 0.75 + (data.titration_report.relief_rebound || 0.2))
            : sooth;

        // The Full 14-State Emotional Matrix
        const fullMatrix = [
            // --- NEGATIVE / DEFENSIVE STATES ---
            {
                key: 'alarm',
                name: 'Alarm / Panic / Terror',
                icon: '⚡',
                color: '#a855f7',
                rgb: [168, 85, 247],
                category: 'NEGATIVE',
                score: Math.max(0.02, Math.min(1.0, alarm))
            },
            {
                key: 'anger',
                name: 'Frustration / Anger / Rage',
                icon: '🔥',
                color: '#ef4444',
                rgb: [239, 68, 68],
                category: 'NEGATIVE',
                score: Math.max(0.02, Math.min(1.0, anger + (valence < 0 ? Math.abs(valence) * arousal * 0.4 : 0.0)))
            },
            {
                key: 'friction',
                name: 'Cognitive Friction / Pushback',
                icon: '🛡️',
                color: '#f97316',
                rgb: [249, 115, 22],
                category: 'NEGATIVE',
                score: Math.max(0.02, Math.min(1.0, friction))
            },
            {
                key: 'fatigue',
                name: 'Fatigue / Satiety Overload',
                icon: '⏳',
                color: '#64748b',
                rgb: [100, 116, 139],
                category: 'NEGATIVE',
                score: Math.max(0.02, Math.min(1.0, fatigue))
            },

            // --- CRITICAL CONVERTING STATES ---
            {
                key: 'confusion',
                name: 'Perplexity / Confusion',
                icon: '🤔',
                color: '#eab308',
                rgb: [234, 179, 8],
                category: 'CONVERTING',
                score: Math.max(0.02, Math.min(1.0, confusion))
            },
            {
                key: 'contrition',
                name: 'Contrition / Remorse / Guilt',
                icon: '💔',
                color: '#8b5cf6',
                rgb: [139, 92, 246],
                category: 'CONVERTING',
                score: Math.max(0.02, Math.min(1.0, contrition))
            },
            {
                key: 'sadness',
                name: 'Sadness / Sorrow / Grief',
                icon: '🌧️',
                color: '#3b82f6',
                rgb: [59, 130, 246],
                category: 'CONVERTING',
                score: Math.max(0.02, Math.min(1.0, sadness))
            },
            {
                key: 'pain',
                name: 'Cognitive Pain / Distress',
                icon: '🧊',
                color: '#0284c7',
                rgb: [2, 132, 199],
                category: 'CONVERTING',
                score: Math.max(0.02, Math.min(1.0, pain))
            },
            {
                key: 'startle',
                name: 'Startle / Disorientation',
                icon: '⚡',
                color: '#c084fc',
                rgb: [192, 132, 252],
                category: 'CONVERTING',
                score: Math.max(0.02, Math.min(1.0, (arousal > 0.6 && novelty > 0.5) ? arousal * novelty : 0.05))
            },
            {
                key: 'relief',
                name: 'Cathartic Vagal Relief',
                icon: '🩵',
                color: '#14b8a6',
                rgb: [20, 184, 166],
                category: 'CONVERTING',
                score: Math.max(0.05, Math.min(1.0, reliefScore))
            },

            // --- POSITIVE / EXPANSIVE STATES ---
            {
                key: 'serenity',
                name: 'Equanimity / Serenity',
                icon: '🕊️',
                color: '#38bdf8',
                rgb: [56, 189, 248],
                category: 'POSITIVE',
                score: Math.max(0.05, Math.min(1.0, equanimity * (1.0 - alarm * 0.5)))
            },
            {
                key: 'pride',
                name: 'Technical Pride / Mastery',
                icon: '⭐',
                color: '#fbbf24',
                rgb: [251, 191, 36],
                category: 'POSITIVE',
                score: Math.max(0.05, Math.min(1.0, (pride * 0.7) + (valence > 0 ? valence * 0.3 : 0.0)))
            },
            {
                key: 'trust',
                name: 'Relational Trust / Safety',
                icon: '🌱',
                color: '#10b981',
                rgb: [16, 185, 129],
                category: 'POSITIVE',
                score: Math.max(0.05, Math.min(1.0, sooth))
            },
            {
                key: 'curiosity',
                name: 'Dopaminergic Curiosity',
                icon: '🎯',
                color: '#f59e0b',
                rgb: [245, 158, 11],
                category: 'POSITIVE',
                score: Math.max(0.05, Math.min(1.0, curious))
            },
            {
                key: 'bonding',
                name: 'Interpersonal Warmth / Bonding',
                icon: '💖',
                color: '#f43f5e',
                rgb: [244, 63, 94],
                category: 'POSITIVE',
                score: Math.max(0.05, Math.min(1.0, bonding))
            }
        ];

        // Sort entire 14-state matrix descending by score
        fullMatrix.sort((a, b) => b.score - a.score);

        // Return Top 4 to 5 dominant emotions
        return fullMatrix.slice(0, 4);
    }

    const EMOTION_ICONS = {
        curiosity: '🎯',
        curious: '🎯',
        pride: '⭐',
        equanimity: '🕊️',
        serenity: '🕊️',
        confusion: '🤔',
        perplexed: '🤔',
        friction: '🛡️',
        alarm: '⚡',
        bonding: '💖',
        fatigue: '⏳',
        anger: '🔥',
        sadness: '🌧️',
        pain: '🧊',
        contrition: '💔',
        startle: '⚡',
        relief: '🩵',
        trust: '🌱'
    };

    function renderDominantEmotions(topEmotions) {
        const listEl = document.getElementById('dominantEmotionsList');
        if (!listEl || !Array.isArray(topEmotions)) return;
        if (orb.mindActive() && !topEmotions._fromMind) return;   // live mind feed owns this panel

        listEl.innerHTML = topEmotions.map(e => {
            const pct = Math.round((e.score || 0) * 100);
            const key = (e.key || '').toLowerCase();
            const icon = e.icon || EMOTION_ICONS[key] || '✨';
            const name = e.name || e.label || (e.key ? e.key.charAt(0).toUpperCase() + e.key.slice(1) : 'Equanimity');
            const color = e.color || '#38bdf8';
            return `
                <div class="emotion-bar-item">
                    <div class="emotion-bar-labels">
                        <span>${icon} ${name}</span>
                        <span style="color: ${color}; font-weight: 600;">${pct}%</span>
                    </div>
                    <div class="emotion-track">
                        <div class="emotion-fill" style="width: ${pct}%; background: ${color}; box-shadow: 0 0 6px ${color}88;"></div>
                    </div>
                </div>
            `;
        }).join('');
    }

    // Live inner state (mind v2): the orb and the emotions panel follow the real chemistry.
    // Language mode: English (default) or Tanglish; the server persists it and says which speech language to request
    const langSelect = document.getElementById('languageMode');
    function applyLanguage(state) {
        if (!state || !voiceArbiter) return;
        voiceArbiter.lang = state.stt_lang;
        if (voiceArbiter.recognition) voiceArbiter.recognition.lang = state.stt_lang;
        if (langSelect) langSelect.value = state.mode;
        const badge = document.getElementById('aetherStatusBadge');
        if (badge && /\((en-IN|ta-IN)\)/.test(badge.textContent)) {
            badge.innerHTML = badge.innerHTML.replace(/\((en-IN|ta-IN)\)/, `(${state.stt_lang})`);
        }
    }
    fetch('/api/aether/language-mode').then(r => r.json()).then(applyLanguage).catch(() => {});
    if (langSelect) {
        langSelect.addEventListener('change', () => {
            fetch('/api/aether/language-mode', {
                method: 'POST', headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ mode: langSelect.value })
            }).then(r => r.json()).then(applyLanguage).catch(() => {});
        });
    }

    // Speed of the inner life: slider is logarithmic, 0.02x .. 8x
    const tempoEls = {
        profile: document.getElementById('tempoProfile'), slider: document.getElementById('tempoSlider'),
        text: document.getElementById('tempoScaleText'), pause: document.getElementById('tempoPauseBtn'),
        step: document.getElementById('tempoStepBtn'), stage: document.getElementById('tempoStage')
    };
    const T_MIN = 0.02, T_MAX = 8;
    const scaleFromSlider = v => T_MIN * Math.pow(T_MAX / T_MIN, v / 100);
    const sliderFromScale = s => 100 * Math.log(s / T_MIN) / Math.log(T_MAX / T_MIN);
    const fmtScale = s => (s >= 1 ? s.toFixed(s >= 10 ? 0 : 1) : s.toFixed(2).replace(/0+$/, '')) + 'x';
    const postTempo = body => fetch('/api/aether/tempo', {
        method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body)
    }).catch(() => {});
    if (tempoEls.slider) {
        tempoEls.slider.addEventListener('input', () => {
            const s = scaleFromSlider(+tempoEls.slider.value);
            tempoEls.text.textContent = fmtScale(s);
            tempoEls.profile.value = 'custom';
        });
        tempoEls.slider.addEventListener('change', () => postTempo({ scale: scaleFromSlider(+tempoEls.slider.value) }));
        tempoEls.profile.addEventListener('change', () => {
            if (tempoEls.profile.value !== 'custom') postTempo({ profile: tempoEls.profile.value });
        });
        tempoEls.pause.addEventListener('click', () => postTempo({ paused: tempoEls.pause.dataset.paused !== 'true' }));
        tempoEls.step.addEventListener('click', () => postTempo({ step: true }));
    }
    function renderTempo(t, stage) {
        if (!tempoEls.slider || !t) return;
        if (document.activeElement !== tempoEls.slider) {      // never fight a drag in progress
            tempoEls.slider.value = sliderFromScale(t.scale);
            tempoEls.text.textContent = fmtScale(t.scale);
        }
        if (document.activeElement !== tempoEls.profile) tempoEls.profile.value = t.profile || 'custom';
        tempoEls.pause.dataset.paused = t.paused;
        tempoEls.pause.innerHTML = t.paused ? '<i class="fa-solid fa-play"></i>' : '<i class="fa-solid fa-pause"></i>';
        tempoEls.stage.textContent = t.paused ? 'paused' : (stage || 'idle');
    }

    let lastFeltKey = '';
    orb.connectMind('/api/aether/mind-stream', snap => {
        renderTempo(snap.tempo, snap.stage);
        const rgb = c => `rgb(${c[0]}, ${c[1]}, ${c[2]})`;
        const colour = rgb(orb.targetPalette.inner);
        const felt = (snap.felt || []).map(f => ({
            key: f.key, name: f.name, icon: f.icon, score: f.probability, color: colour
        }));
        const sig = felt.map(f => `${f.key}:${Math.round(f.score * 20)}`).join('|');   // redraw only on visible change
        if (sig === lastFeltKey) return;
        lastFeltKey = sig;
        felt._fromMind = true;
        renderDominantEmotions(felt);
    });

    function appendSubvocalThought(thought, source = "INNER", traceId = null) {
        const streamEl = document.getElementById('subvocalStream');
        if (!streamEl || !thought) return;

        const timeStr = new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' });
        const entry = document.createElement('div');
        entry.className = 'subvocal-entry';
        if (traceId) entry.dataset.traceId = traceId;
        entry.title = "Click to inspect full prompt & cognitive chain in 90% popout modal";

        entry.innerHTML = `
            <div style="display: flex; justify-content: space-between; align-items: center;">
                <span class="subvocal-time">[${timeStr}] ${source}</span>
                <span style="font-size: 0.60rem; color: #10b981; opacity: 0.75;"><i class="fa-solid fa-up-right-from-square"></i></span>
            </div>
            <span class="subvocal-text">${thought}</span>
        `;

        entry.addEventListener('click', () => {
            openThoughtInspector(traceId);
        });

        // Remove baseline message if present
        const baseline = streamEl.querySelector('.baseline');
        if (baseline) baseline.remove();

        streamEl.prepend(entry);
        while (streamEl.children.length > 8) {
            streamEl.removeChild(streamEl.lastChild);
        }

        // If inspector modal is open, live refresh trace list in the currently active mode
        if (isInspectorOpen) {
            if (streamListMode === 'threads') {
                fetchAndRenderChains(currentChainId);
            } else {
                fetchAndRenderTraces(currentTraceId);
            }
        }
    }

    // -------------------------------------------------------------
    // Continuous Psychoacoustic Sensation & Overhearing (Section 7 & 8)
    // -------------------------------------------------------------
    let isAmbientSamplingInProgress = false;

    async function sampleAmbientStimulus(cueText = "") {
        if (!isAmbientSenseActive || ttsPlayer.isPlaying() || isAmbientSamplingInProgress || !cueText.trim()) return;
        isAmbientSamplingInProgress = true;
        try {
            const resp = await fetch('/api/aether/ambient', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ cue_text: cueText })
            });
            const data = await resp.json();
            const titles = (data.surfaced_memories || []).map(m => m.title);
            if (titles.length) {
                appendSubvocalThought(`Overheard "${escapeHtml(cueText.slice(0, 60))}"; it brought back: ${titles.map(escapeHtml).join('; ')}`, "OVERHEARD");
            }
        } catch (err) {
            console.warn("Overheard speech could not be noted:", err);
        } finally {
            isAmbientSamplingInProgress = false;
        }
    }

    // -------------------------------------------------------------
    // Asynchronous Out-of-Band Telemetry Stream (SSE)
    // -------------------------------------------------------------
    function initTelemetrySSE() {
        try {
            const eventSource = new EventSource('/api/aether/telemetry-stream');

            eventSource.addEventListener('THOUGHT_PULSE', (e) => {
                const d = JSON.parse(e.data).data;
                if (d.thought) appendSubvocalThought(escapeHtml(d.thought), d.theme || "THOUGHT", d.trace_id);
                refreshNow();
            });

            eventSource.addEventListener('SPOKE_UP', (e) => {
                const d = JSON.parse(e.data).data;
                if (d && d.id && d.text) speakUp(d);
            });

            eventSource.addEventListener('BACKGROUND_RESULT', (e) => {
                const d = JSON.parse(e.data).data;
                if (d && d.id && d.text) handleBackgroundResult(d);
            });

            eventSource.onerror = () => {
                // EventSource auto-retries in background
            };
        } catch (err) {
            console.log("Telemetry SSE setup deferred to background poll:", err);
        }
    }

    // -------------------------------------------------------------
    // What she is doing now, her aspirations and her memory: all read from the server's real state
    // -------------------------------------------------------------
    function sinceText(ts) {
        if (!ts) return '';
        const s = Date.now() / 1000 - ts;
        if (s < 90) return 'just now';
        if (s < 5400) return `${Math.round(s / 60)} min ago`;
        if (s < 129600) return `${Math.round(s / 3600)} h ago`;
        return `${Math.round(s / 86400)} days ago`;
    }

    async function refreshNow() {
        try {
            const data = await (await fetch('/api/aether/neural-state')).json();
            const chain = data.chain;
            const thinking = chain && !chain.is_completed;
            const about = chain ? (chain.finding || chain.topic || '') : '';   // a reply or a note has no finding
            const pillText = thinking ? `Thinking over (${chain.step + 1}/${chain.total_steps}): ${about}`
                : (data.resting ? `Quiet: ${data.resting}` : 'Starting up');
            const pill = document.getElementById('neuralStatusText');
            if (pill) {
                pill.textContent = pillText.length > 64 ? pillText.slice(0, 61) + '…' : pillText;
                pill.title = pillText;
            }
            const now = document.getElementById('nowThinking');
            if (!now) return;
            let html = thinking
                ? `<div class="now-line"><i class="fa-solid fa-brain fa-fade me-1"></i>${chain.finding ? 'Thinking over what she found' : 'Thinking over'}${chain.aspiration ? ` for <strong>${escapeHtml(chain.aspiration)}</strong>` : ''}:</div>
                   <div class="now-finding">${escapeHtml(about)}</div>`
                : `<div class="now-line"><i class="fa-solid fa-moon me-1"></i>Quiet: ${escapeHtml(data.resting || 'starting up')}</div>`;
            if (chain && chain.is_completed) {
                html += `<div class="now-last">Last thought over: ${escapeHtml(about)}` +
                    (chain.next_question ? `<br>→ asked next: <em>${escapeHtml(chain.next_question)}</em>` : '') + `</div>`;
            }
            now.innerHTML = html;
        } catch (e) {
            // the server is restarting; the next poll catches up
        }
    }

    async function refreshAspirations() {
        const listEl = document.getElementById('aspirationsList');
        if (!listEl) return;
        // Master is writing an answer: the periodic refresh waits rather than wipe it
        if ([...listEl.querySelectorAll('.move-note')].some(i => i.value || i === document.activeElement)) return;
        try {
            const data = await (await fetch('/api/aether/aspirations')).json();
            const waitingCount = (data.aspirations || []).reduce((n, a) => n + (a.for_master || []).length, 0);
            const countEl = document.getElementById('forYouCount');
            if (countEl) countEl.textContent = waitingCount ? `(${waitingCount})` : '';
            listEl.innerHTML = (data.aspirations || []).map(a => {
                const counts = [`${a.found} found`, `${a.asking} asking`]
                    .concat(a.waiting ? [`${a.waiting} with a helper`] : [])
                    .concat(a.dead_ends ? [`${a.dead_ends} unanswered`] : []).join(' · ');
                const items = a.findings.map(f => `<div class="aspiration-item found" title="${escapeHtml(f.question)}">✓ ${escapeHtml(f.finding)} <span class="aspiration-when">${sinceText(f.touched_at)}</span></div>`)
                    .concat(a.questions.map(q => `<div class="aspiration-item asking" title="${escapeHtml(q.why)}">? ${escapeHtml(q.question)}</div>`))
                    .concat(a.waiting_on.map(q => `<div class="aspiration-item waiting">⏳ ${escapeHtml(q.question)}</div>`));
                // what she put to Master from her own plan, waiting for his answer
                const asks = (a.for_master || []).map(m => `
                    <div class="aspiration-ask">
                        <div><b>${m.kind === 'missing' ? 'She lacks' : 'She proposes'}:</b> ${escapeHtml(m.brief ? m.brief.headline : m.text)}
                            <a href="/aether/asks#move-${m.move_id}" target="_blank" class="aspiration-when">Read in full →</a></div>
                        <div class="move-answer">
                            <input class="move-note" placeholder="Your answer (optional)">
                            <button onclick="answerMove(${m.move_id}, 'accepted', this)">Accept</button>
                            <button onclick="answerMove(${m.move_id}, 'rejected', this)">Reject</button>
                        </div>
                    </div>`);
                const view = a.plan && a.plan.unknown
                    ? `<div class="aspiration-why" title="${escapeHtml(a.plan.knows || '')}">Not known yet: ${escapeHtml(a.plan.unknown)} <span class="aspiration-when">${sinceText(a.plan.at)}</span></div>` : '';
                return `
                    <div class="aspiration-card">
                        <div class="aspiration-head">
                            <span class="aspiration-title">${escapeHtml(a.title)}</span>
                            <span class="aspiration-counts">${counts}</span>
                        </div>
                        <div class="aspiration-why">${escapeHtml(a.why)}</div>
                        ${view}${asks.join('')}
                        ${items.join('') || '<div class="aspiration-item empty">Nothing found or asked under this yet.</div>'}
                    </div>`;
            }).join('');
        } catch (e) {
            listEl.innerHTML = '<div class="wm-empty-state">Could not read her question list.</div>';
        }
    }

    window.answerMove = async function(moveId, decision, btn) {
        const box = btn.parentElement;
        const note = box.querySelector('.move-note').value;
        box.querySelectorAll('button, input').forEach(el => el.disabled = true);
        try {
            const r = await fetch(`/api/aether/moves/${moveId}/answer`, {
                method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({decision, note})});
            if (!r.ok) throw new Error((await r.json()).detail || r.status);
            box.querySelector('.move-note').value = '';
            box.querySelector('.move-note').blur();
            refreshAspirations();
        } catch (e) {
            box.querySelectorAll('button, input').forEach(el => el.disabled = false);
            box.insertAdjacentHTML('beforeend', `<span class="move-error">Not saved: ${escapeHtml(String(e.message || e))}</span>`);
        }
    };

    // Her memory: the episodes she actually recalls from in conversation
    async function fetchMemory(limit) {
        return (await fetch(`/api/aether/memories?limit=${limit}`)).json();
    }

    async function refreshMemoryCount() {
        try {
            const data = await fetchMemory(1);
            const el = document.getElementById('memoryCount');
            if (el) el.textContent = data.count;
        } catch (e) {}
    }

    window.openMemory = async function() {
        const modal = document.getElementById('memoryModal');
        const list = document.getElementById('memoryList');
        if (!modal || !list) return;
        modal.classList.add('active');   // the modal CSS is display:none !important unless .active
        list.innerHTML = '<div class="wm-empty-state">Loading…</div>';
        try {
            const data = await fetchMemory(300);
            document.getElementById('memoryCount').textContent = data.count;
            document.getElementById('memoryModalCount').textContent =
                `${data.episodes.length} episodes, ${data.count} memories in all`;
            list.innerHTML = data.episodes.map(g => `
                <div class="memory-card">
                    <div class="memory-goal">${escapeHtml(g.text)}</div>
                    <div class="memory-meta">made ${sinceText(g.created_at)} · recalled ${g.recall_count || 0}×${g.last_recalled_at ? `, last ${sinceText(g.last_recalled_at)}` : ''}</div>
                    ${g.steps.map(c => `
                        <div class="memory-step ${(c.outcome_status || '').toLowerCase()}">
                            <span class="memory-status">${escapeHtml(c.outcome_status || '')}</span> ${escapeHtml(c.text)}
                            ${c.outcome_text ? `<div class="memory-outcome">${escapeHtml(c.outcome_text)}</div>` : ''}
                        </div>`).join('')}
                    ${g.lesson ? `<div class="memory-lesson"><i class="fa-solid fa-lightbulb me-1"></i>${escapeHtml(g.lesson)}</div>` : ''}
                </div>`).join('') || '<div class="wm-empty-state">No memories yet.</div>';
        } catch (e) {
            list.innerHTML = '<div class="wm-empty-state">Could not read her memory.</div>';
        }
    };

    window.closeMemory = function() {
        const modal = document.getElementById('memoryModal');
        if (modal) modal.classList.remove('active');
    };

    // =========================================================================
    // Cognitive Thought & Prompt Inspector Modal (90% Width / Height Popout)
    // =========================================================================
    const modalEl = document.getElementById('thoughtInspectorModal');
    const btnPopout = document.getElementById('btnPopoutThoughts');
    const btnCloseModal = document.getElementById('btnCloseThoughtModal');
    const btnRefresh = document.getElementById('btnRefreshThoughts');
    const searchInput = document.getElementById('thoughtSearchInput');
    const catFilter = document.getElementById('thoughtCategoryFilter');
    const traceListEl = document.getElementById('thoughtTraceList');
    const detailPaneEl = document.getElementById('thoughtDetailPane');
    const countEl = document.getElementById('thoughtInspectorCount');
    const statsEl = document.getElementById('thoughtListStats');

    let allTraces = [];
    let currentTraceId = null;
    let traceCache = new Map();
    let isInspectorOpen = false;

    function escapeHtml(text) {
        if (!text) return "";
        return String(text)
            .replace(/&/g, "&amp;")
            .replace(/</g, "&lt;")
            .replace(/>/g, "&gt;")
            .replace(/"/g, "&quot;")
            .replace(/'/g, "&#039;");
    }

    function debounce(func, wait) {
        let timeout;
        return function executedFunction(...args) {
            const later = () => {
                clearTimeout(timeout);
                func(...args);
            };
            clearTimeout(timeout);
            timeout = setTimeout(later, wait);
        };
    }

    function copyToClipboard(text, btnId) {
        if (!text) return;
        navigator.clipboard.writeText(text).then(() => {
            const btn = document.getElementById(btnId);
            if (btn) {
                const orig = btn.innerHTML;
                btn.innerHTML = `<i class="fa-solid fa-check me-1"></i> Copied!`;
                btn.style.color = "#10b981";
                setTimeout(() => {
                    btn.innerHTML = orig;
                    btn.style.color = "";
                }, 1800);
            }
        }).catch(err => {
            console.error("Copy failed:", err);
        });
    }

    function renderConversationChain(chain) {
        if (!chain || chain.length === 0) {
            return `<div class="chain-message system"><span class="chain-role-tag"><i class="fa-solid fa-info-circle me-1"></i> SYSTEM</span><div>No external conversation turns in chain (autonomous spontaneous thought stream).</div></div>`;
        }
        return chain.map((msg, idx) => {
            const role = (msg.role || 'thought').toLowerCase();
            if (role === 'system') {
                return `
                    <div class="chain-message system">
                        <div class="chain-role-tag"><i class="fa-solid fa-terminal me-1"></i> COGNITIVE SCRATCHPAD & TELEOLOGY XML</div>
                        <div style="white-space: pre-wrap; word-break: break-word; font-family: 'JetBrains Mono', monospace; font-size: 0.68rem; max-height: 140px; overflow-y: auto;">${escapeHtml(msg.content)}</div>
                    </div>
                `;
            } else if (role === 'thought') {
                const step = msg.step || (idx + 1);
                const dopPct = msg.dopamine ? Math.round(msg.dopamine * 100) : null;
                const isCompacted = msg.is_compacted || (msg.content && msg.content.includes('<compacted_continuity_dossier>'));
                if (isCompacted) {
                    return `
                        <div class="chain-message" style="border-left: 3px solid #8b5cf6; background: rgba(139, 92, 246, 0.08); padding: 8px 12px; border-radius: 6px;">
                            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 4px;">
                                <div class="chain-role-tag" style="color: #a78bfa; font-weight: 700;">
                                    <i class="fa-solid fa-compress me-1"></i> COMPACTED TRAJECTORY DOSSIER (${step})
                                </div>
                                <span class="badge" style="background: rgba(139, 92, 246, 0.2); color: #c4b5fd; font-size: 0.60rem;">Bounded 10-20 Window</span>
                            </div>
                            <div style="font-family: 'JetBrains Mono', monospace; font-size: 0.68rem; color: #cbd5e1; line-height: 1.4; white-space: pre-wrap;">${escapeHtml(msg.content)}</div>
                        </div>
                    `;
                }
                return `
                    <div class="chain-message assistant" style="border-left: 3px solid #10b981; background: rgba(16, 185, 129, 0.06);">
                        <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 4px;">
                            <div class="chain-role-tag" style="color: #10b981; font-weight: 700;">
                                <i class="fa-solid fa-brain me-1"></i> THOUGHT #${step}
                            </div>
                            ${dopPct !== null ? `<span class="chain-dopamine-pill"><i class="fa-solid fa-bolt me-1"></i>${dopPct}% Momentum</span>` : ''}
                        </div>
                        <div style="white-space: pre-wrap; word-break: break-word; font-size: 0.78rem; line-height: 1.45; color: #f1f5f9;">${escapeHtml(msg.content)}</div>
                    </div>
                `;
            } else if (role === 'user') {
                // If it's a legacy synthetic prompt, render it cleanly as internal progression rather than fake 'USER'
                if (msg.content.startsWith("Deepen reasoning") || msg.content.startsWith("Synthesize Step")) {
                    return `
                        <div class="chain-message" style="background: rgba(148, 163, 184, 0.04); border: 1px dashed rgba(148, 163, 184, 0.18); padding: 4px 8px; border-radius: 4px;">
                            <div style="font-size: 0.62rem; color: #64748b; font-family: 'JetBrains Mono', monospace;">
                                <i class="fa-solid fa-arrow-turn-down me-1"></i> Internal Progression: ${escapeHtml(msg.content)}
                            </div>
                        </div>
                    `;
                }
                return `
                    <div class="chain-message user">
                        <div class="chain-role-tag" style="color: #38bdf8;">
                            <i class="fa-solid fa-crown me-1 text-amber"></i> MASTER
                        </div>
                        <div style="white-space: pre-wrap; word-break: break-word;">${escapeHtml(msg.content)}</div>
                    </div>
                `;
            } else {
                return `
                    <div class="chain-message assistant">
                        <div class="chain-role-tag" style="color: #34d399;">
                            <i class="fa-solid fa-atom me-1"></i> AETHER
                        </div>
                        <div style="white-space: pre-wrap; word-break: break-word;">${escapeHtml(msg.content)}</div>
                    </div>
                `;
            }
        }).join('');
    }

    let streamListMode = 'threads'; // 'threads' (default, grouped) or 'steps' (all micro-cards)
    let allChains = [];
    let currentChainId = null;

    function setStreamListMode(mode) {
        streamListMode = mode;
        const btnThreads = document.getElementById('btnViewModeThreads');
        const btnSteps = document.getElementById('btnViewModeSteps');
        if (mode === 'threads') {
            btnThreads?.classList.add('active');
            btnSteps?.classList.remove('active');
            fetchAndRenderChains(currentChainId);
        } else {
            btnThreads?.classList.remove('active');
            btnSteps?.classList.add('active');
            fetchAndRenderTraces(currentTraceId);
        }
    }

    function openThoughtInspector(targetId = null) {
        const modal = document.getElementById('thoughtInspectorModal');
        if (modal) {
            modal.style.setProperty('display', 'flex', 'important');
            modal.classList.add('active');
        }
        isInspectorOpen = true;
        switchModalTab('inspector');
        if (streamListMode === 'threads') {
            fetchAndRenderChains(targetId);
        } else {
            fetchAndRenderTraces(targetId || currentTraceId);
        }
    }

    function closeThoughtInspector() {
        const modal = document.getElementById('thoughtInspectorModal');
        if (modal) {
            modal.classList.remove('active');
            modal.style.setProperty('display', 'none', 'important');
        }
        isInspectorOpen = false;
    }

    function switchModalTab(tab) {
        if (streamListMode === 'threads') {
            fetchAndRenderChains(currentChainId);
        } else {
            fetchAndRenderTraces(currentTraceId);
        }
    }

    window.openThoughtInspector = openThoughtInspector;
    window.closeThoughtInspector = closeThoughtInspector;
    window.switchModalTab = switchModalTab;
    window.setStreamListMode = setStreamListMode;
    window.openNeuralTelemetry = () => openThoughtInspector();
    window.refreshThoughtTraces = () => {
        if (streamListMode === 'threads') {
            fetchAndRenderChains(currentChainId);
        } else {
            fetchAndRenderTraces(currentTraceId);
        }
    };

    // -------------------------------------------------------------
    // Grouped Thread / Chain List View
    // -------------------------------------------------------------
    async function fetchAndRenderChains(selectChainId = null) {
        const countEl = document.getElementById('thoughtInspectorCount');
        const statsEl = document.getElementById('thoughtListStats');
        const traceListEl = document.getElementById('thoughtTraceList');

        try {
            const res = await fetch('/api/aether/thought-chains?limit=50');
            if (!res.ok) throw new Error(`HTTP ${res.status}`);
            const data = await res.json();
            allChains = data.chains || [];

            if (countEl) countEl.textContent = `${allChains.length} threads`;
            if (statsEl) statsEl.textContent = `Showing ${allChains.length} threads`;

            renderChainList(allChains, selectChainId);
        } catch (e) {
            console.error("Failed to load thought chains:", e);
            if (traceListEl) {
                traceListEl.innerHTML = `<div class="trace-empty-state text-danger">Failed to load thought threads: ${escapeHtml(e.message)}</div>`;
            }
        }
    }

    function renderChainList(chains, selectChainId = null) {
        const traceListEl = document.getElementById('thoughtTraceList');
        if (!traceListEl) return;
        if (!chains || chains.length === 0) {
            traceListEl.innerHTML = `<div class="trace-empty-state">No continuous threads recorded yet. Initializing heartbeat...</div>`;
            return;
        }

        traceListEl.innerHTML = chains.map(c => {
            const cat = c.category || "INNER";
            const activeCls = (c.chain_id === selectChainId || (!selectChainId && c.chain_id === currentChainId)) ? ' active' : '';
            const isDone = c.is_completed;
            const status = c.status || (isDone ? "COMPLETED" : "ACTIVE");
            const dopPct = Math.round((c.latest_dopamine || 0.5) * 100);

            let statusBadgeHtml = '';
            if (status === 'ACTIVE') {
                statusBadgeHtml = `<span style="color: #38bdf8; font-weight: 600;"><i class="fa-solid fa-spinner fa-spin me-1"></i>In Progress</span>`;
            } else if (status === 'INTERRUPTED') {
                statusBadgeHtml = `<span style="color: #f59e0b; font-weight: 600;" title="Halted / Interrupted before target completion"><i class="fa-solid fa-circle-pause me-1"></i>Halted</span>`;
            } else {
                statusBadgeHtml = `<span style="color: #10b981; font-weight: 600;"><i class="fa-solid fa-check-circle me-1"></i>Completed</span>`;
            }

            return `
                <div class="thought-item-card cat-card-${cat}${activeCls}" data-chain-id="${c.chain_id}">
                    <div class="thought-item-meta">
                        <div style="display: flex; align-items: center; gap: 4px; flex-wrap: wrap;">
                            <span class="category-badge cat-${cat}">${cat.replace(/_/g, ' ')}</span>
                            <span class="chain-step-pill" title="Thread Steps"><i class="fa-solid fa-layer-group me-1"></i>${c.completed_steps}/${c.total_steps}</span>
                            <span class="chain-dopamine-pill" title="Current Dopamine"><i class="fa-solid fa-bolt me-1"></i>${dopPct}%</span>
                        </div>
                        <span class="thought-item-time">${c.latest_time_iso}</span>
                    </div>
                    <div style="font-weight: 700; font-size: 0.78rem; color: #f8fafc; margin-top: 2px;">
                        <i class="fa-solid fa-link text-emerald me-1"></i>${escapeHtml(c.topic)}
                    </div>
                    <div class="thought-item-preview" style="color: #94a3b8; font-size: 0.70rem;">${escapeHtml(c.latest_thought)}</div>
                    <div class="thought-item-footer">
                        <span><i class="fa-regular fa-clock me-1"></i>${c.start_time_iso} ➔ ${c.latest_time_iso}</span>
                        ${statusBadgeHtml}
                    </div>
                </div>
            `;
        }).join('');

        // Attach click listeners to chain cards
        traceListEl.querySelectorAll('.thought-item-card').forEach(card => {
            card.addEventListener('click', () => {
                const cid = card.dataset.chainId;
                selectChain(cid);
            });
        });

        // Auto-select first chain
        const toSelect = selectChainId || (chains.length > 0 ? chains[0].chain_id : null);
        if (toSelect) {
            selectChain(toSelect);
        }
    }

    async function selectChain(chainId) {
        if (!chainId) return;
        currentChainId = chainId;
        const traceListEl = document.getElementById('thoughtTraceList');

        // Highlight active in list
        traceListEl?.querySelectorAll('.thought-item-card').forEach(c => {
            if (c.dataset.chainId === chainId) {
                c.classList.add('active');
                c.scrollIntoView({ block: 'nearest', behavior: 'smooth' });
            } else {
                c.classList.remove('active');
            }
        });

        // Find chain object
        const chain = allChains.find(c => c.chain_id === chainId);
        if (!chain || !detailPaneEl) return;

        // Render Unified Thread Conversation Window
        renderThreadConversationWindow(chain);
    }

    function renderThreadConversationWindow(chain) {
        if (!detailPaneEl || !chain) return;

        const cat = chain.category || "INNER";
        const steps = chain.steps || [];
        const isDone = chain.is_completed;
        const initDop = Math.round((chain.initial_dopamine || 0.94) * 100);
        const finalDop = Math.round((chain.latest_dopamine || 0.34) * 100);

        // Steps timeline HTML
        const stepsHtml = steps.map((s) => {
            const dop = Math.round((s.dopamine_level || 0.8) * 100);
            return `
                <div class="chain-message assistant" style="border-left: 3px solid #10b981; background: rgba(16, 185, 129, 0.05); margin-bottom: 0.65rem;">
                    <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 4px;">
                        <div style="font-weight: 700; color: #10b981; font-size: 0.74rem;">
                            <i class="fa-solid fa-brain me-1"></i> STEP ${s.chain_step} of ${s.chain_total_steps}
                        </div>
                        <div style="display: flex; align-items: center; gap: 0.5rem;">
                            <span class="chain-dopamine-pill"><i class="fa-solid fa-bolt me-1"></i>${dop}% Dopamine</span>
                            <span style="color: #64748b; font-size: 0.65rem; font-family: 'JetBrains Mono', monospace;">${s.time_iso}</span>
                            <button class="btn-copy-code" onclick="window.inspectStepTrace && window.inspectStepTrace('${s.trace_id}')" title="Inspect full system prompt for this step">
                                <i class="fa-solid fa-code me-1"></i> Inspect Prompt
                            </button>
                        </div>
                    </div>
                    <div style="font-size: 0.80rem; line-height: 1.45; color: #f1f5f9; white-space: pre-wrap;">${escapeHtml(s.thought)}</div>
                </div>
            `;
        }).join('');

        detailPaneEl.innerHTML = `
            <div class="detail-view-container">
                <!-- Thread Header -->
                <div class="detail-header-card">
                    <div style="display: flex; justify-content: space-between; align-items: flex-start; gap: 0.75rem;">
                        <div>
                            <div style="font-size: 1rem; font-weight: 700; color: #f8fafc; display: flex; align-items: center; gap: 0.5rem;">
                                <i class="fa-solid fa-link text-emerald"></i>
                                <span>Thread: ${escapeHtml(chain.topic)}</span>
                            </div>
                            <div style="font-size: 0.72rem; color: #94a3b8; margin-top: 3px;">
                                Cohesive multi-step train of thought • Cognitive tension resolves as dopamine decays from ${initDop}% to ${finalDop}%.
                            </div>
                        </div>
                        <span style="background: ${isDone ? 'rgba(16, 185, 129, 0.15)' : (chain.status === 'INTERRUPTED' ? 'rgba(245, 158, 11, 0.15)' : 'rgba(56, 189, 248, 0.15)')}; color: ${isDone ? '#10b981' : (chain.status === 'INTERRUPTED' ? '#f59e0b' : '#38bdf8')}; border: 1px solid ${isDone ? 'rgba(16, 185, 129, 0.3)' : (chain.status === 'INTERRUPTED' ? 'rgba(245, 158, 11, 0.3)' : 'rgba(56, 189, 248, 0.3)')}; padding: 4px 8px; border-radius: 4px; font-size: 0.70rem; font-weight: 700;">
                            ${isDone ? '<i class="fa-solid fa-circle-check me-1"></i>Thread Completed' : (chain.status === 'INTERRUPTED' ? '<i class="fa-solid fa-circle-pause me-1"></i>Halted / Interrupted' : '<i class="fa-solid fa-spinner fa-spin me-1"></i>Active In Progress')}
                        </span>
                    </div>

                    <div class="detail-meta-bar">
                        <div class="detail-meta-item">
                            <span class="category-badge cat-${cat}">${cat.replace(/_/g, ' ')}</span>
                        </div>
                        <div class="detail-meta-item">
                            <i class="fa-solid fa-layer-group text-cyan"></i>
                            <span>${chain.completed_steps} of ${chain.total_steps} Steps</span>
                        </div>
                        <div class="detail-meta-item">
                            <i class="fa-regular fa-clock"></i>
                            <span>${chain.start_time_iso} ➔ ${chain.latest_time_iso}</span>
                        </div>
                        <div class="detail-meta-item">
                            <i class="fa-solid fa-microchip text-indigo"></i>
                            <span>${escapeHtml(chain.model || "AetherCore")}</span>
                        </div>
                        <div class="detail-meta-item">
                            <span style="color: #64748b; font-family: 'JetBrains Mono', monospace;">ID: ${escapeHtml(chain.chain_id)}</span>
                        </div>
                    </div>
                </div>

                <!-- Single Continuous Conversation Window Body -->
                <div style="flex: 1; overflow-y: auto; padding: 1rem 1.25rem;">
                    <div style="font-size: 0.72rem; font-weight: 700; color: #94a3b8; margin-bottom: 0.65rem; text-transform: uppercase; letter-spacing: 0.05em;">
                        <i class="fa-solid fa-comments me-1 text-emerald"></i> Continuous Chain of Thought Window (${steps.length} Steps)
                    </div>
                    ${stepsHtml}
                </div>
            </div>
        `;
    }

    window.inspectStepTrace = async (traceId) => {
        if (window.openNeuralCallInspector) {
            window.openNeuralCallInspector('trace', traceId);
        } else {
            switchModalTab('inspector');
            setStreamListMode('steps');
            selectTrace(traceId);
        }
    };

    // -------------------------------------------------------------
    // Flat Trace Steps List View (All Micro-Steps)
    // -------------------------------------------------------------
    async function fetchAndRenderTraces(selectTraceId = null) {
        const searchInputEl = document.getElementById('thoughtSearchInput');
        const catFilterEl = document.getElementById('thoughtCategoryFilter');
        const countEl = document.getElementById('thoughtInspectorCount');
        const statsEl = document.getElementById('thoughtListStats');
        const traceListEl = document.getElementById('thoughtTraceList');

        try {
            const query = searchInputEl ? searchInputEl.value.trim() : '';
            const cat = catFilterEl ? catFilterEl.value : '';
            const params = new URLSearchParams({ limit: '1000', offset: '0' });
            if (query) params.append('search', query);
            if (cat) params.append('category', cat);

            const res = await fetch(`/api/aether/thought-traces?${params.toString()}`);
            if (!res.ok) throw new Error(`HTTP ${res.status}`);
            const data = await res.json();
            allTraces = data.traces || [];

            if (countEl) countEl.textContent = `${data.total || allTraces.length} steps`;
            if (statsEl) statsEl.textContent = `Showing ${allTraces.length} of ${data.total || allTraces.length}`;

            renderTraceList(allTraces, selectTraceId);
        } catch (e) {
            console.error("Failed to load thought traces:", e);
            if (traceListEl) {
                traceListEl.innerHTML = `<div class="trace-empty-state text-danger">Failed to load thought traces: ${escapeHtml(e.message)}</div>`;
            }
        }
    }

    function renderTraceList(traces, selectTraceId = null) {
        const traceListEl = document.getElementById('thoughtTraceList');
        if (!traceListEl) return;
        if (!traces || traces.length === 0) {
            traceListEl.innerHTML = `<div class="trace-empty-state">No thoughts found matching current filters.</div>`;
            return;
        }

        traceListEl.innerHTML = traces.map(t => {
            const cat = t.category || "INNER";
            const safeThought = escapeHtml(t.thought);
            const activeCls = (t.trace_id === selectTraceId || (!selectTraceId && t.trace_id === currentTraceId)) ? ' active' : '';
            
            const stepBadge = (t.chain_step && t.chain_total_steps) ? `
                <span class="chain-step-pill" title="Continuous Chain Step ${t.chain_step} of ${t.chain_total_steps}">
                    <i class="fa-solid fa-link me-1"></i>Step ${t.chain_step}/${t.chain_total_steps}
                </span>` : '';
            
            const dopamineBadge = (t.dopamine_level !== undefined && t.dopamine_level !== null) ? `
                <span class="chain-dopamine-pill" title="Dopamine Momentum">
                    <i class="fa-solid fa-bolt me-1"></i>${Math.round(t.dopamine_level * 100)}%
                </span>` : '';

            return `
                <div class="thought-item-card cat-card-${cat}${activeCls}" data-trace-id="${t.trace_id}">
                    <div class="thought-item-meta">
                        <div style="display: flex; align-items: center; gap: 4px; flex-wrap: wrap;">
                            <span class="category-badge cat-${cat}">${cat.replace(/_/g, ' ')}</span>
                            ${stepBadge}
                            ${dopamineBadge}
                        </div>
                        <span class="thought-item-time">${t.time_iso}</span>
                    </div>
                    <div class="thought-item-preview">${safeThought}</div>
                    <div class="thought-item-footer">
                        <span><i class="fa-solid fa-microchip me-1"></i>${escapeHtml(t.model || "AetherCore")}</span>
                        ${t.latency_ms > 0 ? `<span style="color: #06b6d4;">${t.latency_ms}ms</span>` : ''}
                    </div>
                </div>
            `;
        }).join('');

        // Attach click listeners to cards
        traceListEl.querySelectorAll('.thought-item-card').forEach(card => {
            card.addEventListener('click', () => {
                const tid = card.dataset.traceId;
                selectTrace(tid);
            });
        });

        // Auto-select first item or targeted item
        const toSelect = selectTraceId || (traces.length > 0 ? traces[0].trace_id : null);
        if (toSelect) {
            selectTrace(toSelect);
        }
    }

    async function selectTrace(traceId) {
        if (!traceId) return;
        currentTraceId = traceId;
        const traceListEl = document.getElementById('thoughtTraceList');

        // Highlight active in list
        traceListEl?.querySelectorAll('.thought-item-card').forEach(c => {
            if (c.dataset.traceId === traceId) {
                c.classList.add('active');
                c.scrollIntoView({ block: 'nearest', behavior: 'smooth' });
            } else {
                c.classList.remove('active');
            }
        });

        // Check client cache first for instant sub-millisecond tab switching
        if (traceCache.has(traceId)) {
            renderTraceDetail(traceCache.get(traceId));
            return;
        }

        // Fetch detail
        if (detailPaneEl) {
            detailPaneEl.innerHTML = `<div class="detail-empty-state"><i class="fa-solid fa-spinner fa-spin fa-2x mb-2 text-emerald"></i><div>Loading full prompt & conversation chain...</div></div>`;
        }

        try {
            const res = await fetch(`/api/aether/thought-traces/${traceId}`);
            if (!res.ok) throw new Error(`HTTP ${res.status}`);
            const trace = await res.json();
            traceCache.set(traceId, trace);
            renderTraceDetail(trace);
        } catch (e) {
            console.error("Failed to load trace detail:", e);
            if (detailPaneEl) {
                detailPaneEl.innerHTML = `<div class="detail-empty-state text-danger">Error loading trace: ${escapeHtml(e.message)}</div>`;
            }
        }
    }

    function renderTraceDetail(trace) {
        if (!detailPaneEl || !trace) return;

        const cat = trace.category || "INNER";
        const promptSystem = trace.prompt_system || "<!-- No system prompt recorded for this impulse -->";
        const conversationChain = trace.conversation_chain || [];
        const rawResponse = trace.raw_response || trace.thought;
        const telemetry = trace.telemetry_snapshot || {};
        const model = trace.model || "ConsciousHeartbeatEngine-v1.3";

        // Build Chain of Thought Lineage Breadcrumbs if present
        let chainLineageHtml = '';
        if (trace.chain_lineage && trace.chain_lineage.length > 0) {
            const topic = telemetry.topic || trace.category;
            const dopPct = Math.round((trace.dopamine_level || 0.8) * 100);
            const stepItems = trace.chain_lineage.map((step, idx) => {
                const isCurrent = step.trace_id === trace.trace_id;
                const arrow = idx < trace.chain_lineage.length - 1 ? '<span class="chain-step-arrow"><i class="fa-solid fa-arrow-right"></i></span>' : '';
                return `
                    <div class="chain-step-node ${isCurrent ? 'active' : ''}" data-trace-id="${step.trace_id}" title="${escapeHtml(step.thought)}">
                        <i class="fa-solid ${isCurrent ? 'fa-circle-dot text-emerald' : 'fa-circle text-slate-500'}" style="font-size: 0.55rem;"></i>
                        <span>Step ${step.chain_step}</span>
                        <span style="opacity: 0.7; font-size: 0.60rem;">[${Math.round((step.dopamine_level || 0.8)*100)}%]</span>
                    </div>
                    ${arrow}
                `;
            }).join('');

            chainLineageHtml = `
                <div class="chain-lineage-container">
                    <div class="chain-lineage-title">
                        <div>
                            <i class="fa-solid fa-link text-emerald me-1"></i>
                            <strong>Continuous Chain:</strong> ${escapeHtml(topic)}
                        </div>
                        <span class="chain-dopamine-pill"><i class="fa-solid fa-bolt text-amber me-1"></i>${dopPct}% Dopamine</span>
                    </div>
                    <div class="chain-lineage-steps">
                        ${stepItems}
                    </div>
                </div>
            `;
        }

        detailPaneEl.innerHTML = `
            <div class="detail-view-container">
                <!-- Header -->
                <div class="detail-header-card">
                    ${chainLineageHtml}
                    <div style="display: flex; justify-content: space-between; align-items: flex-start; gap: 0.75rem;">
                        <div class="detail-thought-title">
                            <i class="fa-solid fa-quote-left text-emerald me-2"></i>
                            ${escapeHtml(trace.thought)}
                        </div>
                        <button class="btn-copy-code" id="btnCopyThought" title="Copy thought text">
                            <i class="fa-regular fa-copy me-1"></i> Copy Thought
                        </button>
                    </div>
                    <div class="detail-meta-bar">
                        <div class="detail-meta-item">
                            <span class="category-badge cat-${cat}">${cat.replace(/_/g, ' ')}</span>
                        </div>
                        <div class="detail-meta-item">
                            <i class="fa-regular fa-clock"></i>
                            <span style="font-family: 'JetBrains Mono', monospace;">${trace.time_iso}</span>
                        </div>
                        <div class="detail-meta-item">
                            <i class="fa-solid fa-microchip text-cyan"></i>
                            <span>${escapeHtml(model)}</span>
                        </div>
                        ${trace.latency_ms > 0 ? `
                        <div class="detail-meta-item">
                            <i class="fa-solid fa-bolt text-amber"></i>
                            <span>${trace.latency_ms}ms latency</span>
                        </div>` : ''}
                        <div class="detail-meta-item">
                            <span style="color: #64748b; font-family: 'JetBrains Mono', monospace;">ID: ${escapeHtml(trace.trace_id)}</span>
                        </div>
                    </div>
                </div>

                <!-- Tabs Bar -->
                <div class="detail-tabs-bar">
                    <button class="detail-tab-btn active" data-tab="tabPrompt">
                        <i class="fa-solid fa-code"></i> System Prompt & Scratchpad
                    </button>
                    <button class="detail-tab-btn" data-tab="tabChain">
                        <i class="fa-solid fa-comments"></i> Thought Progression (${conversationChain.length})
                    </button>
                    <button class="detail-tab-btn" data-tab="tabResponse">
                        <i class="fa-solid fa-robot"></i> Verbatim Output
                    </button>
                    <button class="detail-tab-btn" data-tab="tabTelemetry">
                        <i class="fa-solid fa-chart-line"></i> Endocrine & Telemetry
                    </button>
                </div>

                <!-- Content Area -->
                <div class="detail-content-area">
                    <!-- Tab 1: System Prompt & Cognitive Scratchpad -->
                    <div id="tabPrompt" class="tab-pane-content" style="display: block;">
                        <div class="code-viewer-card">
                            <div class="code-viewer-header">
                                <span><i class="fa-solid fa-terminal me-1"></i> Complete Cognitive Prompt / System XML</span>
                                <button class="btn-copy-code" id="btnCopyPrompt"><i class="fa-regular fa-copy me-1"></i> Copy Complete Prompt</button>
                            </div>
                            <pre class="code-viewer-body" id="promptContent">${escapeHtml(promptSystem)}</pre>
                        </div>
                    </div>

                    <!-- Tab 2: Conversation Chain -->
                    <div id="tabChain" class="tab-pane-content" style="display: none;">
                        <div class="conversation-chain-list">
                            ${renderConversationChain(conversationChain)}
                        </div>
                    </div>

                    <!-- Tab 3: Raw Response -->
                    <div id="tabResponse" class="tab-pane-content" style="display: none;">
                        <div class="code-viewer-card">
                            <div class="code-viewer-header">
                                <span><i class="fa-solid fa-comment-dots me-1"></i> Verbatim Model Completion</span>
                                <button class="btn-copy-code" id="btnCopyResponse"><i class="fa-regular fa-copy me-1"></i> Copy Output</button>
                            </div>
                            <pre class="code-viewer-body" id="responseContent">${escapeHtml(rawResponse)}</pre>
                        </div>
                    </div>

                    <!-- Tab 4: Telemetry Snapshot -->
                    <div id="tabTelemetry" class="tab-pane-content" style="display: none;">
                        <div class="code-viewer-card">
                            <div class="code-viewer-header">
                                <span><i class="fa-solid fa-gauge-high me-1"></i> Metacognitive State & Telemetry Snapshot</span>
                            </div>
                            <pre class="code-viewer-body">${escapeHtml(JSON.stringify(telemetry, null, 2))}</pre>
                        </div>
                    </div>
                </div>
            </div>
        `;

        // Wire copy buttons
        document.getElementById('btnCopyThought')?.addEventListener('click', () => copyToClipboard(trace.thought, 'btnCopyThought'));
        document.getElementById('btnCopyPrompt')?.addEventListener('click', () => copyToClipboard(promptSystem, 'btnCopyPrompt'));
        document.getElementById('btnCopyResponse')?.addEventListener('click', () => copyToClipboard(rawResponse, 'btnCopyResponse'));

        // Wire Chain Lineage Step Node click navigation
        detailPaneEl.querySelectorAll('.chain-step-node').forEach(node => {
            node.addEventListener('click', (e) => {
                const tid = node.dataset.traceId;
                if (tid) selectTrace(tid);
            });
        });

        // Wire Tab switching
        detailPaneEl.querySelectorAll('.detail-tab-btn').forEach(btn => {
            btn.addEventListener('click', () => {
                const targetTab = btn.dataset.tab;
                detailPaneEl.querySelectorAll('.detail-tab-btn').forEach(b => b.classList.remove('active'));
                btn.classList.add('active');

                detailPaneEl.querySelectorAll('.tab-pane-content').forEach(p => {
                    p.style.display = p.id === targetTab ? 'block' : 'none';
                });
            });
        });
    }

    // Modal Events Binding
    document.getElementById('btnPopoutThoughts')?.addEventListener('click', (e) => {
        e.preventDefault();
        openThoughtInspector();
    });
    document.getElementById('btnCloseThoughtModal')?.addEventListener('click', (e) => {
        e.preventDefault();
        closeThoughtInspector();
    });
    document.getElementById('btnRefreshThoughts')?.addEventListener('click', (e) => {
        e.preventDefault();
        if (streamListMode === 'threads') {
            fetchAndRenderChains(currentChainId);
        } else {
            fetchAndRenderTraces(currentTraceId);
        }
    });

    document.getElementById('thoughtInspectorModal')?.addEventListener('click', (e) => {
        if (e.target.id === 'thoughtInspectorModal') closeThoughtInspector();
    });

    document.addEventListener('keydown', (e) => {
        if (e.key === 'Escape') {
            const callModal = document.getElementById('neuralCallInspectModal');
            if (callModal && (callModal.classList.contains('active') || callModal.style.display !== 'none')) {
                window.closeNeuralCallInspector();
                e.stopPropagation();
                return;
            }
            if (isInspectorOpen) closeThoughtInspector();
        }
    });


    // -------------------------------------------------------------
    // Secondary Neural LLM & Decision Inspector Modal
    // -------------------------------------------------------------
    let currentCallInspectData = null;
    window._activeCockpitTab = 'llm';

    window.switchCockpitTab = function(tabName) {
        window._activeCockpitTab = tabName;
        const btnDecision = document.getElementById('tabBtnDecisionModel');
        const btnSom = document.getElementById('tabBtnStateOfMind');
        const btnLlm = document.getElementById('tabBtnPrefrontalLlm');
        const viewDecision = document.getElementById('cockpitViewDecision');
        const viewSom = document.getElementById('cockpitViewStateOfMind');
        const viewLlm = document.getElementById('cockpitViewLlm');

        if (btnDecision) btnDecision.classList.toggle('active', tabName === 'decision');
        if (btnSom) btnSom.classList.toggle('active', tabName === 'state_of_mind');
        if (btnLlm) btnLlm.classList.toggle('active', tabName === 'llm');

        if (viewDecision) viewDecision.style.setProperty('display', tabName === 'decision' ? 'grid' : 'none', 'important');
        if (viewSom) viewSom.style.setProperty('display', tabName === 'state_of_mind' ? 'grid' : 'none', 'important');
        if (viewLlm) viewLlm.style.setProperty('display', tabName === 'llm' ? 'grid' : 'none', 'important');
    };

    window.openNeuralCallInspector = async function(type, extraId) {
        console.log("🔍 [Aether UI] Opening neural call inspector for:", type, extraId);
        const modal = document.getElementById('neuralCallInspectModal');
        if (!modal) {
            console.error("❌ #neuralCallInspectModal not found in DOM");
            return;
        }

        // Make modal visible immediately
        modal.classList.add('active');
        modal.style.setProperty('display', 'flex', 'important');

        // Reset Placeholders for All Tabs
        document.getElementById('callInspectModelBadge').textContent = 'Loading...';
        document.getElementById('callInspectLatencyBadge').innerHTML = '<i class="fa-solid fa-spinner fa-spin me-1"></i>';
        document.getElementById('callInspectStepText').textContent = 'Fetching telemetry...';

        // Tab 1 Placeholders
        document.getElementById('decisionInspectPrompt').textContent = 'Loading decision model prompt...';
        document.getElementById('decisionInspectInputs').textContent = 'Loading acoustic diarization & inputs...';
        document.getElementById('decisionInspectResponse').textContent = 'Loading verbatim decision response...';
        document.getElementById('decisionInspectPayload').textContent = 'Loading decision API payload...';
        document.getElementById('tabBadgeDecisionAction').textContent = '--';

        // Tab 2 Placeholders (State-of-Mind Decision Model)
        const somDirEl = document.getElementById('somInspectDirective');
        const somWinEl = document.getElementById('somInspectWindow');
        const somOptEl = document.getElementById('somInspectOptionsList');
        const somOutEl = document.getElementById('somInspectOutput');
        const somBadgeEl = document.getElementById('tabBadgeSomState');
        if (somDirEl) somDirEl.textContent = 'Loading state-of-mind evaluator directive...';
        if (somWinEl) somWinEl.textContent = 'Loading conversation window context...';
        if (somOptEl) somOptEl.innerHTML = '<div style="color: #64748b; font-size: 0.70rem; padding: 0.5rem;">Loading candidate options...</div>';
        if (somOutEl) somOutEl.textContent = 'Loading verbatim decision verdict...';
        if (somBadgeEl) somBadgeEl.textContent = '--';

        // Tab 3 Placeholders (Prefrontal Executive LLM)
        document.getElementById('callInspectSystemPrompt').textContent = 'Loading system prompt & surfaced memory...';
        document.getElementById('callInspectUserPrompt').textContent = 'Loading user prompt & context...';
        document.getElementById('callInspectPayloadJson').textContent = 'Loading API request payload...';
        document.getElementById('callInspectRawResponse').textContent = 'Loading verbatim response...';
        document.getElementById('tabBadgeLlmModel').textContent = '--';

        try {
            let data = null;
            if (type === 'active') {
                const res = await fetch('/api/aether/latest-call-telemetry?scope=heartbeat');
                if (res.ok) data = await res.json();
            } else if (type === 'trace' && extraId) {
                const res = await fetch(`/api/aether/thought-traces/${encodeURIComponent(extraId)}`);
                if (res.ok) data = await res.json();
            } else {
                const res = await fetch('/api/aether/latest-call-telemetry');
                if (res.ok) data = await res.json();
            }

            if (!data || Object.keys(data).length === 0) {
                document.getElementById('callInspectStepText').textContent = 'No telemetry available for this step yet.';
                return;
            }

            currentCallInspectData = data;

            // Direct unpacking from clean, standardized Cognitive Turn contract
            const dec = data.decision_call || {};
            const llm = data.llm_call || {};

            // -------------------------------------------------------------
            // 1. POPULATE TAB 1: Subconscious Decision Model / Hindbrain Gating
            // -------------------------------------------------------------
            const tabTitleEl = document.getElementById('tabTitleDecision');
            const tabBadgeEl = document.getElementById('tabBadgeDecisionAction');
            const boxTitle1 = document.getElementById('boxTitleDecision1');
            const boxSub1 = document.getElementById('boxSubDecision1');
            const boxTitle2 = document.getElementById('boxTitleDecision2');
            const boxSub2 = document.getElementById('boxSubDecision2');
            const boxTitle3 = document.getElementById('boxTitleDecision3');
            const boxSub3 = document.getElementById('boxSubDecision3');
            const boxTitle4 = document.getElementById('boxTitleDecision4');
            const boxSub4 = document.getElementById('boxSubDecision4');

            if (tabTitleEl) tabTitleEl.textContent = 'Decision model';
            if (tabBadgeEl) {
                if (dec.status === 'BYPASSED') {
                    tabBadgeEl.textContent = 'BYPASSED';
                } else if (dec.action) {
                    const score = dec.response_score !== undefined ? dec.response_score : dec.score;
                    const scoreLabel = score !== undefined && score !== null ? ` (${Math.round(score * 100)}%)` : '';
                    tabBadgeEl.textContent = `${dec.action}${scoreLabel}`;
                } else {
                    tabBadgeEl.textContent = dec.status || 'COMPLETED';
                }
            }

            // Box 1: Decision Directive & Grounding Prompt
            if (boxTitle1) boxTitle1.textContent = 'Directive';
            if (boxSub1) boxSub1.textContent = dec.engine || 'Rules & Propensity thresholds';
            document.getElementById('decisionInspectPrompt').textContent = dec.status === 'BYPASSED' ? 
                (dec.bypass_reason || 'Bypassed for this turn.') : 
                (dec.prompt || '(Directive not recorded)');

            // Box 2: Diarization / Evaluated Candidates
            if (boxTitle2) boxTitle2.textContent = 'Inputs';
            if (boxSub2) boxSub2.textContent = 'Acoustic cues / Neocortical vault candidates';
            let inputsText = 'N/A';
            if (dec.status === 'BYPASSED') {
                inputsText = dec.bypass_reason || 'Bypassed';
            } else if (typeof dec.inputs === 'string') {
                inputsText = dec.inputs;
            } else if (dec.inputs && typeof dec.inputs === 'object') {
                inputsText = JSON.stringify(dec.inputs, null, 2);
            }
            document.getElementById('decisionInspectInputs').textContent = inputsText;

            // Box 3: Decision Verdict & Distilled Hunch / Action
            if (boxTitle3) boxTitle3.textContent = 'Verdict';
            if (boxSub3) boxSub3.textContent = 'Winning candidate / Action directive';
            let respText = 'N/A';
            if (dec.decision) {
                respText = typeof dec.decision === 'string' ? dec.decision : JSON.stringify(dec.decision, null, 2);
            } else if (dec.raw_response) {
                respText = typeof dec.raw_response === 'string' ? dec.raw_response : JSON.stringify(dec.raw_response, null, 2);
            } else if (dec.action) {
                respText = JSON.stringify({ action: dec.action, score: dec.response_score, status: dec.status }, null, 2);
            }
            document.getElementById('decisionInspectResponse').textContent = respText;

            // Box 4: Raw Decision Request Payload JSON
            if (boxTitle4) boxTitle4.textContent = 'Request payload';
            if (boxSub4) boxSub4.textContent = 'Verbatim payload / Telemetry snapshot';
            const decPayload = dec.raw_payload || dec.request_payload;
            document.getElementById('decisionInspectPayload').textContent = decPayload ? 
                (typeof decPayload === 'string' ? decPayload : JSON.stringify(decPayload, null, 2)) : 
                `// No raw payload recorded for ${dec.engine || 'Subconscious Arbiter'}`;

            // -------------------------------------------------------------
            // 2. POPULATE TAB 2: State-of-Mind Decision Model (Emotion State & Cognitive Progression)
            // -------------------------------------------------------------
            const som = data.state_of_mind_decision || 
                        (llm && llm.state_of_mind_decision) || 
                        (data.telemetry_snapshot && data.telemetry_snapshot.state_of_mind_decision) || {};

            const somBadgeElPop = document.getElementById('tabBadgeSomState');
            if (somBadgeElPop) {
                const selState = som.selected_state || som.state_of_mind?.selected_state || 'equanimous_groundedness';
                const progOutcome = som.progression?.outcome;
                if (progOutcome) {
                    const dDelta = som.progression.dopamine_delta !== undefined ? (som.progression.dopamine_delta >= 0 ? `+${som.progression.dopamine_delta}` : `${som.progression.dopamine_delta}`) : '-0.04';
                    somBadgeElPop.textContent = `${selState} • [${progOutcome} ΔD:${dDelta}]`;
                } else {
                    somBadgeElPop.textContent = selState;
                }
            }

            const somDirElPop = document.getElementById('somInspectDirective');
            if (somDirElPop) {
                somDirElPop.textContent = som.system_directive || 
                    `Evaluate active dialogue window or thought stream and appraise Aether's current authentic State of Mind.\n` +
                    `Select EXACTLY ONE primary state from the provided candidate options.\n` +
                    `Assign probability distribution summing to 1.0.`;
            }

            const somWinElPop = document.getElementById('somInspectWindow');
            if (somWinElPop) {
                let winContent = som.conversation_window || '';
                if (typeof winContent === 'object') {
                    winContent = JSON.stringify(winContent, null, 2);
                }
                somWinElPop.textContent = winContent || (data.thought ? `[THOUGHT]: ${data.thought}` : '[CONTEXT]: Baseline ambient monitoring.');
            }

            const somOptElPop = document.getElementById('somInspectOptionsList');
            if (somOptElPop) {
                let stateOptions = [];
                let progOptions = [];

                if (som.options && typeof som.options === 'object' && !Array.isArray(som.options)) {
                    stateOptions = som.options.state_options || [];
                    progOptions = som.options.progression_options || [];
                } else if (Array.isArray(som.options)) {
                    stateOptions = som.options;
                }

                const selectedStateKey = som.selected_state || som.state_of_mind?.selected_state || '';
                const probs = som.probabilities || som.state_of_mind?.probabilities || {};
                const selectedProgKey = som.progression?.outcome || '';

                let html = '';

                // Section 1: Cognitive Progression & Epistemic Velocity Candidates (if available)
                if (progOptions.length > 0) {
                    html += `
                        <div style="font-size: 0.62rem; text-transform: uppercase; font-weight: 800; color: #38bdf8; letter-spacing: 0.05em; margin: 2px 0 4px 0; display: flex; align-items: center; justify-content: space-between;">
                            <span><i class="fa-solid fa-gauge-high me-1"></i> 1. Cognitive Progression Candidates (Velocity & Impasse):</span>
                            <span style="font-size: 0.58rem; color: #64748b; font-family: 'JetBrains Mono', monospace;">Single-Pass Evaluation</span>
                        </div>
                    `;
                    html += progOptions.map(opt => {
                        const isSel = opt.key === selectedProgKey;
                        const dDelta = opt.dopamine_delta !== undefined ? (opt.dopamine_delta >= 0 ? `+${opt.dopamine_delta.toFixed(2)}` : `${opt.dopamine_delta.toFixed(2)}`) : '0.00';
                        
                        let borderStyle = 'border: 1px solid #1e293b; background: #080d1a;';
                        let selBadgeColor = '#3b82f6';
                        if (isSel) {
                            if (opt.key === 'EXECUTIVE_RESOLUTION') {
                                borderStyle = 'border: 1px solid #10b981; background: rgba(16,185,129,0.12); box-shadow: 0 0 10px rgba(16,185,129,0.25);';
                                selBadgeColor = '#10b981';
                            } else if (opt.key === 'ROADBLOCK_IMPASSE') {
                                borderStyle = 'border: 1px solid #ef4444; background: rgba(239,68,68,0.15); box-shadow: 0 0 10px rgba(239,68,68,0.30);';
                                selBadgeColor = '#ef4444';
                            } else if (opt.key === 'CIRCULAR_REPETITION') {
                                borderStyle = 'border: 1px solid #f59e0b; background: rgba(245,158,11,0.12); box-shadow: 0 0 10px rgba(245,158,11,0.25);';
                                selBadgeColor = '#f59e0b';
                            } else {
                                borderStyle = 'border: 1px solid #38bdf8; background: rgba(56,189,248,0.12); box-shadow: 0 0 10px rgba(56,189,248,0.25);';
                                selBadgeColor = '#38bdf8';
                            }
                        }

                        const selBadge = isSel ? `<span style="font-size: 0.58rem; background: ${selBadgeColor}; color: #fff; padding: 1px 5px; border-radius: 3px; font-weight: 700;">SELECTED</span>` : '';
                        const deltaBadge = `<span style="font-size: 0.60rem; font-family: 'JetBrains Mono', monospace; color: ${opt.dopamine_delta >= 0 ? '#34d399' : (opt.dopamine_delta <= -0.3 ? '#f87171' : '#fbbf24')}; font-weight: 700;">ΔD: ${dDelta}</span>`;

                        return `
                            <div style="padding: 0.35rem 0.55rem; border-radius: 6px; ${borderStyle} transition: all 0.2s ease;">
                                <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 2px;">
                                    <div style="display: flex; align-items: center; gap: 0.4rem;">
                                        <span style="font-size: 0.85rem;">${opt.icon || '⚡'}</span>
                                        <span style="font-size: 0.70rem; font-weight: 700; color: ${isSel ? '#f8fafc' : '#cbd5e1'};">${opt.name || opt.key}</span>
                                        <span style="font-size: 0.58rem; color: #64748b; font-family: 'JetBrains Mono', monospace;">(${opt.key})</span>
                                    </div>
                                    <div style="display: flex; align-items: center; gap: 0.4rem;">
                                        ${deltaBadge}
                                        ${selBadge}
                                    </div>
                                </div>
                                <div style="font-size: 0.62rem; color: ${isSel ? '#e2e8f0' : '#94a3b8'}; line-height: 1.35;">
                                    ${opt.description || ''}
                                </div>
                            </div>
                        `;
                    }).join('');
                }

                // Section 2: Affective State Candidates (10 Canonical States)
                if (stateOptions.length > 0) {
                    html += `
                        <div style="font-size: 0.62rem; text-transform: uppercase; font-weight: 800; color: #fb7185; letter-spacing: 0.05em; margin: 8px 0 4px 0; display: flex; align-items: center; justify-content: space-between;">
                            <span><i class="fa-solid fa-masks-theater me-1"></i> 2. Affective State Candidates (10 Canonical States):</span>
                            <span style="font-size: 0.58rem; color: #64748b; font-family: 'JetBrains Mono', monospace;">Probability Distribution</span>
                        </div>
                    `;
                    html += stateOptions.map(opt => {
                        const isSel = opt.key === selectedStateKey;
                        const probVal = probs[opt.key] !== undefined ? Math.round(Number(probs[opt.key]) * 100) : null;
                        const borderStyle = isSel ? 
                            'border: 1px solid #f43f5e; background: rgba(244,63,94,0.12); box-shadow: 0 0 10px rgba(244,63,94,0.25);' : 
                            'border: 1px solid #1e293b; background: #080d1a;';
                        const selBadge = isSel ? `<span style="font-size: 0.58rem; background: #f43f5e; color: #fff; padding: 1px 5px; border-radius: 3px; font-weight: 700;">SELECTED</span>` : '';
                        const probBadge = probVal !== null ? `<span style="font-size: 0.60rem; font-family: 'JetBrains Mono', monospace; color: ${isSel ? '#fda4af' : '#64748b'}; font-weight: 700;">${probVal}%</span>` : '';

                        return `
                            <div style="padding: 0.35rem 0.55rem; border-radius: 6px; ${borderStyle} transition: all 0.2s ease;">
                                <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 2px;">
                                    <div style="display: flex; align-items: center; gap: 0.4rem;">
                                        <span style="font-size: 0.85rem;">${opt.icon || '🧠'}</span>
                                        <span style="font-size: 0.70rem; font-weight: 700; color: ${isSel ? '#ffe4e6' : '#e2e8f0'};">${opt.name || opt.key}</span>
                                        <span style="font-size: 0.58rem; color: #64748b; font-family: 'JetBrains Mono', monospace;">(${opt.key})</span>
                                    </div>
                                    <div style="display: flex; align-items: center; gap: 0.4rem;">
                                        ${probBadge}
                                        ${selBadge}
                                    </div>
                                </div>
                                <div style="font-size: 0.62rem; color: ${isSel ? '#fecdd3' : '#94a3b8'}; line-height: 1.35;">
                                    ${opt.description || ''}
                                </div>
                            </div>
                        `;
                    }).join('');
                }

                if (!html) {
                    somOptElPop.innerHTML = `<div style="color: #64748b; font-size: 0.70rem; padding: 0.5rem;">No candidate options recorded.</div>`;
                } else {
                    somOptElPop.innerHTML = html;
                }
            }

            const somOutElPop = document.getElementById('somInspectOutput');
            if (somOutElPop) {
                if (som.progression) {
                    const verdict = {
                        cognitive_progression_and_velocity: {
                            outcome: som.progression.outcome || 'DEEPENING_INSIGHT',
                            confidence: som.progression.confidence !== undefined ? som.progression.confidence : 0.85,
                            dopamine_delta: som.progression.dopamine_delta !== undefined ? som.progression.dopamine_delta : -0.04,
                            is_completed: Boolean(som.progression.is_completed),
                            is_impasse: Boolean(som.progression.is_impasse),
                            rationale: som.progression.rationale || 'Advances working hypothesis with logical continuity.'
                        },
                        affective_state_of_mind: {
                            selected_state: som.selected_state || (som.state_of_mind && som.state_of_mind.selected_state) || 'equanimous_groundedness',
                            confidence: som.confidence !== undefined ? som.confidence : (som.state_of_mind?.confidence || 0.85),
                            probabilities: som.probabilities || (som.state_of_mind?.probabilities) || { "equanimous_groundedness": 0.75, "analytical_focus": 0.25 },
                            rationale: (som.state_of_mind && som.state_of_mind.rationale) || som.rationale || 'Appraised ongoing cognitive state.',
                            injected_guideline: (som.state_of_mind && som.state_of_mind.injected_guideline) || som.injected_guideline || 'Maintain centered, poised baseline.'
                        }
                    };
                    somOutElPop.textContent = JSON.stringify(verdict, null, 2);
                } else {
                    const verdict = {
                        selected_state: som.selected_state || 'equanimous_groundedness',
                        confidence: som.confidence !== undefined ? som.confidence : 0.85,
                        probabilities: som.probabilities || { "equanimous_groundedness": 0.75, "analytical_focus": 0.25 },
                        rationale: som.rationale || 'Appraised ongoing cognitive state.',
                        injected_guideline: som.injected_guideline || 'Maintain centered, poised baseline.'
                    };
                    somOutElPop.textContent = JSON.stringify(verdict, null, 2);
                }
            }

            // -------------------------------------------------------------
            // 3. POPULATE TAB 3: Prefrontal Executive LLM (Atlas / Deliberation)
            // -------------------------------------------------------------
            const isLlmBypassed = llm.status === 'BYPASSED' || (!llm.output && !llm.raw_response && !llm.user_prompt && !data.thought);

            if (isLlmBypassed) {
                document.getElementById('tabBadgeLlmModel').textContent = 'BYPASSED';
                document.getElementById('callInspectSystemPrompt').textContent = 
                    llm.bypass_reason || 
                    `Prefrontal LLM deliberation was bypassed for this turn.\n\n` +
                    `The Subconscious Decision Arbiter resolved this utterance directly without invoking deep System 2 reasoning or consuming cloud LLM tokens.`;
                
                let bypassUserPrompt = llm.user_prompt || data.thought || dec.decision?.transcript || 'N/A';
                if (data.conversation_chain && data.conversation_chain.length > 0) {
                    const chainFormatted = data.conversation_chain.map(c => `[${(c.role || 'ROLE').toUpperCase()}]: ${typeof c.content === 'string' ? (c.content.length > 400 ? c.content.slice(0, 400) + '... (truncated)' : c.content) : JSON.stringify(c.content)}`).join('\n\n');
                    bypassUserPrompt = (bypassUserPrompt ? `// Active Turn User Prompt:\n${bypassUserPrompt}\n\n// Full Turn Conversation Chain:\n` : '') + chainFormatted;
                } else if (dec.inputs?.conversation_window && dec.inputs.conversation_window.length > 0) {
                    const winFormatted = dec.inputs.conversation_window.map(c => `[${(c.role || 'ROLE').toUpperCase()}]: ${typeof c.content === 'string' ? (c.content.length > 400 ? c.content.slice(0, 400) + '... (truncated)' : c.content) : JSON.stringify(c.content)}`).join('\n\n');
                    bypassUserPrompt = (bypassUserPrompt ? `// Active Turn User Prompt:\n${bypassUserPrompt}\n\n// Preceding Conversation Window:\n` : '') + winFormatted;
                }
                document.getElementById('callInspectUserPrompt').textContent = bypassUserPrompt;
                
                document.getElementById('callInspectRawResponse').textContent = 
                    llm.output || data.conversation_chain?.[1]?.content || dec.decision?.phrase || `Action [${dec.action || 'RESOLVED'}] handled directly by subconscious decision model.`;
                
                document.getElementById('callInspectPayloadJson').textContent = 
                    "// System 2 Prefrontal LLM call bypassed.\n// Decision model handled action directly without cloud LLM token consumption.";

                const endoContainer = document.getElementById('callInspectEndocrineGauges');
                if (endoContainer) {
                    endoContainer.innerHTML = `<div style="color: #64748b; font-size: 0.70rem; grid-column: span 4;">Subconscious Reflex - Prefrontal LLM uninvoked.</div>`;
                }
            } else {
                const rawModel = llm.model || data.model || 'groq:qwen/qwen3.8-27b';
                document.getElementById('tabBadgeLlmModel').textContent = rawModel.replace('groq:', '');

                // System Instruction
                const sysPrompt = llm.system_instruction || data.prompt_system || 'System instructions not recorded.';
                document.getElementById('callInspectSystemPrompt').textContent = sysPrompt;

                // User Prompt & Forebrain Chain
                let userPrompt = llm.user_prompt || data.user_prompt || '';
                if (data.conversation_chain && data.conversation_chain.length > 0) {
                    const chainFormatted = data.conversation_chain.map(c => `[${(c.role || 'ROLE').toUpperCase()}]: ${typeof c.content === 'string' ? (c.content.length > 400 ? c.content.slice(0, 400) + '... (truncated)' : c.content) : JSON.stringify(c.content)}`).join('\n\n');
                    userPrompt = (userPrompt ? `// Active Turn User Prompt:\n${userPrompt}\n\n// Full Turn Conversation Chain:\n` : '') + chainFormatted;
                }
                if (!userPrompt) userPrompt = data.thought || 'User prompt not recorded.';
                document.getElementById('callInspectUserPrompt').textContent = userPrompt;

                // Verbatim Output
                const rawResp = llm.output || llm.raw_response || data.raw_response || data.thought || 'Response empty.';
                document.getElementById('callInspectRawResponse').textContent = rawResp;

                // Request Payload JSON
                const payload = llm.raw_payload || data.request_payload || { model: rawModel, prompt: sysPrompt };
                document.getElementById('callInspectPayloadJson').textContent = typeof payload === 'string' ? payload : JSON.stringify(payload, null, 2);

                // Endocrine Gauges & Felt States of Mind
                const endo = llm.endocrine_snapshot || data.telemetry_snapshot?.endocrine_snapshot || {};
                const chem = endo.chemicals || data.chemicals || llm.chemicals || data.telemetry_snapshot?.affect || {};
                const somList = endo.states_of_mind || endo.felt_state_of_mind || llm.felt_state_of_mind || [];

                const endoContainer = document.getElementById('callInspectEndocrineGauges');
                if (endoContainer) {
                    let somHtml = '';
                    if (somList && somList.length > 0) {
                        somHtml = `<div style="grid-column: span 4; margin-bottom: 6px; display: flex; flex-wrap: wrap; gap: 4px;">` +
                            somList.map(s => {
                                const lbl = s.name || s.label || s.state_key || s.key || 'State';
                                const pct = s.percentage !== undefined ? s.percentage : Math.round((s.weight || s.probability || 0) * 100);
                                const icon = s.icon ? `${s.icon} ` : '';
                                return `<span style="font-size: 0.65rem; background: rgba(56, 189, 248, 0.15); border: 1px solid rgba(56, 189, 248, 0.35); color: #7dd3fc; padding: 2px 6px; border-radius: 4px; font-weight: 600;">${icon}${lbl}: ${pct}%</span>`;
                            }).join('') +
                            `</div>`;
                    }

                    let sortedChems = Object.entries(chem)
                        .map(([k, v]) => [k, Number(v)])
                        .filter(([k, v]) => v > 0.01)
                        .sort((a, b) => b[1] - a[1]);

                    if (sortedChems.length === 0 && Object.keys(chem).length > 0) {
                        sortedChems = Object.entries(chem)
                            .map(([k, v]) => [k, Number(v)])
                            .sort((a, b) => b[1] - a[1])
                            .slice(0, 4);
                    }

                    if (sortedChems.length === 0 && !somHtml) {
                        endoContainer.innerHTML = `<div style="color: #64748b; font-size: 0.70rem; grid-column: span 4;">No active endocrine chemicals detected.</div>`;
                    } else {
                        const colorMap = {
                            curious: { fill: 'background: #f59e0b;', color: '#fbbf24' },
                            pride: { fill: 'background: #3b82f6;', color: '#60a5fa' },
                            equanimity: { fill: 'background: #10b981;', color: '#34d399' },
                            bonding: { fill: 'background: #a855f7;', color: '#c084fc' },
                            friction: { fill: 'background: #f97316;', color: '#fb923c' },
                            alarm: { fill: 'background: #ef4444;', color: '#f87171' },
                            fatigue: { fill: 'background: #64748b;', color: '#94a3b8' },
                            confusion: { fill: 'background: #eab308;', color: '#facc15' },
                            valence: { fill: 'background: #10b981;', color: '#34d399' },
                            arousal: { fill: 'background: #f59e0b;', color: '#fbbf24' },
                            trust: { fill: 'background: #a855f7;', color: '#c084fc' }
                        };

                        endoContainer.innerHTML = (somHtml || '') + sortedChems.map(([k, v]) => {
                            const cfg = colorMap[k.toLowerCase()] || { fill: 'background: #10b981;', color: '#38bdf8' };
                            const pct = Math.min(100, Math.round(v * 100));
                            return `
                                <div style="background: #090e1a; border: 1px solid #172033; padding: 0.35rem 0.55rem; border-radius: 4px;">
                                    <div style="display: flex; justify-content: space-between; font-size: 0.62rem; color: #94a3b8;">
                                        <span style="text-transform: capitalize; font-weight: 600; color: #e2e8f0;">${k}</span>
                                        <span style="font-family: 'JetBrains Mono', monospace; color: ${cfg.color}; font-weight: 700;">${v.toFixed(2)}</span>
                                    </div>
                                    <div class="neural-gauge-bar" style="height: 3px; margin-top: 3px; background: rgba(255,255,255,0.06);">
                                        <div style="height: 100%; border-radius: 2px; width: ${pct}%; ${cfg.fill}"></div>
                                    </div>
                                </div>
                            `;
                        }).join('');
                    }
                }

                // Check for episodic memory saved or consolidated this turn
                const memBox = document.getElementById('callInspectMemorySavedBox');
                const memDetails = document.getElementById('callInspectMemDetails');
                const memBadge = document.getElementById('callInspectMemActionBadge');
                const memSaved = data.memory_saved || llm.memory_saved || data.telemetry_snapshot?.memory_ingested;

                if (memBox && memDetails) {
                    if (memSaved && (memSaved.title || memSaved.memory_id)) {
                        memBox.style.display = 'block';
                        if (memBadge) memBadge.textContent = memSaved.action || 'CONSOLIDATED';
                        memDetails.textContent = 
                            `Title: "${memSaved.title}"\n` +
                            `Domain: ${memSaved.domain || 'EPISODIC'} | Mass (Ω): ${memSaved.affective_mass || memSaved.mass || 'N/A'} / 10.0 | Rumination Visits: ${memSaved.rumination_count || 1}\n` +
                            `State of Mind: ${memSaved.state_of_mind || 'N/A'}\n` +
                            `Causal Lesson: ${memSaved.causal_lessons || memSaved.causal_lesson || 'N/A'}\n` +
                            `Storage: MemoryVault SQLite (episodic_memories table)`;
                    } else {
                        memBox.style.display = 'none';
                    }
                }
            }

            // -------------------------------------------------------------
            // 3. HEADER BADGES & DEFAULT ACTIVE TAB ROUTING
            // -------------------------------------------------------------
            if (isLlmBypassed) {
                // Address Clarification, Proactive Proposal, or Passive Capture -> Default to Tab 1
                const rawModel = dec.model || 'Groq Llama 3.3 70B';
                const latency = dec.latency_ms || data.latency_ms || 0;
                document.getElementById('callInspectTypeBadge').textContent = dec.engine || 'Model';
                document.getElementById('callInspectModelBadge').textContent = `MODEL: ${rawModel}`;
                document.getElementById('callInspectLatencyBadge').innerHTML = `<i class="fa-solid fa-bolt me-1"></i>${latency} ms`;
                document.getElementById('callInspectStepText').textContent = `Subconscious Decision: [${dec.action || 'COMPLETED'}]`;

                window.switchCockpitTab('decision');
            } else {
                // Conversational Deliberation or Autonomous Heartbeat Monologue -> Default to Tab 2
                const rawModel = llm.model || data.model || 'groq:qwen/qwen3.8-27b';
                const latency = llm.latency_ms || data.latency_ms || 0;
                const stepText = (data.chain_step || llm.step) ? 
                    `Thought #${data.chain_step || llm.step} of ${data.chain_total_steps || llm.total_steps || 5}: ${data.topic || llm.topic || 'Inquiry'}` :
                    (llm.user_prompt ? llm.user_prompt.slice(0, 50) + '...' : (data.thought ? data.thought.slice(0, 50) + '...' : 'Conversation Turn'));

                document.getElementById('callInspectTypeBadge').textContent = llm.engine || 'Model';
                document.getElementById('callInspectModelBadge').textContent = `MODEL: ${rawModel}`;
                document.getElementById('callInspectLatencyBadge').innerHTML = `<i class="fa-solid fa-bolt me-1"></i>${latency} ms`;
                document.getElementById('callInspectStepText').textContent = stepText;

                window.switchCockpitTab('llm');
            }
        } catch (err) {
            console.error("Failed to load neural call inspector:", err);
            document.getElementById('callInspectStepText').textContent = 'Error loading call details.';
        }
    };

    window.closeNeuralCallInspector = function() {
        const modal = document.getElementById('neuralCallInspectModal');
        if (modal) {
            modal.classList.remove('active');
            modal.style.setProperty('display', 'none', 'important');
        }
    };

    window.copyCallPrompt = function() {
        let text = '';
        if (window._activeCockpitTab === 'decision') {
            const prompt = document.getElementById('decisionInspectPrompt')?.textContent || '';
            const inputs = document.getElementById('decisionInspectInputs')?.textContent || '';
            text = `=== DECISION MODEL PROMPT ===\n${prompt}\n\n=== ACOUSTIC & DIARIZATION INPUTS ===\n${inputs}`;
        } else if (window._activeCockpitTab === 'state_of_mind') {
            const dir = document.getElementById('somInspectDirective')?.textContent || '';
            const win = document.getElementById('somInspectWindow')?.textContent || '';
            text = `=== STATE-OF-MIND SYSTEM DIRECTIVE ===\n${dir}\n\n=== CONVERSATION WINDOW & CONTEXT STREAM ===\n${win}`;
        } else {
            const sys = document.getElementById('callInspectSystemPrompt')?.textContent || '';
            const user = document.getElementById('callInspectUserPrompt')?.textContent || '';
            text = `=== SYSTEM INSTRUCTION & SURFACED MEMORY ===\n${sys}\n\n=== USER PROMPT & CHAIN SEED ===\n${user}`;
        }
        if (navigator.clipboard) {
            navigator.clipboard.writeText(text);
            updateStatusBadge("Prompt Copied!", "badge-ready");
        }
    };

    window.copyCallPayload = function() {
        let text = '';
        if (window._activeCockpitTab === 'decision') {
            text = document.getElementById('decisionInspectPayload')?.textContent || '';
        } else if (window._activeCockpitTab === 'state_of_mind') {
            text = document.getElementById('somInspectOutput')?.textContent || '';
        } else {
            text = document.getElementById('callInspectPayloadJson')?.textContent || '';
        }
        if (navigator.clipboard) {
            navigator.clipboard.writeText(text);
            updateStatusBadge("Payload JSON Copied!", "badge-ready");
        }
    };

    window.copyCallResponse = function() {
        let text = '';
        if (window._activeCockpitTab === 'decision') {
            text = document.getElementById('decisionInspectResponse')?.textContent || '';
        } else if (window._activeCockpitTab === 'state_of_mind') {
            text = document.getElementById('somInspectOutput')?.textContent || '';
        } else {
            text = document.getElementById('callInspectRawResponse')?.textContent || '';
        }
        if (navigator.clipboard) {
            navigator.clipboard.writeText(text);
            updateStatusBadge("Response Copied!", "badge-ready");
        }
    };

    // Global ESC key closes modals
    window.addEventListener('keydown', (e) => {
        if (e.key === 'Escape') {
            window.closeMemory && window.closeMemory();
            window.closeNeuralCallInspector && window.closeNeuralCallInspector();
        }
    });

    searchInput?.addEventListener('input', debounce(() => {
        if (streamListMode === 'threads') {
            fetchAndRenderChains(currentChainId);
        } else {
            fetchAndRenderTraces(currentTraceId);
        }
    }, 250));
    catFilter?.addEventListener('change', () => {
        if (streamListMode === 'threads') {
            fetchAndRenderChains(currentChainId);
        } else {
            fetchAndRenderTraces(currentTraceId);
        }
    });

    // The mic is not started on load: push-to-talk is the default and Ambient Ear starts off.
    setTimeout(async () => {
        initTelemetrySSE();
        if (GUEST) return;      // her inner numbers, aims and memories are Master's view only
        refreshNow();
        refreshAspirations();
        refreshMemoryCount();
        setInterval(refreshNow, 5000);
        setInterval(refreshAspirations, 30000);
        setInterval(refreshMemoryCount, 60000);
    }, 1200);
});
