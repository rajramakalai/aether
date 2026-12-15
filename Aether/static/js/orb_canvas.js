/**
 * Affective Neural Orb - Canvas 2D Physics Engine
 * Lightweight, zero-dependency HTML5 Canvas component visualizing emotional vectors & audio energy.
 * Implements AFFECTIVE_NEURAL_ORB_UI_SPECIFICATION.md.
 */

class AffectiveNeuralOrb {
    constructor(canvasId) {
        this.canvas = document.getElementById(canvasId);
        if (!this.canvas) return;
        this.ctx = this.canvas.getContext('2d');

        // State parameters
        this.running = false;
        this.audioEnergy = 0.0;
        this.targetAudioEnergy = 0.0;
        this.bassEnergy = 0.0;
        this.midEnergy = 0.0;
        this.trebleEnergy = 0.0;
        this.targetBass = 0.0;
        this.targetMid = 0.0;
        this.targetTreble = 0.0;
        this.breathingTime = 0.0;
        this.breathingSpeed = 0.02;

        // Current color palette [inner, outer, glow]
        this.palette = {
            inner: [6, 182, 212],    // Cyan #06b6d4
            outer: [59, 130, 246],   // Electric Blue #3b82f6
            glow: [99, 102, 241]     // Indigo #6366f1
        };
        this.targetPalette = { ...this.palette };

        // Particle nodes
        this.particleCount = 100;
        this.particles = [];
        this.baseRadius = 65;
        this.turbulence = 1.0;

        // Vagal Relief Bloom & Chemical Kinetics
        this.vagalBloomRadius = 0;
        this.isVagalBlooming = false;
        this.dominantEmotions = [];
        this.iris = 1.0;          // 1 = fully open; the mind feed narrows it under emotional overload
        this.targetIris = 1.0;

        this._lastFrameAt = 0;
        this._rafId = null;
        this._lastWinWidth = window.innerWidth;
        this.initDimensions();
        this.initParticles();
        let resizeTimer = null;
        window.addEventListener('resize', () => {
            clearTimeout(resizeTimer);
            resizeTimer = setTimeout(() => {
                const wChanged = Math.abs(window.innerWidth - this._lastWinWidth) > 2;
                this._lastWinWidth = window.innerWidth;
                this.initDimensions();
                if (wChanged) this.initParticles();
            }, 150);
        }, { passive: true });
    }

    initDimensions() {
        const rect = this.canvas.getBoundingClientRect();
        const dpr = Math.min(window.devicePixelRatio || 1, 2);
        this.width = rect.width || 240;
        this.height = rect.height || 240;
        this.canvas.width = Math.round(this.width * dpr);
        this.canvas.height = Math.round(this.height * dpr);
        this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        this.centerX = this.width / 2;
        this.centerY = this.height / 2;
        this.baseRadius = Math.min(this.width, this.height) * 0.28;
    }

    initParticles() {
        this.particles = [];
        for (let i = 0; i < this.particleCount; i++) {
            const angle = Math.random() * Math.PI * 2;
            const dist = this.baseRadius * (0.6 + Math.random() * 0.7);
            this.particles.push({
                x: this.centerX + Math.cos(angle) * dist,
                y: this.centerY + Math.sin(angle) * dist,
                vx: (Math.random() - 0.5) * 0.8,
                vy: (Math.random() - 0.5) * 0.8,
                baseAngle: angle,
                baseDist: dist,
                size: 1.2 + Math.random() * 2.0
            });
        }
    }

    // ---- Live mind feed (mind v2): colour, motion and aperture come from the real chemistry ----
    static CHANNEL_RGB = {
        alarm: [168, 85, 247], anger: [239, 68, 68], friction: [249, 115, 22], fatigue: [100, 116, 139],
        pain: [244, 63, 94], sadness: [59, 130, 246], contrition: [99, 102, 241], sooth: [20, 184, 166],
        confusion: [234, 179, 8], equanimity: [56, 189, 248], pride: [251, 191, 36], curious: [132, 204, 22],
        bonding: [236, 72, 153]
    };
    static CHANNEL_KEY = { alarm: 'fear', sooth: 'relief', pride: 'joy' };   // names the particle physics knows
    static REST_RGB = [[56, 189, 248], [99, 102, 241], [20, 184, 166]];

    mindActive() {
        return performance.now() - (this.lastMindAt || -1e9) < 3000;
    }

    setMindState(snap) {
        if (!snap || !snap.chemicals) return;
        const C = AffectiveNeuralOrb;
        this.lastMindAt = performance.now();
        const raised = Object.keys(C.CHANNEL_RGB)
            .map(k => ({ k, r: Math.max(0, (snap.chemicals[k] ?? 0) - (snap.baseline?.[k] ?? 0)) }))
            .filter(e => e.r > 0.05)
            .sort((a, b) => b.r - a.r)
            .slice(0, 3);
        const picks = raised.map(e => C.CHANNEL_RGB[e.k]);
        for (const rest of C.REST_RGB) if (picks.length < 3) picks.push(rest);
        this.targetPalette = { inner: picks[0], outer: picks[1], glow: picks[2] };
        this.dominantEmotions = raised.length
            ? raised.map(e => ({ key: C.CHANNEL_KEY[e.k] || e.k, rgb: C.CHANNEL_RGB[e.k] }))
            : [];

        const ch = snap.chemicals;
        const arousal = Math.min(1, (ch.alarm || 0) + (ch.anger || 0) + (ch.friction || 0) + (ch.pain || 0)
            + 0.5 * Math.max(0, (ch.curious || 0) - 0.5));
        const calm = Math.max(0, (ch.equanimity || 0) - 0.5) + (ch.sooth || 0);
        this.breathingSpeed = Math.max(0.010, 0.016 + 0.05 * arousal - 0.01 * Math.min(1, calm));
        this.turbulence = Math.max(0.5, 0.8 + 1.8 * arousal - 0.3 * Math.min(1, calm));

        // The iris: overload narrows the whole orb to focus on the thought at hand.
        this.targetIris = 0.55 + 0.45 * (snap.iris?.aperture ?? 1);
        // Relief surge: a quick rise of sooth blooms the teal wave.
        if (this.prevSooth !== undefined && (ch.sooth || 0) - this.prevSooth > 0.08 && !this.isVagalBlooming) {
            this.isVagalBlooming = true; this.vagalBloomRadius = 10;
        }
        this.prevSooth = ch.sooth || 0;
        this.mindSnap = snap;
    }

    // Connects to the server's mind stream; falls back silently to the legacy archetype feed when it is off.
    connectMind(url = '/api/aether/mind-stream', onSnap = null, opts = {}) {
        if (!window.EventSource) return;
        this.disconnectMind();
        const es = new EventSource(url);
        es.onopen = () => {
            if (opts && typeof opts.onOpen === 'function') opts.onOpen();
        };
        es.onmessage = ev => {
            try {
                const snap = JSON.parse(ev.data);
                this.setMindState(snap);
                if (onSnap) onSnap(snap);
            } catch (e) { /* ignore a malformed frame */ }
        };
        es.onerror = () => {
            this.lastMindAt = -1e9;
            if (opts && typeof opts.onError === 'function') opts.onError();
        };
        this._mindStream = es;
    }

    disconnectMind() {
        if (this._mindStream) {
            try { this._mindStream.close(); } catch (e) {}
            this._mindStream = null;
        }
    }

    setAffectiveState(archetype, affect = {}) {
        if (this.mindActive()) return;     // the live mind feed owns the colours
        // Map archetype to color gradients & breathing frequencies
        switch (archetype) {
            case "DEEP_ARCHITECTURAL_FOCUS":
                this.targetPalette = {
                    inner: [6, 182, 212],    // Cyan
                    outer: [59, 130, 246],   // Blue
                    glow: [37, 99, 235]
                };
                this.breathingSpeed = 0.025;
                this.turbulence = 1.1;
                break;
            case "REFLECTIVE_HUMILITY":
                this.targetPalette = {
                    inner: [99, 102, 241],   // Deep Indigo
                    outer: [13, 148, 136],   // Slate Teal
                    glow: [79, 70, 229]
                };
                this.breathingSpeed = 0.015;
                this.turbulence = 0.8;
                break;
            case "ACTIVE_PERCEPTUAL_LISTENING":
                this.targetPalette = {
                    inner: [16, 185, 129],   // Emerald
                    outer: [132, 204, 22],   // Lime Glow
                    glow: [5, 150, 105]
                };
                this.breathingSpeed = 0.04;
                this.turbulence = 1.4;
                break;
            case "CURIOSITY_EXPLORATION":
                this.targetPalette = {
                    inner: [245, 158, 11],   // Amber
                    outer: [168, 85, 247],   // Rose Violet
                    glow: [217, 119, 6]
                };
                this.breathingSpeed = 0.035;
                this.turbulence = 1.5;
                break;
            case "DESK_EXECUTIVE_COMMAND":
                this.targetPalette = {
                    inner: [59, 130, 246],   // Royal Blue
                    outer: [16, 185, 129],   // Emerald
                    glow: [30, 58, 138]
                };
                this.breathingSpeed = 0.03;
                this.turbulence = 1.2;
                break;
            case "DIPLOMATIC_BOUNDARY":
                this.targetPalette = {
                    inner: [239, 68, 68],    // Crimson
                    outer: [234, 88, 12],    // Orange
                    glow: [185, 28, 28]
                };
                this.breathingSpeed = 0.06;
                this.turbulence = 2.0;
                break;
            case "ALERT_DEFENSIVE_VIGILANCE":
                this.targetPalette = {
                    inner: [220, 38, 38],    // Blood Scarlet
                    outer: [124, 58, 237],   // High-Voltage Violet
                    glow: [185, 28, 28]
                };
                this.breathingSpeed = 0.07;
                this.turbulence = 2.4;
                break;
            case "CATHARTIC_RELIEF":
            case "COLLEGIAL_WARMTH":
                this.targetPalette = {
                    inner: [20, 184, 166],   // Soft Teal
                    outer: [254, 243, 199],  // Warm Pearl
                    glow: [13, 148, 136]
                };
                this.breathingSpeed = 0.012; // Deep relief breath
                this.turbulence = 0.6;       // Smooth laminar
                break;
            default:
                this.targetPalette = {
                    inner: [6, 182, 212],
                    outer: [59, 130, 246],
                    glow: [99, 102, 241]
                };
                this.breathingSpeed = 0.02;
                this.turbulence = 1.0;
        }
    }

    setDominantEmotions(topEmotions) {
        if (!topEmotions || topEmotions.length === 0 || this.mindActive()) return;
        this.dominantEmotions = topEmotions;

        // Inside Out Blending:
        // Top 1 sets inner core
        const e1 = topEmotions[0];
        // Top 2 sets outer shell
        const e2 = topEmotions.length > 1 ? topEmotions[1] : topEmotions[0];
        // Top 3 sets glow corona
        const e3 = topEmotions.length > 2 ? topEmotions[2] : e2;

        this.targetPalette = {
            inner: e1.rgb,
            outer: e2.rgb,
            glow: e3.rgb
        };

        // Modulate turbulence & breathing physics based on dominant emotion
        if (e1.key === 'anger') {
            this.breathingSpeed = 0.055;
            this.turbulence = 2.4; // Aggressive flame jitter
        } else if (e1.key === 'fear') {
            this.breathingSpeed = 0.065;
            this.turbulence = 2.6; // Tachycardic shudder
        } else if (e1.key === 'sadness') {
            this.breathingSpeed = 0.012;
            this.turbulence = 0.5; // Heavy weeping drift
        } else if (e1.key === 'joy') {
            this.breathingSpeed = 0.038;
            this.turbulence = 1.3; // Radiant sunburst
        } else if (e1.key === 'relief') {
            this.breathingSpeed = 0.015;
            this.turbulence = 0.7; // Gentle serene wave
        } else {
            this.breathingSpeed = 0.025;
            this.turbulence = 1.0;
        }
    }

    setAudioEnergy(energy) {
        // Clamped between 0.0 and 1.5 (monoband fallback)
        this.targetAudioEnergy = Math.min(1.5, Math.max(0.0, energy));
        this.targetBass = this.targetAudioEnergy;
        this.targetMid = this.targetAudioEnergy;
        this.targetTreble = this.targetAudioEnergy;
    }

    setMultiBandAudio(bass, mid, treble) {
        // Multi-band acoustic physics (Section 7)
        this.targetBass = Math.min(2.0, Math.max(0.0, bass));
        this.targetMid = Math.min(2.0, Math.max(0.0, mid));
        this.targetTreble = Math.min(2.0, Math.max(0.0, treble));
        this.targetAudioEnergy = Math.min(1.8, (this.targetBass * 0.5 + this.targetMid * 0.3 + this.targetTreble * 0.2));
    }

    interpolatePalette() {
        const lerp = (a, b, t) => a + (b - a) * t;
        for (const key of ['inner', 'outer', 'glow']) {
            for (let i = 0; i < 3; i++) {
                this.palette[key][i] = Math.round(lerp(this.palette[key][i], this.targetPalette[key][i], 0.06));
            }
        }
    }

    render(now = performance.now()) {
        if (!this.running) return;
        if (document.hidden) {
            this._rafId = requestAnimationFrame(t => this.render(t));
            return;
        }
        // Cap render loop at 30 fps
        if (now - this._lastFrameAt < 33) {
            this._rafId = requestAnimationFrame(t => this.render(t));
            return;
        }
        this._lastFrameAt = now;
        this._drawFrame(false);
        this._rafId = requestAnimationFrame(t => this.render(t));
    }

    renderOnce() {
        // Draw one static frame (e.g. under prefers-reduced-motion), snapping palette immediately
        this.palette = {
            inner: [...this.targetPalette.inner],
            outer: [...this.targetPalette.outer],
            glow: [...this.targetPalette.glow],
        };
        this.iris = this.targetIris;
        this._drawFrame(true);
    }

    _drawFrame(isStatic = false) {
        this.ctx.clearRect(0, 0, this.width, this.height);
        this.interpolatePalette();

        // Audio energy smooth damping (multi-band)
        this.audioEnergy += (this.targetAudioEnergy - this.audioEnergy) * 0.2;
        this.bassEnergy += (this.targetBass - this.bassEnergy) * 0.25;
        this.midEnergy += (this.targetMid - this.midEnergy) * 0.22;
        this.trebleEnergy += (this.targetTreble - this.trebleEnergy) * 0.28;
        if (!isStatic) this.breathingTime += this.breathingSpeed;

        const breathe = Math.sin(this.breathingTime) * 6;
        // Bass drives core radial expansion & rhythm pulses
        this.iris += (this.targetIris - this.iris) * (this.targetIris < this.iris ? 0.12 : 0.02);   // closes fast, reopens slowly
        const effectiveRadius = (this.baseRadius + breathe + (this.bassEnergy * 28) + (this.audioEnergy * 8)) * this.iris;

        // 1. Draw Core Ambient Corona Glow
        const grad = this.ctx.createRadialGradient(
            this.centerX, this.centerY, effectiveRadius * 0.2,
            this.centerX, this.centerY, effectiveRadius * (1.6 + this.midEnergy * 0.25)
        );
        const [r1, g1, b1] = this.palette.inner;
        const [r2, g2, b2] = this.palette.outer;
        const [rg, gg, bg] = this.palette.glow;

        const innerAlpha = Math.min(1.0, 0.85 + this.midEnergy * 0.15);
        grad.addColorStop(0, `rgba(${r1}, ${g1}, ${b1}, ${innerAlpha})`);
        grad.addColorStop(0.5, `rgba(${r2}, ${g2}, ${b2}, 0.35)`);
        grad.addColorStop(1, `rgba(${rg}, ${gg}, ${bg}, 0.0)`);

        this.ctx.fillStyle = grad;
        this.ctx.beginPath();
        this.ctx.arc(this.centerX, this.centerY, effectiveRadius * 1.6, 0, Math.PI * 2);
        this.ctx.fill();

        // 2. Update and Connect Particles
        const isSadness = this.dominantEmotions.length > 0 && this.dominantEmotions[0].key === 'sadness';
        const isJoy = this.dominantEmotions.length > 0 && this.dominantEmotions[0].key === 'joy';
        const isAnger = this.dominantEmotions.length > 0 && this.dominantEmotions[0].key === 'anger';

        for (let i = 0; i < this.particles.length; i++) {
            const p = this.particles[i];

            // Inside Out particle coloration across top dominant emotions
            let pR = r1, pG = g1, pB = b1;
            if (this.dominantEmotions && this.dominantEmotions.length > 1) {
                const emChoice = this.dominantEmotions[i % Math.min(this.dominantEmotions.length, 3)];
                pR = emChoice.rgb[0];
                pG = emChoice.rgb[1];
                pB = emChoice.rgb[2];
            }

            // Spring force towards radial target
            let targetX = this.centerX + Math.cos(p.baseAngle + this.breathingTime * 0.4) * (p.baseDist * this.iris + this.bassEnergy * 22);
            let targetY = this.centerY + Math.sin(p.baseAngle + this.breathingTime * 0.4) * (p.baseDist * this.iris + this.bassEnergy * 22);

            if (isSadness) {
                targetY += 12; // Melancholic downward gravitational drift
            } else if (isJoy) {
                p.baseAngle += 0.008; // Joyful rotational acceleration
            }

            let fx = (targetX - p.x) * 0.05 * this.turbulence;
            let fy = (targetY - p.y) * 0.05 * this.turbulence;

            if (isAnger) {
                fx += (Math.random() - 0.5) * 1.8;
                fy += (Math.random() - 0.5) * 1.8; // Aggressive fire embers
            }

            // Treble jitter: high percussion / cymbals cause sparkling particle vibration
            if (this.trebleEnergy > 0.1) {
                fx += (Math.random() - 0.5) * this.trebleEnergy * 2.2;
                fy += (Math.random() - 0.5) * this.trebleEnergy * 2.2;
            }

            p.vx = (p.vx + fx) * 0.92;
            p.vy = (p.vy + fy) * 0.92;

            p.x += p.vx;
            p.y += p.vy;

            // Draw particle in its Inside Out color (scaled with treble brightness)
            const pSize = p.size + (this.trebleEnergy * 0.8);
            this.ctx.fillStyle = `rgba(${pR}, ${pG}, ${pB}, 0.95)`;
            this.ctx.beginPath();
            this.ctx.arc(p.x, p.y, pSize, 0, Math.PI * 2);
            this.ctx.fill();

        }

        // Batch proximity tendrils into 3 alpha buckets using squared distances (zero Math.sqrt)
        const maxDist = 42 + (this.midEnergy * 15);
        const maxDistSq = maxDist * maxDist;
        const cutHigh = maxDistSq * 0.25;
        const cutMid = maxDistSq * 0.60;
        const eLow = [], eMid = [], eHigh = [];
        for (let i = 0; i < this.particles.length; i++) {
            const p = this.particles[i];
            for (let j = i + 1; j < this.particles.length; j++) {
                const p2 = this.particles[j];
                const dx = p.x - p2.x;
                const dy = p.y - p2.y;
                const d2 = dx * dx + dy * dy;
                if (d2 < maxDistSq) {
                    if (d2 < cutHigh) eHigh.push(p.x, p.y, p2.x, p2.y);
                    else if (d2 < cutMid) eMid.push(p.x, p.y, p2.x, p2.y);
                    else eLow.push(p.x, p.y, p2.x, p2.y);
                }
            }
        }
        const baseA = 0.35 + this.midEnergy * 0.3;
        this.ctx.lineWidth = 0.8 + (this.midEnergy * 0.4);
        const edgeBuckets = [
            [eLow, baseA * 0.22],
            [eMid, baseA * 0.52],
            [eHigh, baseA * 0.82],
        ];
        for (const [arr, alpha] of edgeBuckets) {
            if (!arr.length) continue;
            this.ctx.strokeStyle = `rgba(${r2}, ${g2}, ${b2}, ${alpha.toFixed(3)})`;
            this.ctx.beginPath();
            for (let k = 0; k < arr.length; k += 4) {
                this.ctx.moveTo(arr[k], arr[k + 1]);
                this.ctx.lineTo(arr[k + 2], arr[k + 3]);
            }
            this.ctx.stroke();
        }

        // 3. Render Vagal Relief Bloom Shockwave if triggered
        if (this.isVagalBlooming) {
            this.vagalBloomRadius += 2.5;
            const progress = this.vagalBloomRadius / 140.0;
            const bloomAlpha = Math.max(0.0, 1.0 - progress) * 0.75;
            
            this.ctx.save();
            this.ctx.strokeStyle = `rgba(20, 184, 166, ${bloomAlpha})`; // Teal emerald wave
            this.ctx.lineWidth = 3.5 * (1.0 - progress);
            this.ctx.beginPath();
            this.ctx.arc(this.centerX, this.centerY, this.vagalBloomRadius, 0, Math.PI * 2);
            this.ctx.stroke();
            this.ctx.restore();

            if (this.vagalBloomRadius > 140) {
                this.isVagalBlooming = false;
                this.vagalBloomRadius = 0;
            }
        }

    }

    triggerVagalBloom() {
        this.isVagalBlooming = true;
        this.vagalBloomRadius = 10;
        this.setAffectiveState("CATHARTIC_RELIEF");
    }

    start() {
        if (!this.running) {
            this.running = true;
            this._lastFrameAt = 0;
            this._rafId = requestAnimationFrame(t => this.render(t));
        }
    }

    stop() {
        this.running = false;
        if (this._rafId) {
            cancelAnimationFrame(this._rafId);
            this._rafId = null;
        }
    }
}
