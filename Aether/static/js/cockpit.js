/**
 * The cockpit: layout and motion only. Conversation, voice and data stay in aether_client.js; this watches what that code
 * puts on the page. The colour and the state shown come from her real feeling and turn, never from a timer.
 */
(() => {
    const root = document.documentElement;
    const calm = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    const $ = (id) => document.getElementById(id);

    // ---- How much to show: the viewer's pick, remembered in this browser ----------------------------------
    const picks = [...document.querySelectorAll('[data-density-pick]')];
    const paintDensity = () => {
        const current = root.dataset.density;
        picks.forEach((b, i) => {
            const on = b.dataset.densityPick === current;
            b.setAttribute('aria-checked', on);
            if (on) document.querySelector('.density').style.setProperty('--thumb', i);
        });
    };
    picks.forEach((b) => b.addEventListener('click', () => {
        const apply = () => { root.dataset.density = b.dataset.densityPick; paintDensity(); };
        try { localStorage.setItem('aetherDensity', b.dataset.densityPick); } catch (e) {}
        if (document.startViewTransition && !calm) document.startViewTransition(apply);
        else apply();
    }));
    paintDensity();

    // ---- The orb follows its box as the layout changes ------------------------------------------------------
    const orbBox = document.querySelector('.orb-wrap');
    let resizing = 0;
    new ResizeObserver(() => {
        cancelAnimationFrame(resizing);
        resizing = requestAnimationFrame(() => window.dispatchEvent(new Event('resize')));
    }).observe(orbBox);

    // ---- Her turn, read from what the client already shows ----------------------------------------------------
    const badge = $('aetherStatusBadge');
    const paintState = () => {
        const speaking = $('voiceModulatedBadge').classList.contains('active');
        const listening = $('micToggleBtn').classList.contains('btn-mic-active');
        const thinking = badge.classList.contains('badge-processing');
        root.dataset.state = speaking ? 'speaking' : listening ? 'listening' : thinking ? 'thinking' : 'idle';
    };
    const stateWatch = new MutationObserver(paintState);
    [badge, $('voiceModulatedBadge'), $('micToggleBtn')].forEach((el) => stateWatch.observe(el, { attributes: true, attributeFilter: ['class'] }));

    // ---- Her feeling colours the page; the bars slide instead of jumping --------------------------------------
    const list = $('dominantEmotionsList');
    let lastFeeling = null;
    const store = {
        get: (k) => { try { return localStorage.getItem(k); } catch (e) { return null; } },
        set: (k, v) => { try { localStorage.setItem(k, v); } catch (e) {} },
    };
    const paintMood = () => {
        const follow = store.get('aetherMoodFollow') !== 'off';
        if (follow && lastFeeling) {
            root.style.setProperty('--feeling', lastFeeling);
            store.set('aetherMood', lastFeeling);
        } else {
            root.style.removeProperty('--feeling');     // the theme's own accent
            store.set('aetherMood', '');
        }
    };
    const widths = new Map();
    const paintFeeling = () => {
        const items = [...list.querySelectorAll('.emotion-bar-item')];
        const first = items[0]?.querySelector('.emotion-fill');
        if (first?.style.backgroundColor) {
            lastFeeling = first.style.backgroundColor;
            paintMood();
        }
        const seen = new Map();
        items.forEach((item) => {
            const name = item.querySelector('.emotion-bar-labels span')?.textContent || '';
            const fill = item.querySelector('.emotion-fill');
            if (!fill) return;
            const target = fill.style.width;
            seen.set(name, target);
            if (calm) return;
            fill.style.transition = 'none';
            fill.style.width = widths.get(name) || '0%';
            requestAnimationFrame(() => requestAnimationFrame(() => {
                fill.style.transition = '';
                fill.style.width = target;
            }));
        });
        widths.clear();
        seen.forEach((v, k) => widths.set(k, v));
    };
    new MutationObserver(paintFeeling).observe(list, { childList: true });
    paintFeeling();     // she may already have been drawn; a calm feeling may not change for a long time
    window.addEventListener('load', paintFeeling);

    // ---- Her words arrive word by word (once, and only hers) ---------------------------------------------------
    const WORD_MS = 16, MAX_DELAY_MS = 800;
    const revealWords = (body) => {
        body.dataset.revealed = '1';
        const walker = document.createTreeWalker(body, NodeFilter.SHOW_TEXT);
        const nodes = [];
        while (walker.nextNode()) if (!walker.currentNode.parentElement.closest('pre, code')) nodes.push(walker.currentNode);
        let i = 0;
        nodes.forEach((node) => {
            if (!node.textContent.trim()) return;
            const frag = document.createDocumentFragment();
            node.textContent.split(/(\s+)/).forEach((part) => {
                if (!part) return;
                if (!part.trim()) { frag.append(part); return; }
                const w = document.createElement('span');
                w.className = 'word';
                w.style.animationDelay = `${Math.min(i++ * WORD_MS, MAX_DELAY_MS)}ms`;
                w.textContent = part;
                frag.append(w);
            });
            node.replaceWith(frag);
        });
    };
    const chat = $('chatContainer');
    if (!calm) new MutationObserver(() => {
        chat.querySelectorAll('.answer-body:not([data-revealed])').forEach(revealWords);
    }).observe(chat, { childList: true, subtree: true });

    // ---- Lenis on the panes that scroll by wheel. Touch stays native; modals are outside these panes -----------
    if (!calm && window.Lenis && matchMedia('(pointer: fine)').matches) {
        const lenises = ['paneMind', 'paneAims', 'chatContainer'].map((id) => new Lenis({
            wrapper: $(id), content: $(id), lerp: 0.14, wheelMultiplier: 0.9, gestureOrientation: 'vertical',
        }));
        const frame = (t) => { lenises.forEach((l) => l.raf(t)); requestAnimationFrame(frame); };
        requestAnimationFrame(frame);
    }

    // ---- A soft light follows the pointer across panels ----------------------------------------------------------
    if (!calm && matchMedia('(hover: hover)').matches) {
        $('stage').addEventListener('pointermove', (e) => {
            const panel = e.target.closest('.panel, .message-content');
            if (!panel) return;
            const r = panel.getBoundingClientRect();
            panel.style.setProperty('--mx', `${e.clientX - r.left}px`);
            panel.style.setProperty('--my', `${e.clientY - r.top}px`);
        }, { passive: true });
    }

    // ---- Colour themes: every page reads the same choice ----------------------------------------------------
    const THEMES = [['midnight', 'Midnight', '#12151d', '#7c8cff'], ['ember', 'Ember', '#1b1511', '#e8a15b'], ['moss', 'Moss', '#111a15', '#79c99c'],
                     ['ocean', 'Ocean', '#0c1924', '#54c0da'], ['plum', 'Plum', '#1a1221', '#c58be0'], ['paper', 'Paper', '#fbf9f4', '#5660c4']];
    const picker = $('themePicker');
    THEMES.forEach(([key, name, ground, accent]) => {
        const b = document.createElement('button');
        b.type = 'button';
        b.setAttribute('role', 'radio');
        b.dataset.theme = key;
        b.innerHTML = `<i style="background: linear-gradient(135deg, ${ground} 50%, ${accent} 50%)"></i>${name}`;
        b.addEventListener('click', () => {
            store.set('aetherTheme', key);
            root.dataset.theme = key;
            paintThemes();
        });
        picker.append(b);
    });
    const paintThemes = () => [...picker.children].forEach((b) => b.setAttribute('aria-checked', b.dataset.theme === root.dataset.theme));
    paintThemes();
    const follow = $('moodFollow');
    follow.checked = store.get('aetherMoodFollow') !== 'off';
    follow.addEventListener('change', () => {
        store.set('aetherMoodFollow', follow.checked ? 'on' : 'off');
        paintMood();
    });

    // ---- Trace panels fold, leaving their room to the others ----------------------------------------------------
    document.addEventListener('click', (e) => {
        const head = e.target.closest('.trace-panel-head');
        if (head) head.parentElement.classList.toggle('closed');
    });

    // ---- Controls drawer -----------------------------------------------------------------------------------------
    const drawer = $('controlsDrawer'), opener = $('controlsOpenBtn');
    const setDrawer = (open) => {
        root.toggleAttribute('data-drawer', open);
        drawer.inert = !open;
        opener.setAttribute('aria-expanded', open);
        (open ? $('controlsCloseBtn') : opener).focus();
    };
    opener.addEventListener('click', () => setDrawer(true));
    $('controlsCloseBtn').addEventListener('click', () => setDrawer(false));
    $('controlsScrim').addEventListener('click', () => setDrawer(false));
    window.addEventListener('keydown', (e) => {
        if (e.key === 'Escape' && root.hasAttribute('data-drawer')) setDrawer(false);
    });

    // ---- Phone: swipe between sections, tabs follow ----------------------------------------------------------------
    const tabs = [...document.querySelectorAll('[data-pane-target]')];
    tabs.forEach((t) => t.addEventListener('click', () => {
        $(t.dataset.paneTarget).scrollIntoView({ behavior: calm ? 'auto' : 'smooth', inline: 'start', block: 'nearest' });
    }));
    const stage = $('stage');
    const paintTab = () => {
        const at = Math.round(stage.scrollLeft / Math.max(stage.clientWidth, 1));
        tabs.forEach((t, i) => t.classList.toggle('on', i === at));
    };
    stage.addEventListener('scroll', paintTab, { passive: true });
    window.addEventListener('resize', paintTab);
    paintTab();
})();
