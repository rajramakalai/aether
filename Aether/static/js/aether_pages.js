/** Her other pages: the colour of her feeling as the cockpit last saw it in this browser, and smooth wheel scrolling. */
(() => {
    const root = document.documentElement;
    const paint = (colour) => { if (colour) root.style.setProperty('--feeling', colour); else root.style.removeProperty('--feeling'); };
    try { paint(localStorage.getItem('aetherMood')); } catch (e) {}
    window.addEventListener('storage', (e) => {
        if (e.key === 'aetherMood') paint(e.newValue);
        if (e.key === 'aetherTheme') root.dataset.theme = e.newValue || 'midnight';
    });

    const calm = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    if (calm || !window.Lenis || !matchMedia('(pointer: fine)').matches) return;
    // Inner life's two lists and Curiosity's side panel scroll by wheel; the tree keeps its own wheel for zooming.
    const panes = [...document.querySelectorAll('.page-mind .list, .page-curiosity aside')];
    const lenises = panes.map((el) => new Lenis({ wrapper: el, content: el, lerp: 0.14, wheelMultiplier: 0.9 }));
    if (document.body.classList.contains('page-asks')) lenises.push(new Lenis({ lerp: 0.14, wheelMultiplier: 0.9 }));
    const frame = (t) => { lenises.forEach((l) => l.raf(t)); requestAnimationFrame(frame); };
    requestAnimationFrame(frame);
})();
