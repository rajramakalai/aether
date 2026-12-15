// Master can share his screen with Aether, the way OpenClicky sees it: a frame goes with each of his turns, and only
// while he is sharing. The browser asks him which screen, and shows that it is being shared. The picture is not kept.
(function () {
    const MAX_WIDTH = 1600;     // text on screen still has to be readable
    const QUALITY = 0.7;
    let stream = null;
    let video = null;

    function render() {
        const btn = document.getElementById('screenShareBtn');
        if (!btn) return;
        btn.innerHTML = `<i class="fa-solid fa-display"></i> Screen: ${stream ? 'SHARED' : 'OFF'}`;
        btn.style.color = stream ? '#34d399' : '#94a3b8';
    }

    function stop() {
        if (stream) stream.getTracks().forEach(t => t.stop());
        stream = null;
        video = null;
        render();
    }

    async function start() {
        stream = await navigator.mediaDevices.getDisplayMedia({ video: { cursor: 'always' }, audio: false });
        stream.getVideoTracks()[0].addEventListener('ended', stop);     // the browser's own "stop sharing"
        video = document.createElement('video');
        video.muted = true;
        video.srcObject = stream;
        await video.play();
        render();
    }

    // The screen as it is now, as a data: URL, or null when he is not sharing.
    function frame() {
        if (!video || !video.videoWidth) return null;
        const scale = Math.min(1, MAX_WIDTH / video.videoWidth);
        const canvas = document.createElement('canvas');
        canvas.width = Math.round(video.videoWidth * scale);
        canvas.height = Math.round(video.videoHeight * scale);
        canvas.getContext('2d').drawImage(video, 0, 0, canvas.width, canvas.height);
        return canvas.toDataURL('image/jpeg', QUALITY);
    }

    window.aetherScreen = { frame };

    document.addEventListener('DOMContentLoaded', () => {
        const btn = document.getElementById('screenShareBtn');
        if (!btn) return;
        btn.addEventListener('click', () => {
            if (stream) stop();
            else start().catch(() => stop());   // he chose not to share
        });
        render();
    });
})();
