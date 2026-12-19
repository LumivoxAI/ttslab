// One native player; changing selection invalidates pending fetches and the queue.
window.listen = (() => {
    const channel = new BroadcastChannel('ttslab-playback');
    const audio = () => document.querySelector('audio');
    const label = () => document.querySelector('.playback-info');
    let pending, url;

    function stop() {
        pending?.abort();
        const player = audio();
        if (!player) return;
        player.onended = null;
        player.pause();
        player.removeAttribute('src');
        player.load();
        if (url) URL.revokeObjectURL(url);
        url = null;
        label().textContent = 'Остановлено';
    }
    channel.onmessage = stop;
    window.addEventListener('pagehide', stop);
    document.addEventListener('play', e => {
        if (e.target === audio()) channel.postMessage('stop');
    }, true);
    document.addEventListener('keydown', e => {
        if (e.repeat || e.altKey || e.ctrlKey || e.metaKey || e.target.closest('input,textarea,[contenteditable]')) return;
        if (e.code === 'KeyA' || e.code === 'KeyB') {
            document.querySelector('.listen-' + e.code.slice(-1))?.click();
        }
    });

    async function listen(stem, peer, next, source = false) {
        stop();
        if (!stem) return;
        pending = new AbortController();
        const {signal} = pending;
        label().textContent = 'Подготовка аудио…';
        try {
            const params = new URLSearchParams();
            if (peer && !source) params.set('peer', peer);
            if (source) params.set('source', 'true');
            const query = params.toString();
            const response = await fetch('/listen/' + stem + (query ? '?' + query : ''), {signal});
            if (!response.ok) throw Error();
            const blob = await response.blob();
            if (signal.aborted) return;
            const player = audio();
            url = URL.createObjectURL(blob);
            player.src = url;
            player.onended = next ? () => listen(next, peer && stem) : null;
            label().textContent = stem + ' · ' + (source ? 'исходник' : peer ? response.headers.get('X-Match') : 'оригинал');
            await player.play();
        } catch (error) {
            if (signal.aborted) return;
            if (error.name === 'NotAllowedError') label().textContent += ' · нажмите ▶ в плеере';
            else label().textContent = 'Не удалось воспроизвести запись. Проверьте историю.';
        }
    }
    return listen;
})();
