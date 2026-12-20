// Shared native playback; invalidate in-flight fetches whenever the selection changes.
window.listen = (() => {
  const channel = new BroadcastChannel("ttslab-playback");
  const tab = crypto.randomUUID ? crypto.randomUUID() : `${Date.now()}-${Math.random()}`;
  const audio = () => document.querySelector("audio");
  const label = () => document.querySelector(".playback-info");
  let pending = null;
  let url = null;

  function stop(message = true) {
    pending?.abort();
    pending = null;
    const player = audio();
    if (player) {
      player.onended = null;
      player.pause();
      player.removeAttribute("src");
      player.load();
    }
    if (url) URL.revokeObjectURL(url);
    url = null;
    if (message && label()) label().textContent = "Остановлено";
  }

  channel.onmessage = (event) => {
    if (event.data?.type === "stop" && event.data.source !== tab) stop();
  };
  window.addEventListener("pagehide", () => stop(false));
  document.addEventListener("play", (event) => {
    if (event.target === audio()) {
      channel.postMessage({ type: "stop", source: tab });
    }
  }, true);
  document.addEventListener("keydown", (event) => {
    if (
      event.repeat || event.altKey || event.ctrlKey || event.metaKey ||
      (event.target instanceof Element &&
        event.target.closest("input,textarea,select,[contenteditable]"))
    ) return;
    if (event.code === "KeyA" || event.code === "KeyB") {
      document.querySelector(".listen-" + event.code.slice(-1))?.click();
    }
  });

  async function listen(stem, peer, next, source = false) {
    stop(false);
    if (!stem) {
      if (label()) label().textContent = "Остановлено";
      return;
    }
    pending = new AbortController();
    const request = pending;
    const { signal } = request;
    if (label()) label().textContent = "Подготовка аудио…";
    try {
      const params = new URLSearchParams();
      if (peer && !source) params.set("peer", peer);
      if (source) params.set("source", "true");
      const query = params.toString();
      const response = await fetch(
        "/listen/" + encodeURIComponent(stem) + (query ? "?" + query : ""),
        { signal },
      );
      if (!response.ok) throw Error();
      const blob = await response.blob();
      if (signal.aborted || pending !== request) return;
      const player = audio();
      url = URL.createObjectURL(blob);
      player.src = url;
      player.onended = next ? () => listen(next, peer && stem) : null;
      if (label()) {
        label().textContent = stem + " · " +
          (source ? "исходник" : peer ? response.headers.get("X-Match") : "оригинал");
      }
      await player.play();
    } catch (error) {
      if (signal.aborted || pending !== request) return;
      if (error.name === "NotAllowedError") {
        label().textContent += " · нажмите ▶ в плеере";
      } else label().textContent = "Не удалось воспроизвести запись. Проверьте историю.";
    }
  }
  return listen;
})();
