(() => {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const owner = crypto.randomUUID();
  let defaults = {},
    options = {},
    previousBackend = "Silero",
    lastState,
    previewVersion = 0,
    pollTimer,
    pingTimer,
    reconnectTimer,
    socket,
    sessionReady = false,
    pageClosing = false,
    lastHistorySignature = "",
    lastLoadedSignature = "",
    editRevision = 0,
    plainSileroSelection = null,
    operationError = "",
    pending = false;
  const prep = {
    Silero: {
      normalize_text: false,
      stress: "auto",
      rules: true,
      domain: "",
      user: "",
    },
    Qwen: {
      normalize_text: false,
      stress: "auto",
      rules: false,
      domain: "",
      user: "",
    },
    "Qwen VoiceDesign": { normalize_text: false, stress: "auto", rules: false, domain: "", user: "" },
    "Fish Speech 1.5": { normalize_text: false, stress: "auto", rules: false, domain: "", user: "" },
    F5: {
      normalize_text: true,
      stress: "ruaccent",
      rules: true,
      domain: "",
      user: "",
    },
  };
  const themeKey = "lumivox.theme";
  const themes = ["auto", "light", "dark"];
  function applyTheme() {
    const selected = localStorage.getItem(themeKey) || "auto";
    const dark = selected === "dark" ||
      (selected === "auto" &&
        matchMedia("(prefers-color-scheme: dark)").matches);
    document.documentElement.dataset.theme = dark ? "dark" : "light";
    const name = { auto: "авто", light: "светлая", dark: "тёмная" }[selected];
    $("theme").textContent = `Тема: ${name}`;
    $("theme").setAttribute("aria-label", `Тема: ${name}`);
  }
  $("theme").onclick = () => {
    const current = localStorage.getItem(themeKey) || "auto";
    localStorage.setItem(
      themeKey,
      themes[(themes.indexOf(current) + 1) % themes.length],
    );
    applyTheme();
  };
  matchMedia("(prefers-color-scheme: dark)").addEventListener?.(
    "change",
    () => {
      if ((localStorage.getItem(themeKey) || "auto") === "auto") applyTheme();
    },
  );
  applyTheme();
  const esc = (s) =>
    String(s ?? "").replace(
      /[&<>"']/g,
      (c) => ({
        "&": "&amp;",
        "<": "&lt;",
        ">": "&gt;",
        '"': "&quot;",
        "'": "&#39;",
      }[c]),
    );
  async function api(url, body, method = "POST") {
    const r = await fetch(url, {
      method,
      headers: body ? { "Content-Type": "application/json" } : {},
      body: body ? JSON.stringify(body) : undefined,
    });
    let result;
    try {
      result = await r.json();
    } catch {}
    if (!r.ok) {
      throw Error(
        typeof result?.detail === "string" ? result.detail : `Запрос не выполнен (${r.status})`,
      );
    }
    return result;
  }
  const bool = (id) => $(id).checked;
  const num = (id) => {
    const v = $(id).value;
    return v === "" ? null : Number(v);
  };
  const chosen = (id) => $(id).value;
  function settings(preview = false) {
    const selectedBackend = chosen("backend"),
      backend = selectedBackend === "Fish Speech 1.5" ? "fish" : selectedBackend.toLowerCase(),
      common = {
        normalize_text: bool("normalize"),
        pronunciation: {
          stress: chosen("stress"),
          rules: bool("pronunciation"),
          domain: $("domain-rules").value,
          user: $("user-rules").value,
        },
      };
    if (backend === "silero") {
      if (!preview && bool("rvc-enabled") && !chosen("rvc-voice")) {
        throw Error(
          options.rvc_error || "Выберите голос RVC или явно отключите RVC.",
        );
      }
      return {
        backend,
        ru_path: chosen("ru-path"),
        english_path: chosen("en-path") || "",
        device: chosen("device"),
        ru_voice: chosen("ru-voice"),
        en_voice: chosen("en-voice"),
        warmup: bool("warm"),
        rvc_voice: bool("rvc-enabled") ? chosen("rvc-voice") : null,
        rvc_pitch: num("rvc-pitch"),
        rvc_index_rate: num("rvc-index"),
        rvc_protect: num("rvc-protect"),
        rvc_precision: chosen("rvc-precision"),
        max_chars: num("limit"),
        ...common,
      };
    }
    if (backend === "fish") {
      return { backend, device: chosen("fish-device"), max_chars: num("fish-limit") };
    }
    if (backend === "qwen voicedesign") {
      return { backend: "qwen-voice-design", instruct: $("vd-instruct").value.trim(), max_chars: num("vd-limit") };
    }
    if (backend === "f5") {
      return {
        backend,
        model: chosen("f5-model"),
        reference: chosen("f5-reference"),
        device: chosen("f5-device"),
        max_chars: num("f5-limit"),
        ...common,
      };
    }
    return {
      backend,
      model_path: chosen("q-model"),
      reference: chosen("q-reference"),
      max_chars: num("q-limit"),
      frames: num("frames"),
      non_streaming_mode: bool("full"),
      warmup: bool("q-warm"),
      ...common,
    };
  }
  function generation() {
    if (chosen("backend") === "F5") {
      return {
        seed: num("f5-seed"),
        speed: num("f5-speed"),
        steps: num("f5-steps"),
      };
    }
    if (chosen("backend") === "Fish Speech 1.5") {
      return {
        seed: bool("fish-auto-seed") ? crypto.getRandomValues(new Uint32Array(1))[0] : num("fish-seed"),
        temperature: num("fish-temperature"),
        top_p: num("fish-top-p"),
        repetition_penalty: num("fish-repetition"),
      };
    }
    if (chosen("backend") === "Qwen VoiceDesign") {
      return {
        seed: bool("vd-auto-seed") ? crypto.getRandomValues(new Uint32Array(1))[0] : num("vd-seed"),
        temperature: num("vd-temperature"), top_k: num("vd-top-k"), top_p: num("vd-top-p"),
        do_sample: bool("vd-do-sample"), repetition_penalty: num("vd-repetition"),
      };
    }
    if (chosen("backend") === "Qwen") {
      return {
        seed: bool("auto-seed") ? crypto.getRandomValues(new Uint32Array(1))[0] : num("seed"),
        temperature: num("temperature"),
        top_k: num("top-k"),
        top_p: num("top-p"),
        do_sample: bool("do-sample"),
        repetition_penalty: num("repetition"),
      };
    }
    return undefined;
  }
  function showError() {
    if ($("error")) {
      $("error").textContent = operationError || lastState?.error || "";
    }
  }
  function fillSelect(id, items, selected) {
    const el = $(id);
    if (!el) return;
    let entries = Array.isArray(items)
      ? items.map((x) => typeof x === "object" ? [x.id ?? x.value, x.name ?? x.label ?? x.id] : [x, x])
      : Object.entries(items || {});
    el.replaceChildren();
    if (!entries.length) entries = [["", "—"]];
    for (const [v, label] of entries) {
      const o = document.createElement("option");
      o.value = v ?? "";
      o.textContent = label ?? v ?? "";
      el.append(o);
    }
    if (selected != null) el.value = String(selected);
  }
  function assign(id, value) {
    const el = $(id);
    if (!el || value == null) return;
    if (el.type === "checkbox") el.checked = !!value;
    else el.value = String(value);
  }
  function ingest(data) {
    defaults = data.defaults || {};
    options = data.options || {};
    const d = defaults;
    fillSelect("phrase", Object.keys(options.phrases));
    if ($("phrase").options.length) {
      const placeholder = document.createElement("option");
      placeholder.value = "";
      placeholder.textContent = "Вставить пример";
      placeholder.selected = true;
      $("phrase").prepend(placeholder);
    }
    fillSelect("ru-voice", options.ru_voices || [], d.ru_voice);
    fillSelect("en-voice", options.en_voices || [], d.en_voice);
    fillSelect("device", options.devices || [], d.device);
    const q = d.qwen || {},
      f = d.f5 || {},
      qg = d.qwen_generation || {},
      gpuDevices = (options.devices || []).filter((x) => x.id !== "cpu");
    fillSelect(
      "rvc-voice",
      options.voices || [],
      d.rvc_voice ?? "",
    );
    fillSelect("f5-model", options.f5_models || [], f.model);
    fillSelect("f5-reference", options.references || [], f.reference);
    fillSelect(
      "f5-device",
      gpuDevices,
      f.device && gpuDevices.some((x) => x.id === f.device) ? f.device : gpuDevices[0]?.id,
    );
    $("f5-device").disabled = !gpuDevices.length;
    fillSelect("q-reference", options.references || [], q.reference);
    const vd = d.voice_design || {}, fish = d.fish || {};
    $("rvc-error").textContent = options.rvc_error ? `Проверьте каталог RVC: ${options.rvc_error}` : "";
    const vals = {
      "ru-path": d.ru_path,
      "en-path": d.english_path,
      "limit": d.max_chars,
      "warm": d.warmup,
      "normalize": d.normalize_text,
      "rvc-enabled": d.rvc_enabled ?? false,
      "rvc-precision": d.rvc_precision,
      "rvc-pitch": d.rvc_pitch,
      "rvc-index": d.rvc_index_rate,
      "rvc-protect": d.rvc_protect,
      "f5-seed": f.seed ?? 42,
      "f5-speed": f.speed ?? 1,
      "f5-steps": f.steps ?? 16,
      "f5-limit": f.max_chars ?? 600,
      seed: qg.seed ?? 42,
      temperature: qg.temperature ?? .7,
      "top-k": qg.top_k ?? 20,
      "top-p": qg.top_p ?? .8,
      repetition: qg.repetition_penalty ?? 1,
      "do-sample": qg.do_sample ?? true,
      frames: q.frames ?? 4,
      full: q.non_streaming_mode ?? false,
      "q-model": q.model_path,
      "q-limit": q.max_chars ?? 600,
      "q-warm": q.warmup ?? true,
      "vd-model": vd.model_path,
      "fish-device": fish.device ?? "cuda",
      "fish-limit": fish.max_chars ?? 600,
      "fish-seed": fish.seed ?? 42,
      "fish-auto-seed": false,
      "fish-temperature": fish.temperature ?? .6,
      "fish-top-p": fish.top_p ?? .9,
      "fish-repetition": fish.repetition_penalty ?? 1.2,
      "vd-limit": vd.max_chars ?? 600,
      "vd-auto-seed": false,
      "vd-seed": qg.seed ?? 42, "vd-temperature": qg.temperature ?? .7,
      "vd-top-k": qg.top_k ?? 20, "vd-top-p": qg.top_p ?? .8,
      "vd-repetition": qg.repetition_penalty ?? 1, "vd-do-sample": qg.do_sample ?? true,
    };
    for (const [id, v] of Object.entries(vals)) assign(id, v);
    if (d.backend) {
      assign("backend", d.backend === "qwen-voice-design" ? "Qwen VoiceDesign" : d.backend === "fish" ? "Fish Speech 1.5" : d.backend[0].toUpperCase() + d.backend.slice(1));
    }
    if (d.stress) assign("stress", d.stress);
    $("text").value = Object.values(options.phrases || {})[0] || "";
    $("seed").disabled = bool("auto-seed");
    $("random-seed").disabled = bool("auto-seed");
    updateBackend();
    updateCount();
    renderState(data);
  }
  function updateCount() {
    const max = chosen("backend") === "Qwen VoiceDesign" ? num("vd-limit") : chosen("backend") === "Fish Speech 1.5" ? num("fish-limit") : chosen("backend") === "Qwen"
      ? num("q-limit")
      : chosen("backend") === "F5"
      ? num("f5-limit")
      : num("limit");
    const n = $("text").value.trim().length;
    $("counter").textContent = `${n} / ${max || "—"} знаков без крайних пробелов · ${
      chosen("backend") === "Fish Speech 1.5" ? "полный клип · CUDA BF16 · 44,1 кГц"
        : chosen("backend") === "F5" ? "до 30 с вместе с референсом"
        :       chosen("backend") === "Silero" && bool("rvc-enabled")
        ? "только русский текст · CUDA · Xenia" : "до 60 с аудио"
    }`;
    $("counter").classList.toggle("error", !n || max && n > max);
  }
  function updateBackend() {
    const b = chosen("backend");
    for (const id of ["silero", "f5", "qwen", "voice-design", "fish"]) {
      $(id).hidden = id === "voice-design" ? b !== "Qwen VoiceDesign" : id === "fish" ? b !== "Fish Speech 1.5" : id.toLowerCase() !== b.toLowerCase();
    }
    const raw = b === "Qwen VoiceDesign" || b === "Fish Speech 1.5";
    for (const id of ["stress", "pronunciation", "domain-rules", "user-rules"]) {
      $(id).disabled = raw || b === "Qwen";
    }
    const rvc = b === "Silero" && bool("rvc-enabled");
    $("normalize").disabled = raw;
    $("rvc-enabled").disabled = !options.rvc_available;
    $("rvc-voice").disabled = !rvc;
    $("rvc-precision").disabled = !rvc;
    $("rvc-pitch").disabled = !rvc;
    $("rvc-index").disabled = !rvc;
    $("rvc-protect").disabled = !rvc;
    $("ru-voice").disabled = rvc;
    $("en-voice").disabled = rvc;
    $("en-path").disabled = rvc;
    $("device").disabled = rvc;
    if (rvc) {
      assign("ru-voice", "xenia");
      const gpu = (options.devices || []).find((item) => item.id !== "cpu");
      if (gpu) $("device").value = gpu.id;
    } else if (plainSileroSelection && b === "Silero") {
      assign("ru-voice", plainSileroSelection.ruVoice);
      assign("device", plainSileroSelection.device);
    }
    $("rvc-help").textContent = rvc
      ? "Русский текст на Xenia с CUDA и W640 → RVC; английский путь и голос не участвуют."
      : "RVC включится только при наличии CUDA, модели RVC и bridge-артефакта.";
    $("seed").disabled = $("random-seed").disabled = bool("auto-seed");
    $("warm").disabled = false;
    $("preview").disabled = b === "Qwen VoiceDesign" || b === "Fish Speech 1.5";
    $("fish-seed").disabled = $("fish-random-seed").disabled = bool("fish-auto-seed");
    $("vd-seed").disabled = $("vd-random-seed").disabled = bool("vd-auto-seed");
  }
  function savePrep() {
    const b = previousBackend;
    prep[b] = {
      normalize_text: bool("normalize"),
      stress: chosen("stress"),
      rules: bool("pronunciation"),
      domain: $("domain-rules").value,
      user: $("user-rules").value,
    };
  }
  $("backend").addEventListener("input", () => {
    savePrep();
    previousBackend = chosen("backend");
    const p = prep[previousBackend];
    assign("normalize", p.normalize_text);
    assign("stress", p.stress);
    assign("pronunciation", p.rules);
    assign("domain-rules", p.domain);
    assign("user-rules", p.user);
    updateBackend();
    changed();
  });
  function changed() {
    editRevision++;
    operationError = "";
    previewVersion++;
    $("preview-fields").replaceChildren();
    $("preview-error").textContent = "";
    updateCount();
    showError();
    if (pending) cancel();
  }
  async function cancel() {
    if (!pending) return;
    editRevision++;
    try {
      await api("/api/cancel", { owner });
    } catch (error) {
      operationError = error.message;
      showError();
    }
  }
  function connectSession() {
    if (pageClosing) return;
    sessionReady = false;
    const protocol = location.protocol === "https:" ? "wss:" : "ws:";
    try {
      socket = new WebSocket(
        `${protocol}//${location.host}/api/session/${encodeURIComponent(owner)}`,
      );
    } catch {
      reconnectTimer = setTimeout(connectSession, 1000);
      return;
    }
    socket.onopen = () => {
      clearInterval(pingTimer);
      pingTimer = setInterval(() => {
        if (socket?.readyState === WebSocket.OPEN) {
          socket.send(JSON.stringify({ type: "ping" }));
        }
      }, 10000);
    };
    socket.onmessage = (event) => {
      let message;
      try {
        message = JSON.parse(event.data);
      } catch {
        return;
      }
      if (message.type === "ready" && message.owner === owner) {
        sessionReady = true;
        poll();
      } else if (message.type !== "pong") {
        poll();
      }
    };
    socket.onclose = () => {
      sessionReady = false;
      clearInterval(pingTimer);
      poll();
      if (!pageClosing) reconnectTimer = setTimeout(connectSession, 1000);
    };
    socket.onerror = () => socket.close();
  }
  $("text").addEventListener("input", changed);
  $("auto-seed").addEventListener("input", () => {
    $("seed").disabled = $("random-seed").disabled = bool("auto-seed");
    changed();
  });
  $("vd-instruct").addEventListener("input", () => { $("vd-selected").textContent = "Инструкция отредактирована вручную"; changed(); });
  $("vd-auto-seed").addEventListener("input", () => { $("vd-seed").disabled = $("vd-random-seed").disabled = bool("vd-auto-seed"); changed(); });
  $("vd-random-seed").onclick = () => { $("vd-seed").value = String(crypto.getRandomValues(new Uint32Array(1))[0]); changed(); };
  $("fish-auto-seed").addEventListener("input", () => { $("fish-seed").disabled = $("fish-random-seed").disabled = bool("fish-auto-seed"); changed(); });
  $("fish-random-seed").onclick = () => { $("fish-seed").value = String(crypto.getRandomValues(new Uint32Array(1))[0]); changed(); };
  const voiceFields = ["age", "gender", "pitch", "timbre", "pace", "projection", "mood", "articulation"];
  function composeVoice(random = false) {
    const values = {};
    for (const key of voiceFields) {
      const select = $(`vd-${key}`);
      if (random) select.selectedIndex = Math.floor(Math.random() * select.options.length);
      values[key] = select.value;
    }
    const { age, gender, pitch, timbre, pace, projection, mood, articulation } = values;
    const article = age === "elderly" ? "An" : "A";
    $("vd-instruct").value = `${article} ${age} ${gender} with a ${pitch}, ${timbre} voice. ` +
      `Mood: ${mood}. Pace: ${pace}. Delivery: ${projection}. Articulation: ${articulation}.`;
    $("vd-selected").textContent = `Выбрано: ${Object.values(values).join(" · ")}`;
    changed();
  }
  $("compose-voice").onclick = () => composeVoice();
  $("random-voice").onclick = () => composeVoice(true);
  for (const key of voiceFields) {
    $(`vd-${key}`).addEventListener("change", () => composeVoice());
  }
  $("random-seed").onclick = () => {
    $("seed").value = String(crypto.getRandomValues(new Uint32Array(1))[0]);
    changed();
  };
  for (const field of document.querySelectorAll(".primary input, .primary select, .primary textarea")) {
    const id = field.id;
    if (["backend", "auto-seed", "text", "phrase"].includes(id)) continue;
    field.addEventListener("input", () => {
      if (id === "rvc-enabled") {
        if (bool("rvc-enabled")) {
          plainSileroSelection = { ruVoice: chosen("ru-voice"), device: chosen("device") };
        } else if (plainSileroSelection) {
          assign("ru-voice", plainSileroSelection.ruVoice);
          assign("device", plainSileroSelection.device);
          plainSileroSelection = null;
        }
        updateBackend();
      }
      changed();
    });
  }
  $("phrase").onchange = () => {
    const v = $("phrase").value;
    if (v) $("text").value = options.phrases?.[v] ?? v;
    changed();
  };
  $("preview").onclick = async () => {
    const revision = ++previewVersion;
    $("preview-error").textContent = "";
    $("preview-fields").replaceChildren();
    try {
      const p = await api("/api/preview", {
        text: $("text").value,
        settings: settings(true),
      });
      if (revision !== previewVersion) return;
      for (
        const [label, value] of [
          ["Исходный", p.text],
          ["Нормализованный", p.normalized ?? "—"],
          ["Эффективное чтение", p.prepared ?? "—"],
          [
            "Правки правил",
            (p.corrections || []).map((x) =>
              Array.isArray(x) ? `${x[0]} → ${x[1]}` : `${x.before} → ${x.after}`
            ).join(", ") || "—",
          ],
        ]
      ) {
        const row = document.createElement("div");
        row.className = "preview-row";
        row.innerHTML = `<strong>${esc(label)}</strong><div>${esc(value)}</div>`;
        $("preview-fields").append(row);
      }
    } catch (e) {
      if (revision === previewVersion) {
        $("preview-error").textContent = e.message;
      }
    }
  };
  async function operation(
    action,
    config,
    txt = $("text").value,
    gen,
    autoplay = false,
  ) {
    if (pending) return;
    pending = true;
    const revision = editRevision;
    try {
      operationError = "";
      showError();
      if (!sessionReady) throw Error("Ожидание соединения с сервером…");
      const result = await api("/api/operations", {
        action,
        owner,
        text: txt,
        settings: config || settings(),
        ...(gen ? { generation: gen } : {}),
      });
      if (revision !== editRevision) return null;
      if (autoplay && result.stem) window.listen(result.stem);
      return result;
    } catch (e) {
      if (revision === editRevision) {
        operationError = e.message;
        showError();
      }
      return null;
    } finally {
      pending = false;
      poll();
    }
  }
  $("generate").onclick = () => operation("generate", null, $("text").value, generation());
  $("generate-play").onclick = () => operation("generate", null, $("text").value, generation(), true);
  $("cancel").onclick = cancel;
  $("reset-silero").onclick = () => {
    restore(defaults.silero || defaults);
  };
  $("reset-voice-design").onclick = () => {
    const q = defaults.qwen_generation || {};
    assign("vd-model", defaults.voice_design?.model_path);
    assign("vd-limit", defaults.voice_design?.max_chars ?? 600);
    assign("vd-seed", q.seed ?? 42); assign("vd-auto-seed", false);
    assign("vd-temperature", q.temperature ?? .7); assign("vd-top-k", q.top_k ?? 20);
    assign("vd-top-p", q.top_p ?? .8); assign("vd-repetition", q.repetition_penalty ?? 1);
    assign("vd-do-sample", q.do_sample ?? true);
    changed();
  };
  $("reset-fish").onclick = () => {
    const f = defaults.fish || {};
    assign("fish-device", f.device ?? "cuda"); assign("fish-limit", f.max_chars ?? 600);
    assign("fish-seed", f.seed ?? 42); assign("fish-auto-seed", false);
    assign("fish-temperature", f.temperature ?? .6); assign("fish-top-p", f.top_p ?? .9);
    assign("fish-repetition", f.repetition_penalty ?? 1.2);
    updateBackend(); changed();
  };
  $("reset-qwen").onclick = () => {
    const q = defaults.qwen_generation || {};
    for (
      const [id, v] of Object.entries({
        seed: q.seed,
        temperature: q.temperature,
        "top-k": q.top_k,
        "top-p": q.top_p,
        repetition: q.repetition_penalty,
        "do-sample": q.do_sample,
      })
    ) assign(id, v);
    $("seed").disabled = bool("auto-seed");
    $("random-seed").disabled = bool("auto-seed");
    changed();
  };
  function restore(c, text, g) {
    if (!c) return;
    const p = c.pronunciation || {},
      formatRules = (value) =>
        typeof value === "string"
          ? value
          : (value || []).map((x) => `${x.regex ? "re:" : ""}${x.pattern} => ${x.replacement}`).join("\n");
    assign(
      "backend",
      c.backend === "silero" ? "Silero" : c.backend === "f5" ? "F5" : c.backend === "qwen-voice-design" ? "Qwen VoiceDesign" : c.backend === "fish" ? "Fish Speech 1.5" : "Qwen",
    );
    assign("normalize", c.normalize_text);
    assign("stress", p.stress);
    assign("pronunciation", p.rules);
    assign("domain-rules", formatRules(p.domain));
    assign("user-rules", formatRules(p.user));
    for (
      const [id, v] of Object.entries({
        "ru-path": c.ru_path,
        "en-path": c.english_path,
        "ru-voice": c.ru_voice,
        "en-voice": c.en_voice,
        device: c.device,
        limit: c.max_chars,
        warm: c.warmup,
        "rvc-enabled": !!c.rvc_voice,
        "rvc-voice": c.rvc_voice,
        "rvc-pitch": c.rvc_pitch,
        "rvc-index": c.rvc_index_rate,
        "rvc-protect": c.rvc_protect,
        "rvc-precision": c.rvc_precision,
        "f5-model": c.model,
        "f5-reference": c.reference,
        "f5-device": c.device,
        "f5-limit": c.max_chars,
        "q-reference": c.reference,
        "q-model": c.model_path,
        "q-limit": c.max_chars,
        "frames": c.frames ?? c.chunk_size,
        "full": c.non_streaming_mode,
        "q-warm": c.warmup,
        "vd-model": c.model_path,
        "vd-limit": c.max_chars,
        "vd-instruct": c.instruct,
      })
    ) {
      if (c.backend !== "fish") assign(id, v);
    }
    if (c.backend === "fish") assign("fish-limit", c.max_chars);
    if (c.backend === "f5" && g) {
      assign("f5-seed", g.seed);
      assign("f5-speed", g.speed);
      assign("f5-steps", g.steps);
    }
    if (c.backend === "qwen-voice-design" && g) {
      assign("vd-seed", g.seed); assign("vd-auto-seed", false);
      assign("vd-temperature", g.temperature); assign("vd-top-k", g.top_k);
      assign("vd-top-p", g.top_p); assign("vd-do-sample", g.do_sample);
      assign("vd-repetition", g.repetition_penalty);
    }
    if (c.backend === "fish" && g) {
      assign("fish-seed", g.seed); assign("fish-auto-seed", false);
      assign("fish-temperature", g.temperature); assign("fish-top-p", g.top_p);
      assign("fish-repetition", g.repetition_penalty);
    }
    if (c.backend === "qwen" && g) {
      assign("seed", g.seed);
      assign("auto-seed", false);
      assign("temperature", g.temperature);
      assign("top-k", g.top_k);
      assign("top-p", g.top_p);
      assign("do-sample", g.do_sample);
      assign("repetition", g.repetition_penalty);
    }
    if (c.backend === "qwen-voice-design") $("vd-selected").textContent = `Инструкция: ${c.instruct || "—"}`;
    if (text != null) $("text").value = text;
    previousBackend = chosen("backend");
    savePrep();
    $("seed").disabled = $("random-seed").disabled = bool("auto-seed");
    updateBackend();
    changed();
  }
  function renderClip(clip, state) {
    const card = document.createElement("article");
    card.className = "clip";
    const config = clip.settings || {};
    const generation = clip.generation || {};
    const backend = config.backend;
    const voice = backend === "fish"
      ? `${config.device} · BF16 · T ${generation.temperature} · top-p ${generation.top_p} · штраф ${generation.repetition_penalty}`
      : backend === "qwen-voice-design"
      ? `${config.instruct || ""}`
      : backend === "qwen"
      ? `${config.reference || ""} · блок ${config.chunk_size ?? config.frames ?? ""} · ${
        config.non_streaming_mode ? "весь текст" : "по шагам"
      }`
      : backend === "f5"
      ? `${config.model || ""} · ${config.reference || ""}`
      : config.rvc_voice
      ? `Xenia → RVC ${config.rvc_voice} · ${config.rvc_precision === "fp32" ? "FP32" : "FP16"} · тон ${config.rvc_pitch} · индекс ${config.rvc_index_rate} · защита ${config.rvc_protect}`
      : `${config.ru_voice || ""} / ${config.en_voice || ""}`;
    const stress = config.pronunciation?.stress || "auto";
    const predictor = stress === "none"
      ? "отключены"
      : stress === "ruaccent"
      ? "RUAccent Small"
      : backend || "";
    const seconds = (value, places) => Number.isFinite(Number(value)) ? Number(value).toFixed(places) : "—";
    const title = document.createElement("div");
    title.className = "clip-title";
    title.textContent = clip.text;
    const summary = document.createElement("div");
    summary.className = "clip-meta";
    const level = clip.lufs == null ? "LUFS недоступны" : `${seconds(clip.lufs, 2)} LUFS`;
    const preparation = ["qwen-voice-design", "fish"].includes(backend)
      ? `seed ${generation.seed ?? "—"}`
      : `ударения: ${predictor} · правила: ${config.pronunciation?.rules ? "вкл." : "выкл."}`;
    const label = backend === "fish" ? "Fish Speech 1.5" : backend;
    summary.textContent = `${label} · ${voice} · ${preparation} · первый PCM ${seconds(clip.first_pcm_s, 3)} с · ${seconds(clip.duration_s, 2)} с · ${
      clip.sample_rate || "—"
    } Гц · ${level} · синтез ${seconds(clip.synthesis_s, 3)} с · RTF ${seconds(clip.rtf, 3)}${
      clip.setup_s == null ? "" : ` · подготовка ${seconds(clip.setup_s, 2)} с`
    }`;
    card.append(title, summary);
    for (const warning of clip.warnings || []) {
      const message = document.createElement("p");
      message.className = "error";
      message.textContent = warning;
      card.append(message);
    }

    if (
      clip.normalized_text != null || clip.reading ||
      clip.segment_readings?.length
    ) {
      const details = document.createElement("details");
      const heading = document.createElement("summary");
      heading.textContent = "Эффективное чтение и правки";
      details.append(heading);
      if (clip.normalized_text != null) {
        const label = document.createElement("strong");
        label.textContent = "Нормализованный";
        const text = document.createElement("div");
        text.textContent = clip.normalized_text;
        details.append(label, text);
      }
      if (clip.reading) {
        const label = document.createElement("strong");
        label.textContent = "Передано движку";
        const text = document.createElement("div");
        text.textContent = clip.reading.text || "";
        const corrections = document.createElement("div");
        corrections.textContent = "Селективные правки: " +
          (clip.reading.corrections || []).map(([before, after]) => `${before} → ${after}`).join(", ");
        details.append(label, text, corrections);
      }
      if (clip.segment_readings?.length) {
        clip.segment_readings.forEach((reading, index) => {
          if (!reading) return;
          const label = document.createElement("strong");
          label.textContent = `Сегмент ${index + 1} · подготовленное чтение`;
          const text = document.createElement("div");
          text.textContent = reading.text || "";
          details.append(label, text);
          if (reading.corrections?.length) {
            const corrections = document.createElement("div");
            corrections.textContent = "Правки: " +
              reading.corrections.map(([before, after]) => `${before} → ${after}`).join(", ");
            details.append(corrections);
          }
        });
      }
      card.append(details);
    }

    if (clip.segments?.length) {
      const details = document.createElement("details");
      const heading = document.createElement("summary");
      heading.textContent = "Сегменты SpeechPipeline";
      details.append(heading);
      for (const [start, end] of clip.segments) {
        const row = document.createElement("div");
        row.className = "preview-row";
        row.textContent = `[${start}:${end}] ${clip.text.slice(start, end)}`;
        details.append(row);
      }
      card.append(details);
    }

    const actions = document.createElement("div");
    actions.className = "clip-actions";
    const button = (text, handler) => {
      const item = document.createElement("button");
      item.textContent = text;
      item.onclick = handler;
      actions.append(item);
    };
    const download = (text, url) => {
      const item = document.createElement("a");
      item.textContent = text;
      item.href = url;
      item.download = "";
      actions.append(item);
    };
    const peer = state.a === clip.stem ? state.b : state.b === clip.stem ? state.a : null;
    button(
      "Слушать",
      () => window.listen(clip.stem, bool("equal") ? peer : null),
    );
    button(state.a === clip.stem ? "A ✓" : "A", () => pin("A", clip.stem));
    button(state.b === clip.stem ? "B ✓" : "B", () => pin("B", clip.stem));
    download("WAV", `/clips/${encodeURIComponent(clip.stem)}.wav`);
    download("TOML", `/clips/${encodeURIComponent(clip.stem)}.toml`);
    button(
      "Восстановить настройки",
      () => restore(config, clip.text, generation),
    );
    button(
      "Повторить",
      () => operation("generate", config, clip.text, clip.generation),
    );
    button(
      "Удалить",
      () =>
        api("/api/history/remove", { stem: clip.stem }).catch((error) => {
          operationError = error.message;
          showError();
        }),
    );
    const metadata = document.createElement("details");
    const metadataTitle = document.createElement("summary");
    metadataTitle.textContent = `Параметры · ${clip.stem}`;
    const metadataText = document.createElement("pre");
    metadataText.textContent = JSON.stringify(
      { settings: config, generation: clip.generation },
      null,
      2,
    );
    metadata.append(metadataTitle, metadataText);
    card.append(actions, metadata);
    return card;
  }
  async function pin(slot, stem) {
    try {
      await api("/api/pins", { slot, stem });
    } catch (error) {
      operationError = error.message;
      showError();
    }
  }
  function renderState(state) {
    lastState = state;
    $("status").textContent = state.status || "Ожидание";
    $("memory").textContent = state.vram || "";
    showError();
    $("connection").className = sessionReady ? "connection ok" : "connection";
    $("connection").lastElementChild.textContent = sessionReady ? "Подключено" : "Подключение…";
    $("cancel").hidden = !pending || !state.busy;
    $("generate").disabled =
      $("generate-play").disabled =
      $("load-model")
        .disabled =
        !!state.busy || !sessionReady;
    $("unload-all").disabled = !!state.busy || !sessionReady ||
      !(state.loaded || []).length;
    $("history-title").textContent = `История · ${(state.history || []).length} / 12`;
    $("listen-a").disabled = !state.a;
    $("listen-b").disabled = !state.b;
    $("listen-both").disabled = !(state.a && state.b);

    const historySignature = `${state.a || ""}\u0000${state.b || ""}\u0000${
      (state.history || []).map((clip) => clip.stem).join("\u0000")
    }`;
    if (historySignature !== lastHistorySignature) {
      lastHistorySignature = historySignature;
      $("history").replaceChildren(
        ...(state.history || []).map((clip) => renderClip(clip, state)),
      );
    }
    const loadedSignature = JSON.stringify(state.loaded || []);
    if (loadedSignature !== lastLoadedSignature) {
      lastLoadedSignature = loadedSignature;
      $("models").replaceChildren(...(state.loaded || []).map((config) => {
        const button = document.createElement("button");
        button.textContent = `Выгрузить ${config.backend || ""} · ${config.device || ""} · ${
          config.max_chars || ""
        }`;
        button.disabled = !sessionReady || state.busy;
        button.onclick = () => operation("unload", config);
        return button;
      }));
    }
    for (const button of $("models").querySelectorAll("button")) {
      button.disabled = !sessionReady || state.busy;
    }
  }
  let pollInFlight = false;
  async function poll() {
    if (pollInFlight) return;
    pollInFlight = true;
    try {
      const state = await api(lastState ? "/api/state?initial=false" : "/api/state", null, "GET");
      if (!lastState) ingest(state);
      else renderState(state);
    } catch (error) {
      $("connection").className = "connection bad";
      $("connection").lastElementChild.textContent = "Нет связи";
      $("status").textContent = error.message;
    } finally {
      pollInFlight = false;
    }
  }
  $("clear-history").onclick = async () => {
    try {
      await api("/api/history", null, "DELETE");
    } catch (error) {
      operationError = error.message;
      showError();
    }
  };
  $("load-model").onclick = () => operation("load");
  $("unload-all").onclick = () => operation("all", defaults);
  $("listen-a").onclick = () =>
    lastState?.a &&
    window.listen(lastState.a, bool("equal") ? lastState.b : null);
  $("listen-b").onclick = () =>
    lastState?.b &&
    window.listen(lastState.b, bool("equal") ? lastState.a : null);
  $("listen-both").onclick = () =>
    lastState?.a &&
    window.listen(lastState.a, bool("equal") ? lastState.b : null, lastState.b);
  $("stop-play").onclick = () => window.listen(null);
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape") cancel();
  });
  window.addEventListener("pagehide", () => {
    pageClosing = true;
    clearInterval(pollTimer);
    clearInterval(pingTimer);
    clearTimeout(reconnectTimer);
    navigator.sendBeacon(
      "/api/cancel",
      new Blob([JSON.stringify({ owner })], { type: "application/json" }),
    );
    socket?.close();
  });
  window.addEventListener("pageshow", (event) => {
    if (!event.persisted) return;
    pageClosing = false;
    connectSession();
    poll();
    pollTimer = setInterval(poll, 500);
  });
  poll();
  pollTimer = setInterval(poll, 500);
  connectSession();
})();
