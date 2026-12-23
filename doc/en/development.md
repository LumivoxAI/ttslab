# Development

[TTSlab](index.md) · [Русский](../ru/development.md)

Use Linux, Python 3.13–3.14, uv and just 1.54+. Run `just sync` in this checkout.
For a fresh full workspace, `just postclone` uses `/usr/bin/python3`, system
site packages and all workspace packages and groups, without model extras.

The Lumivox workspace overrides the Core Git dependency with editable `core/`.
Outside it, uv fetches Core from GitHub and pins the resolved master commit in
`uv.lock`. Refresh intentionally with `uv lock --upgrade-package lumivox-core`.
`just lock` and `just lock_check` target the active workspace. For dependency
changes also update the standalone lock in a checkout outside that workspace.

The dev group includes the optional loudness dependencies for offline tests.
Run `uv run pytest tests/test_loudness.py` without model weights.

Use `just --list`, `just fmt`, `just lint_fix`, then `just precommit` (lock,
format, lint, strict mypy and pytest). The default pytest configuration excludes
local-model tests. Exercise Silero against the pinned model artifacts with:

```sh
uv run --extra silero pytest -m model tests/test_silero_model.py
```

Before running it, place the pinned files at `../data/model/silero-tts/v5_6_ru.pt`
and `../data/model/silero-tts/v3_en.pt` (the test suite does not download weights).
See the [consumer guide](index.md) for upstream URLs, hashes and license.
`just build` builds the wheel and source archive without local source overrides.
See the [agent guide](../../AGENTS.md).

## Russian normalization tests

Run the dependency-only checks with the optional NormNorm wheel:

```sh
uv run --extra normalize pytest tests/test_normalization.py
```

Run the marked integration case with RUAccent and Silero artifacts available:

```sh
uv run --extra normalize --extra accent --with onnxruntime-gpu==1.25.1 pytest -m model tests/test_normalization.py
```

Omit `--with onnxruntime-gpu==1.25.1` outside the Lumivox workspace.

## Russian pronunciation test

Follow [setup](index.md#prepare-russian-pronunciation) using
`../data/model/ruaccent/570b67d7dd5f76feeccaee992aada4b3cd7aac3a` and the Russian
Silero artifact above. Run `uv run --extra accent --extra silero --with onnxruntime-gpu==1.25.1 pytest -m model tests/test_accent.py`.
Omit `--with onnxruntime-gpu==1.25.1` outside the Lumivox workspace; the accentor uses CPU either way.

## F5 CUDA model tests

Install optional dependencies with `uv sync --extra f5 --extra accent --extra normalize`.
Use the [F5 artifact setup](index.md#synthesize-russian-speech-with-f5-tts).
Under `TTSLAB_DATA` (default `../data` relative to the checkout), place both
checkpoints at the documented paths, the shared vocabulary in each model folder,
Vocos, authorized local `reference/yuliya_gorokhova_v2_short/data.wav` and
`data.lab` (audio ≤12 s), and the RUAccent Small assets above. One invocation
runs the parametrized test for SFT-256K and RL-V2 at the shared 16-step default.
Omit the ONNX `--with` outside the Lumivox workspace:

```sh
uv run --extra f5 --extra normalize --extra accent --with onnxruntime-gpu==1.25.1 pytest -m model tests/test_f5_model.py
```

## Qwen CUDA test

Use the [Qwen setup](index.md#stream-russian-speech-with-qwen3-tts). Under
`TTSLAB_DATA` (default: `../data` relative to the checkout) place the snapshot
in `model/qwen3-tts/qwen3-tts-12hz-1.7b-ru-stress-cf/c16b3af3db3095120efc1ebb73f6522442bcb3b1/`
and the pinned private `data.wav` and `data.lab` in `reference/yuliya_gorokhova_v2_short/`.
The Lumivox workspace suppresses `onnxruntime`; Qwen imports it even for 12 Hz.
Use the GPU provider below **only in this workspace**. In standalone installs
omit `--with onnxruntime-gpu==1.25.1` to avoid two providers of the same module.

```sh
uv run --extra qwen --with onnxruntime-gpu==1.25.1 pytest -m model tests/test_qwen_model.py
```

## Listening tool

In the Silero panel, «SpeechPipeline · обработка сегментами» compares completed whole-clip inference with the actual `SpeechPipeline.silero()` path. Pipeline mode forces normalization and warmup on, retains the chosen pronunciation profile, feeds original text once, and collects full converted segments before playback; it is not realtime. TOML records original-text offsets. RVC is enabled by default when its dependencies and trusted local deployment are installed; there is no RVC mode selector. RVC requires CUDA with Russian xenia, no English weights, and `windowed=False`; English/mixed text and prepared segments of 41 seconds or longer are rejected. There is no classic mode, context PCM, generic converter or source-audio export. See the [RVC guide](../llm/lumivox-ttslab/references/rvc.md) for artifact deployment.

Run `just gui` (or `uv run --extra silero --extra qwen --extra f5 --extra rvc --extra rvc-index --extra normalize --extra accent --with onnxruntime-gpu==1.25.1 python -m tools.tts_gui`) in the checkout
and open the URL printed at startup (default `http://127.0.0.1:8080`). Omit the ONNX `--with` outside the Lumivox workspace.
Use `just gui --help` for `--port` and `--data`.
Press Ctrl+C once to cancel pending work, finish the current model call or block and release weights.
The header cycles auto, light and dark themes; the browser remembers the choice.
The local HTML/CSS/JavaScript UI uses FastAPI, Uvicorn and WebSockets (dev group).
When RVC dependencies and deployment files are installed, the Silero panel enables it by default. It requires the deployed voice and model, CUDA, Russian xenia, and no English weights; disable RVC for CPU-only synthesis. Restart after catalog changes. Precision can be changed without reloading the voice. There is no mode switch or fallback to another implementation.
The dev group also supplies tomli-w and loudness. Use the same trusted weights
as the model tests; English is optional. Paths in the Russian UI are server-local,
relative to the data root. Edit `tools/tts_gui/phrases.toml` (`[[phrases]]`, unique
`name` and nonblank `text`) and restart to refresh examples.

Pick Russian and English voices directly on the Silero panel; switching speakers
reuses loaded weights. The Silero panel contains the CPU (default) and
available CUDA GPU dropdown and file paths. The Silero panel accepts
limits of 1–10000 trimmed characters (600 by default); audio is limited to 60 s.
«Нормализовать текст» is unavailable for VoiceDesign. «Ударения» selects `auto`,
`none` or `ruaccent`; «Правила произношения» toggles only the narrow system rules.
The «Словари произношения» editor accepts one `word/phrase => replacement` per
line in the domain or user tier; prefix a regex pattern with `re:`. The settings
are remembered separately per backend. Qwen allows only automatic stress with
rules disabled and rejects custom dictionaries; Silero and F5 expose compatible
options. For Silero `ruaccent` and F5 `auto`/`ruaccent`, local Small assets are
needed at model setup. Click
«Обновить предпросмотр» to inspect «Исходный», «Нормализованный»,
«Эффективное чтение» and «Правки правил» without loading TTS or creating
audio/history. Missing enabled
optional dependencies or local assets produce an explicit error, never a fallback.
Generated output stores the prepared reading and applied corrections for local
inspection/export; reference transcript contents are not logged. Replay uses the
same profile. Qwen converts manual `+` marks but receives no external accentor
output. Install `[normalize]` for NormNorm and `[accent]` with local RUAccent
assets for `ruaccent` or F5 `auto`.

All engines load on demand. Silero on CPU without RVC needs neither CUDA nor Qwen/F5 artifacts.
Use the [Qwen prerequisites](index.md#stream-russian-speech-with-qwen3-tts) and the
model test layout. Select Qwen, set the snapshot directory if needed, and pick a
`reference/<id>/data.wav` and `data.lab` pair (default `yuliya_gorokhova_v2_short`).
Reload the page to discover new directories. Qwen uses the default CUDA device,
1–600 trimmed characters and up to 60 s. Choose 2/4/8 codec frames (default 4)
and stepwise (`None`, default) or full-text conditioning. The generation controls
set temperature, top-k, top-p, repetition penalty, sampling and seed; defaults are
0.9, 50, 1.0, 1.05, on and 42. A numeric seed replays a run under the same model,
reference and environment. Auto-seed chooses a new numeric seed for each generation;
copy the displayed seed to replay it. Do not expect speaker identity across different
texts. Talker settings do not make predictor output deterministic. Avoid unrelated
concurrent sampling on the same GPU. Both stream to the worker;
playback waits for completion. New Qwen settings replace the previous Qwen instance.

### Fish Speech 1.5

For [spoken wake-word trials](../llm/lumivox-ttslab/references/gui.md#minimize-singing-in-spoken-wake-word-examples), compare the same text and seed across settings. Mark clear singing separately from unusual spoken delivery. The defaults are not a validated singing filter.

Fish is an experimental checkout-only mode for manual local noncommercial listening, not a public or consumer TTSlab API. Do not train on, upload or redistribute its code, weights or generated audio. License attribution and ambiguity are handled in the local repository research record; this guide intentionally does not link that record. Fish takes raw text directly, without normalization, accenting or reference input. It may sing, and no singing filter or quality guarantee is provided.

Run `just fish-setup` to explicitly provision the verified upstream v1.5.0 source and extra runtime dependencies under `model/fish-speech/runtime/`, and verified HF weights under `model/fish-speech/fish-speech-1.5/` in the default shared data root. To use another root, pass `just fish-setup --data /path/to/data`. There are no implicit downloads. Then run `just gui` as usual, in the same GUI environment; select Fish. It requires CUDA and uses BF16. Each generation returns one complete mono 44.1 kHz S16LE clip; no streaming or CPU mode.

The text limit is 1–600 characters. Defaults: seed 42, temperature 0.6, top-p 0.9 and repetition penalty 1.2. Seed is uint32 or browser-random; temperature and repetition penalty are strictly in (0, 2), and top-p is in (0, 1]. Upstream generation is capped at 1024 new tokens. A seed supports replay but does not identify a guaranteed voice. Runtime inference runs in a separate resident subprocess.

### Qwen VoiceDesign in the listening tool

Select the VoiceDesign mode to use the local
`model/qwen3-tts/Qwen3-TTS-12Hz-1.7B-VoiceDesign/5ecdb67327fd37bb2e042aab12ff7391903235d3`
snapshot (including `speech_tokenizer/`). This path is independent of the RU
Stress CF reference model. No reference WAV or transcript is used. Enter Russian
speech text and compose a free-form instruction: choose voice/age, pitch/timbre,
pace/projection and mood/articulation manually, or explicitly request a random
configuration. The selected values are shown before synthesis; edit the
resulting instruction directly if needed. The chosen values and edited
instruction remain in the UI until changed, so rerun them or compare outputs
while changing only the seed. History/TOML records the actual instruction, seed
and effective generation settings. Candidate attributes are suggestions, not
guaranteed controls on Russian speech. See the [consumer guide](index.md#design-russian-speech-with-qwen3-tts).

### F5

Select «Модель» and choose «SFT-256K» (default) or «RL-V2». «Референс» selects the local
reference. For both models «Seed» defaults to 42 (0–2147483647), «Скорость» to 1.0
(0.3–2), «Шаги» to 16 (4–64), and «Лимит знаков» to 600 (1–600).
«Устройство» selects CUDA (the first available GPU by default); without
CUDA the selector is unavailable and the
controller reports CUDA unavailable. Its checkpoint and shared vocabulary are under `model/f5/sft_256k/` or
`model/f5/rl_v2/`, with Vocos under `model/vocos/vocos-mel-24khz/`; see the
[artifact layout and hashes](index.md#synthesize-russian-speech-with-f5-tts).
Replay retains the exact F5 settings and device. Select a local
`reference/<id>/data.wav` and matching `data.lab`; references may be up to 12 s.
F5 accepts up to 600 trimmed text characters, estimates at most 30 s including
reference. F5 synthesis blocks until the
complete phrase is available; it is not streamed, even if the GUI plays it after
completion. Russian normalization followed by RUAccent Small is enabled for both
the target and reference by default. Disable either stage independently in the
preprocessing controls; manual `+` stress is preserved. Missing extras or local
RUAccent artifacts surface an error rather than silently skipping a selected
stage. Original generated audio remains available for playback comparison and
WAV export; TOML captures text, local paths, the selected F5 model identity and settings,
never reference contents. Switching F5 models preserves the selected step count.

Load explicitly or generate twice to check reuse. Setup includes optional warmup.
First PCM measures time to nonempty host bytes; synthesis ends at stream exhaustion.
Both exclude setup and playback. RTF = synthesis seconds / audio seconds. Changing
model settings, cancelling or disconnecting discards pending output after the current
block (whole call for Silero, Euler step for F5). Use the shared unload buttons to release weights.

Pin two clips with A and B. Use the corresponding keys outside inputs or «A → B».
Play originals by default; optional matching attenuates only the pinned pair and
shows gain and achieved LUFS on playback. Unmeasurable clips stay unchanged.
Use native controls if autoplay is blocked. Download WAV and TOML separately;
the latter includes text and local paths. History is shared by all tabs, in RAM
only, up to 12 runs including pins across engines. WAV always contains original audio;
TOML identifies the reference without its audio or transcript. The oldest unpinned run expires first.
Clearing removes pins too. This is a single-developer tool, not a network service.

## Blind Parity test

Use the [Qwen CUDA test](#qwen-cuda-test) setup and pinned local reference.
Run `uv run --extra qwen --with onnxruntime-gpu==1.25.1 python .agent/research/parity_render.py`
(omit `--with onnxruntime-gpu==1.25.1` outside the workspace; optional `--data ROOT`).
Each run creates a private directory under `ROOT/research/ttslab` and prints its path.
Serve it with `python .agent/research/parity_ab.py DIRECTORY` and open
`http://127.0.0.1:18761/`. Stop with Ctrl+C. No GPU is needed for replay.

Compare 12 level-matched ICL vs X-Vector pairs, both Parity. Each uses one text
and seed; the first mode is randomized and balanced. Replay either or both.
Answers autosave to `answers.json`; use Back to revise before revealing scores.
Reopen the same directory to resume. Keep the key and all recordings local.

## Benchmark

Run `just benchmark` for warm CUDA latency, throughput and memory (JSON), or
`just benchmark --device cpu --repeats 3` for a short CPU control. Pass `--data`
to change the shared data root. See [method and baseline](../../.agent/research/assistant.md).
