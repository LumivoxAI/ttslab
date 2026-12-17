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

Before running it, place the pinned files at `../data/model/silero/v5_6_ru.pt`
and `../data/model/silero/v3_en.pt` (the test suite does not download weights).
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

Run `just gui` (or `uv run --extra silero --extra qwen --extra normalize --extra accent --with onnxruntime-gpu==1.25.1 python -m tools.tts_gui`) in the checkout
and open `http://127.0.0.1:8080`. Omit the ONNX `--with` outside the Lumivox workspace.
Use `just gui --help` for `--port` and `--data`.
Press Ctrl+C once to cancel pending work, finish the current model call or block and release weights.
NiceGUI startup requires POSIX semaphores (writable `/dev/shm` on Linux).
The dev group supplies NiceGUI, tomli-w and loudness. Use the same trusted weights
as the model tests; English is optional. Paths in the Russian UI are server-local,
relative to the data root. Edit `tools/tts_gui/phrases.toml` (`[[phrases]]`, unique
`name` and nonblank `text`) and restart to refresh examples.

Pick Russian and English voices directly on the Silero panel; switching speakers
reuses loaded weights. «Технические настройки» contains the CPU (default) and
available CUDA GPU dropdown and file paths. The Silero panel accepts
limits of 1–10000 trimmed characters (600 by default); audio is limited to 60 s.
The global «Нормализовать текст» checkbox works for Silero and Qwen, and is off
by default. The separate «Расставлять ударения и ё» checkbox is also off by
default and applies only to Silero. Click «Обновить предпросмотр» to see «Исходный»,
«Нормализованный» and «С ударениями» without loading TTS or creating audio/history.
Only enabled stages run. Missing optional dependencies or accent weights produce
an explicit preview error, never a fallback. Generation and replay use the same
stages and snapshot the effective text; Qwen receives normalized text but no
external stress marks. Install `[normalize]` for NormNorm and `[accent]` plus its
local RUAccent artifacts for accentuation.

Both engines load on demand. Silero on CPU needs neither CUDA nor Qwen artifacts.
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

Load explicitly or generate twice to check reuse. Setup includes optional warmup.
First PCM measures time to nonempty host bytes; synthesis ends at stream exhaustion.
Both exclude setup and playback. RTF = synthesis seconds / audio seconds. Changing
model settings, cancelling or disconnecting discards pending output after the current
block (whole call for Silero). Use the shared unload buttons to release weights.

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
Each run creates a private directory under `ROOT/study` and prints its path.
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
