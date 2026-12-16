# Development

[TTSlab](index.md) · [Русский](../ru/development.md)

Use Linux, Python 3.13–3.14, uv and just. Run `just sync` in this checkout.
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

## Qwen CUDA test

Use the [Qwen setup](index.md#stream-russian-speech-with-qwen3-tts). Under
`TTSLAB_DATA` (default: `../data` relative to the checkout) place the snapshot
in `model/qwen3-tts/qwen3-tts-12hz-1.7b-ru-stress-cf/c16b3af3db3095120efc1ebb73f6522442bcb3b1/`
and the pinned private `data.wav` and `data.lab` in `reference/yuliya_gorokhova_v2_short/`.
The Lumivox workspace suppresses `onnxruntime`; Qwen imports it even for 12 Hz.
Use the GPU provider below **only in this workspace**. In standalone installs
omit `--with onnxruntime-gpu==1.25.1` to avoid two providers of the same module.

```sh
HF_HUB_OFFLINE=1 uv run --extra qwen --with onnxruntime-gpu==1.25.1 pytest -m model tests/test_qwen_model.py
```

## Listening tool

Run `just gui` (`uv run --extra silero python -m tools.tts_gui`) in the checkout
and open `http://127.0.0.1:8080`. Use `just gui --help` for `--port` and `--data`.
NiceGUI startup requires POSIX semaphores (writable `/dev/shm` on Linux).
The dev group supplies NiceGUI, tomli-w and loudness. Use the same trusted weights
as the model tests; English is optional. Paths in the Russian UI are server-local,
relative to the data root. Edit `tools/tts_gui/phrases.toml` (`[[phrases]]`, unique
`name` and nonblank `text`) and restart to refresh examples.

Pick Russian and English voices directly on the Silero panel; switching speakers
reuses loaded weights. «Технические настройки» contains the CPU (default) and
available CUDA GPU dropdown, VRAM, file paths and load controls. The GUI accepts
limits of 1–10000 trimmed characters (600 by default); audio is limited to 60 s.
Load explicitly or generate twice: the second run reuses the same model. Setup
includes optional warmup, not synthesis. Cancellation or disconnect discards a
pending result; an active model call must still finish. Unload to release weights.

Pin two clips with A and B. Use the corresponding keys outside inputs or «A → B».
Play originals by default; optional matching attenuates only the pinned pair and
shows gain and achieved LUFS on playback. Unmeasurable clips stay unchanged.
Use native controls if autoplay is blocked. Download WAV and TOML separately;
the latter includes text and local paths. History is shared by all tabs, in RAM
only, up to 12 runs including pins. The oldest unpinned run expires first.
Clearing removes pins too. This is a single-developer tool, not a network service.

## Benchmark

Run `just benchmark` for warm CUDA latency, throughput and memory (JSON), or
`just benchmark --device cpu --repeats 3` for a short CPU control. Pass `--data`
to change the shared data root. See [method and baseline](../../.agent/research/assistant.md).
