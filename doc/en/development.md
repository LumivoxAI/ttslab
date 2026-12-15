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

Run `just benchmark` for warm CUDA latency, throughput and memory (JSON), or
`just benchmark --device cpu --repeats 3` for a short CPU control. Pass `--data`
to change the shared data root. See [method and baseline](../../.agent/research/assistant.md).
