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

Use `just --list`, `just fmt`, `just lint_fix`, then `just precommit` (lock,
format, lint, strict mypy and pytest). `just build` builds the wheel and source
archive without local source overrides. See the [agent guide](../../AGENTS.md).
