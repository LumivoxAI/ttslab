# Repository development workflows.

default:
    @just --list

# Create or synchronize the workspace without optional model extras.
postclone:
    cd "$(uv workspace dir)" && uv venv --allow-existing --python /usr/bin/python3 --system-site-packages
    uv sync --python /usr/bin/python3 --all-packages --all-groups

# Synchronize the default project and development dependencies.
sync:
    uv sync

# Resolve and update the committed dependency lockfile.
lock:
    uv lock

# Verify that the lockfile matches pyproject.toml.
lock_check:
    uv lock --check

fmt:
    uv run ruff format src/lumivox_ttslab tools tests

fmt_check:
    uv run ruff format --check src/lumivox_ttslab tools tests

lint:
    uv run ruff check src/lumivox_ttslab tools tests

lint_fix:
    uv run ruff check --fix src/lumivox_ttslab tools tests

typecheck:
    uv run mypy

test:
    uv run pytest

# Install Fish Speech 1.5 for local noncommercial use.
fish-setup *args:
    uv run --extra fish python -m lumivox_ttslab.fish_setup --data "{{justfile_directory()}}/../data" {{args}}

# Compare local Silero, F5, Qwen and Fish recordings in a browser.
[continue]
@gui *args:
    # The Lumivox workspace suppresses the standalone CPU ONNX package.
    ort=''; if [ "$(uv workspace dir)" != "$PWD" ]; then ort='--with onnxruntime-gpu==1.25.1'; fi; \
        uv run --extra silero --extra qwen --extra f5 --extra fish --extra rvc --extra rvc-index --extra normalize --extra accent $ort python -m tools.tts_gui {{args}}

# Measure warm assistant replies; pass --device cpu for the CPU control.
benchmark *args:
    uv run --extra silero python benchmarks/assistant.py {{args}}

# Build artifacts without local uv source overrides.
build:
    uv build --no-sources --out-dir dist

# Run the fast, required checks before creating a commit.
precommit: lock_check fmt_check lint typecheck test
