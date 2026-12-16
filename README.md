# TTSlab

[Русская документация](doc/ru/index.md) · [English documentation](doc/en/index.md)

TTSlab (`lumivox-ttslab`) is an embeddable Python text-to-speech library. It
provides `SileroTTS` as an optional local-inference backend and writes generated
mono PCM to WAV. Model weights are not bundled or downloaded automatically.
Silero supports CPU and CUDA. Construction warms available voices by default;
use a context manager to release them. Run `just benchmark` with both local
weights for the [assistant latency and VRAM baseline](.agent/research/assistant.md).

The optional `[loudness]` extra provides `measure_loudness` and
`normalize_loudness` for complete mono S16LE recordings without a model.
[Match recordings](doc/en/index.md#measure-and-match-completed-recordings)
with one peak-bounded gain; synthesis and WAV writing stay unchanged.

From a checkout with uv, just and Python 3.13 or 3.14 on Linux:

```sh
just sync
uv run python -c 'from lumivox_ttslab import write_wav; write_wav("silence.wav", bytes(9600), sample_rate=48000)'
```

Run `just gui` to [compare local Silero runs](doc/en/development.md#listening-tool)
in a browser at `http://127.0.0.1:8080`. The Russian UI, NiceGUI and TOML writer
are development-only; the library does not play audio.
Switch among five Russian and 118 English speakers without reloading weights.
The same choices are available per request via `tts.synthesize(text, ru_voice="aidar", en_voice="en_7")`.

[Development](doc/en/development.md) · [Разработка](doc/ru/development.md) · [Agent skill](doc/llm/lumivox-ttslab/SKILL.md) · [Project guide](AGENTS.md)

Silero and Qwen consumer setup, supported behavior and model limitations: see the
[English guide](doc/en/index.md) or [русское руководство](doc/ru/index.md).

The independent `[qwen]` extra adds [Russian Qwen3-TTS streaming](doc/en/index.md#stream-russian-speech-with-qwen3-tts)
on CUDA. Pass a complete phrase and a local voice reference to `QwenTTS`;
consume 24 kHz mono S16LE blocks as they arrive. Set `HF_HUB_OFFLINE=1` before
starting Python. No playback or incremental text input.

License: [Apache-2.0](LICENSE). Model artifacts are licensed separately.
