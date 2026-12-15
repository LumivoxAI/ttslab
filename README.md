# TTSlab

[Русская документация](doc/ru/index.md) · [English documentation](doc/en/index.md)

TTSlab (`lumivox-ttslab`) is an embeddable Python library for text-to-speech.
It currently writes mono PCM to WAV. Silero TTS is the first planned backend;
there is no synthesis API or bundled model yet.

From a checkout with uv, just and Python 3.13 or 3.14 on Linux:

```sh
just sync
uv run python -c 'from lumivox_ttslab import write_wav; write_wav("silence.wav", bytes(9600), sample_rate=48000)'
```

[Development](doc/en/development.md) · [Разработка](doc/ru/development.md) · [Agent skill](doc/llm/lumivox-ttslab/SKILL.md) · [Project guide](AGENTS.md)

License: [Apache-2.0](LICENSE). Model artifacts are licensed separately.
