# TTSlab

[Русская документация](doc/ru/index.md) · [English documentation](doc/en/index.md)

TTSlab (`lumivox-ttslab`) is an embeddable Python text-to-speech library. It provides optional local-inference backends for Silero, Qwen3-TTS and F5-TTS
and writes generated mono PCM to WAV. Model weights are not bundled or downloaded
automatically. Silero supports CPU and CUDA; Qwen and F5 require CUDA. Use a
context manager to release model resources. The listening tool compares its supported local backends and can compare whole-clip Silero with the real speech pipeline; the checkout-only Fish GUI is a serial listening lane, while an opt-in Fish API supports offline candidate generation. See [development](doc/en/development.md#listening-tool) and the [Fish API guide](doc/en/index.md#generate-offline-candidates-with-fish-speech-15).

The optional `[normalize]` extra adds [Russian text normalization](doc/en/index.md#normalize-russian-text)
before pronunciation. Its [NormNorm 0.2.1](https://github.com/usunrise88/NormNorm)
Linux x86_64 wheel requires glibc 2.34+;
no weights are needed or downloaded. `[accent]` adds local RUAccent Small on CPU.
`RussianPronunciation` offers backend-compatible automatic stress, selective
user/domain/system rules and immutable per-call preparation; see the
[pronunciation guide](doc/en/index.md#prepare-russian-pronunciation). Keep the
written original and pass a `Reading` from the same adapter to avoid duplicate
preparation.

The optional `[loudness]` extra provides `measure_loudness` and
`normalize_loudness` for complete mono S16LE recordings without a model.
[Match recordings](doc/en/index.md#measure-and-match-completed-recordings)
with one peak-bounded gain; synthesis and WAV writing stay unchanged.

From a checkout with uv, just and Python 3.13 or 3.14 on Linux:

```sh
just sync
uv run python -c 'from lumivox_ttslab import write_wav; write_wav("silence.wav", bytes(9600), sample_rate=48000)'
```

Run `just gui` to [compare the local speech engines](doc/en/development.md#listening-tool)
in a browser. For local noncommercial Fish listening run `just fish-setup` first. The GUI uses the serial control. The separate `[fish]` API generates offline candidates, not verified labels or live replies. Screen singing, stress, word substitutions and incomplete commands; batch output is not equivalent to serial playback. See the [API guide](doc/en/index.md#generate-offline-candidates-with-fish-speech-15). The Russian web UI, local server and TOML writer
are development-only; the library does not play audio. The interface previews the
selected pronunciation profile, prepared readings and applied corrections locally.
For a local blind listening session, see the [Qwen Parity A/B test](doc/en/development.md#blind-parity-test).
The GUI looks for `v5_6_ru.pt` and `v3_en.pt` under `../data/model/silero-tts/`. The Silero panel enables RVC by default when its local deployment is installed; turn it off for CPU-only synthesis. Silero switches among five Russian and 118 English speakers without reloading weights.
The same choices are available per request via `tts.synthesize(text, ru_voice="aidar", en_voice="en_7")`.

[Development](doc/en/development.md) · [Разработка](doc/ru/development.md) · [Agent skill](doc/llm/lumivox-ttslab/SKILL.md) · [Project guide](AGENTS.md)

Silero and Qwen consumer setup, supported behavior and model limitations: see the
[English guide](doc/en/index.md) or [русское руководство](doc/ru/index.md).

The independent `[qwen]` extra adds [Russian Qwen3-TTS streaming](doc/en/index.md#stream-russian-speech-with-qwen3-tts)
on CUDA. Pass a complete phrase and a local voice reference to `QwenTTS`;
consume 24 kHz mono S16LE blocks as they arrive. Weights and references are
loaded locally. No playback or incremental text input. Generation uses a fixed
seed by default (`QwenGeneration(seed=42, ...)`) and exposes sampling controls
with per-request overrides; this is replay-oriented, not a speaker-identity
guarantee across texts. See the [API guide](doc/en/index.md#reproducible-qwen-generation).

The same `[qwen]` extra also provides reference-free `QwenVoiceDesignTTS` for
complete Russian phrases with a free-form voice instruction. It uses separate
Qwen3-TTS-12Hz-1.7B-VoiceDesign local weights; no reference audio or transcript
is passed. `synthesize()` yields one complete 24 kHz mono S16LE block, while
`synthesize_batch()` returns an ordered list for paired/broadcast text and
instruction inputs (1–32 pairs). Measure batch size on the
target GPU; no speedup, safe size or voice-attribute control is guaranteed.
See the [English](doc/en/index.md#design-russian-speech-with-qwen3-tts) and
[Russian](doc/ru/index.md#синтез-русской-речи-с-qwen-voicedesign) guides.

The independent `[f5]` extra adds [F5-TTS](doc/en/index.md#synthesize-russian-speech-with-f5-tts)
on CUDA with selectable ESpeech SFT-256K and RL-V2 checkpoints. In the GUI,
«Модель F5» offers «SFT-256K» (default) and «RL-V2». Pass a complete
phrase and local reference audio/transcript to `F5TTS`; synthesis returns complete
24 kHz mono S16LE bytes (not streaming). Model files are supplied explicitly and
never fetched implicitly. Both the API and GUI default to 16 steps, seed 42
and speed 1.0 for either checkpoint.
The GUI runs Russian normalization then RUAccent Small on both target and
reference by default; each stage can be independently disabled.

Install `[f5,normalize,accent]` or `[silero,normalize]` for bounded incremental text synthesis
through `SpeechPipeline` and `SpeechStream`. See the [streaming pipeline guide](doc/en/index.md#stream-speech-from-incremental-text)
for executable setup, backpressure, cancellation and language limitations; these
APIs do not replace the existing low-level F5 and Silero calls.
Silero may use the preceding Russian statement in the same stream to guide
pronunciation. This text context is independent of RVC voice conversion.
Russian Silero without RVC can use `windowed=True` to yield PCM blocks within a segment. RVC requires `windowed=False`; see the deployment guide for its constraints.

Use `[silero,normalize,rvc]` for W640 voice conversion on CUDA; `[rvc-index]` optionally adds FAISS retrieval. Python uses `RVC(root, device="cuda", logger=None)` and `rvc.create(voice_id=None, pitch=0, index_rate=0.0, protect=0.5, precision=Precision.AMP_FP16)`. Conversion is available only through `SpeechPipeline.silero()` with Russian xenia, no English weights and `windowed=False`; English/mixed segments and prepared segments of at least 41 seconds are unsupported. There is no classic RVC, standalone PCM conversion, generic converter support, context PCM or source-audio export. Deploy W640 model and adjacent 64-hex `model.sha256`, the selected voice, and Silero weights from a trusted deployment. No teacher models or training artifacts are needed in production. GUI enables RVC by default when installed and has no mode switch. See the [RVC deployment guide](doc/llm/lumivox-ttslab/references/rvc.md).

Download `model.safetensors` and `model.sha256` from [W640 v1.0.0](https://huggingface.co/LumivoxAI/silero-rvc-bridge/tree/v1.0.0) into `bridge/` without login (CC BY-NC-SA 4.0).

Maintainers: [check or publish the approved W640 release](doc/llm/lumivox-ttslab/references/training.md#publication) separately from training.

License: [Apache-2.0](LICENSE). Model artifacts are licensed separately.
