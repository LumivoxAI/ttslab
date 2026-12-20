---
name: lumivox-ttslab
description: Install lumivox-ttslab, use bounded incremental-text SpeechPipeline streams with local Silero or F5, normalize Russian text with NormNorm, mark stress with RUAccent, stream Russian Qwen3-TTS, synthesize with Silero or F5, convert voices with RVC, measure completed PCM loudness, or write WAV files in Python. Not for speech recognition or device playback.
---

# TTSlab

On Linux with Python 3.13 or 3.14, install the checkout in the consuming uv project.
Use `uv add /path/to/ttslab` for WAV alone; combine only the extras required by
the selected guides. Supply trusted local model paths. Keep authorized recordings,
transcripts, derived voice data and synthesized audio local and out of releases.

## Choose by input and output

- **Text arrives in fragments:** [SpeechPipeline](references/pipeline.md) handles bounded input, speculative generation, cancellation and source offsets. Read the selected backend guide for its files. Silero requires normalization; F5 also requires RUAccent and a reference. Use the preparation guide for setup. Russian Silero supports `windowed=True` with or without a built-in RVC voice; read every block and use `Audio.is_final` for segment boundaries.
- **Complete text, Russian or mixed Russian/English:** [Silero](references/silero.md) runs on CPU or CUDA. Each chunk is a complete language run, not streaming within a run.
- **Complete Russian phrase with a voice reference:** [F5](references/f5.md) returns the whole phrase on CUDA. For optional preprocessing of target and transcript use the preparation guide.
- **Complete Russian text, incremental PCM:** [Qwen3-TTS](references/qwen.md) streams blocks on a BF16-capable NVIDIA GPU. Use this guide for reference setup, cancellation and reproducible generation.
- **Voice conversion:** [RVC](references/rvc.md) on CUDA for completed PCM or as `voice_converter=` on `SpeechPipeline.silero()` only. `rvc.create()` selects the catalog default; pass an ID to override it. `Precision.AMP_FP16` is the default; choose `Precision.FP32` or change `voice.precision` without reloading. The blind precision comparison covered Masha only, with whole segments and no index. Read the RVC guide for the exact precision contract, GUI dropdown «Точность вычислений» and runnable examples. Native RVC voices use generated ContentVec context by default in Silero pipelines; standalone contexts can be prepared from at least 8 seconds of complete mono PCM and reused in memory.

- **Text only or preprocessing:** [NormNorm and Russian pronunciation](references/preparation.md) cover number expansion, deterministic user/domain/system stress corrections and backend-specific input types. Read this guide before selecting `RussianPronunciation` or preparing text; keep the written original.
- **Finished PCM:** [write WAV](references/wav.md) without a model or [measure and match loudness](references/loudness.md). Never buffer a live reply for loudness matching.
- **Checkout only:** [browser comparison](references/gui.md) needs the selected engine’s assets and enabled preparation stages. The Silero panel starts with RVC enabled; disable it for CPU-only synthesis. It exposes the effective pronunciation profile, preview, prepared reading and corrections without putting private text in logs; the Silero panel also compares whole-clip inference with completed, non-realtime `SpeechPipeline.silero()` output, including RVC controls and source PCM export. For a [private blind study](references/parity.md), use the Qwen guide only when rendering fresh pairs.

## Integration boundary

Silero can use the preceding Russian statement in the same stream for pronunciation.
This text context is independent of RVC and does not apply to low-level calls.

Synthesis returns mono S16LE bytes. Use the reported sample rate. Keep blocking
inference off the event loop, reuse loaded models and close them after use.
The application owns playback, interruption of delivered audio and transport.
Measure first playable PCM separately from playback and full completion.
