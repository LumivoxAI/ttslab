---
name: lumivox-ttslab
description: Use lumivox-ttslab from Python for local Silero synthesis, Russian Silero → RVC synthesis and W640 adapter training, text preparation, Qwen3-TTS, F5-TTS or opt-in offline Fish Speech 1.5 candidate generation, completed-PCM loudness, WAV writing, or the checkout-only listening GUI including Fish Speech 1.5 speech vs singing review for wake-word prompts. Not for speech recognition or device playback.
---

# TTSlab

On Linux with Python 3.13 or 3.14, install the package in the consuming uv project and choose only the needed extras. Supply trusted local model files; TTSlab does not download weights implicitly. Keep authorized recordings, transcripts, derived voice data and synthesized audio local.

## Choose the task

- **Incremental text:** [SpeechPipeline](references/pipeline.md) supports bounded input, cancellation and source offsets. `SpeechPipeline.silero()` can optionally use an RVC voice converter; read the RVC guide for the required Russian W640 deployment and constraints. The pipeline is windowed only without RVC.
- **Complete Russian or mixed Russian/English text:** [Silero](references/silero.md) runs on CPU or CUDA. Each output block is a complete language run. Workspace weights live under `model/silero-tts/`; pass explicit paths.
- **Complete Russian phrase with a voice reference:** [F5](references/f5.md) returns the whole phrase on CUDA.
- **Russian text with incremental PCM:** [Qwen3-TTS](references/qwen.md) streams blocks on a BF16-capable NVIDIA GPU.
- **Complete Russian text with designed voice, no reference:** [Qwen VoiceDesign](#design-russian-speech-with-qwen-voicedesign) takes a free-form instruction and returns one complete PCM block or an ordered bounded batch.
- **Silero speech with W640 voice conversion:** install `[silero,normalize,rvc]`, optionally adding `[rvc-index]`, and follow [RVC deployment](references/rvc.md). RVC is only available as a converter in `SpeechPipeline.silero()`; there is no classic RVC, standalone PCM conversion, generic converter, context PCM, windowed RVC or source-audio export. The API is `RVC(root, device="cuda", logger=None)` and `rvc.create(voice_id=None, pitch=0, index_rate=0.0, protect=0.5, precision=Precision.AMP_FP16)`. Deploy the bridge artifact with adjacent `model.sha256`, the selected voice, and Silero weights from a trusted deployment. No teacher models or training artifacts belong in production. The GUI enables RVC by default when installed and has no RVC mode switch.
- **Russian text preparation:** [NormNorm and pronunciation](references/preparation.md) explain normalization, stress and backend-specific input types. Keep the written original.
- **Completed PCM:** [write WAV](references/wav.md) without a model or [measure and match loudness](references/loudness.md). Never buffer a live reply for loudness matching.
- **Checkout-only GUI:** run `just gui` and open the printed URL. [Browser listening](references/gui.md) requires local assets for the chosen engines and preparation stages. It is not part of consumer installation.
- **Fish Speech 1.5:** for consumer setup, API semantics, constraints and QC boundaries, follow the [offline candidate generator guide](references/fish.md). It is opt-in and separate from the GUI. The [checkout-only GUI protocol](references/gui.md#fish-speech-15) uses the serial lane and is for local listening only; it is not the fixed-width batch API. Review exact prompts and candidates by ear; do not treat output as automatically labeled, equivalent to another engine, authorized for a corpus or cleared for redistribution. Check upstream code and weights terms and obtain separate permissions for intended uses.
- **Spoken wake-word examples without singing:** use the [Fish Speech 1.5 listening protocol](references/gui.md#fish-speech-15). `Сирена. Включи свет.` may help when a pause is acceptable; for connected speech compare a `, пожалуйста` ending. Neither is guaranteed. Screen each by ear; changing sampling profiles alone did not reliably prevent singing. Keep unusual spoken prosody distinct from singing.
- **W640 artifacts:** for anonymous v1.0.0 downloads see [RVC deployment](references/rvc.md). Maintainers: [train](references/training.md) or [publish the approved export](references/training.md#publication). Never upload training data, teachers or voices.

## Design Russian speech with Qwen VoiceDesign

For local setup, API semantics, runnable single/batch examples, replay limits,
batch caveats, prompt candidates and GUI workflow, use the shared [Qwen
VoiceDesign recipe](references/qwen.md#qwen-voicedesign-complete-russian-speech-without-a-reference).
Candidate prompts are suggestions, not guaranteed controls, especially for
Russian speech. Keep spoken Russian text separate from the free-form instruction.

## Integration boundary

Synthesis returns mono S16LE bytes; use the reported sample rate. Keep blocking inference off the event loop, reuse loaded models and close them after use. The application owns playback, interruption of delivered audio and transport. Measure first playable PCM separately from playback and full completion.
