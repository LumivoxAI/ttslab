# RVC v2 voice conversion

On Linux, Python 3.13–3.14 and CUDA, install `uv add '/path/to/ttslab[rvc]'`. For retrieval use `[rvc,rvc-index]`; add `silero,normalize` for [SpeechPipeline.silero](pipeline.md). No training tools, playback or downloads. Only use trusted local weights **and indexes**. Check separate permissions before using or sharing a voice.

Under the directory passed to `RVC` install:

- `contentvec/config.json` and `contentvec/pytorch_model.bin` from [Applio ContentVec](https://huggingface.co/IAHispano/Applio/tree/main/Resources/embedders/contentvec); tested weights SHA-256 `d8dd400e054ddf4e6be75dab5a2549db748cc99e756a097c496c099f65a4854e`.
- `rmvpe/rmvpe.pt` from [lj1995](https://huggingface.co/lj1995/VoiceConversionWebUI/blob/e6d0c1a17da07c33557852f9dfa2bd44cc75737d/rmvpe.pt), SHA-256 `6d62215f4306e3ca278246188607209f09af3dc77ed4232efdd069798c4ec193`.
- `voices/<id>/model.pth`: exported v2 F0 HiFi-GAN, 40 or 48 kHz, speaker 0. Optional `voice.toml` with a top-level `name = "Display name"` (defaults to ID); optional matching `model.index` (FAISS L2, 768 dimensions). Example: extract `ru-masha_200e_30600s.pth` and `ru-masha.index` from [ru-masha-200.zip](https://github.com/Friskes/voice-changer/releases/tag/v1.0.0) under `voices/masha/`, renaming them as above. Retain the [Dialogs terms](https://github.com/Friskes/voice-changer/blob/main/model/LICENSE-Dialogs-OpenRAIL.md); SnowieV3.1 pretrain license unspecified.

Optionally set `default_voice = "masha"` in `model/rvc/config.toml` (ID, not display name). `default_voice(root)` returns `VoiceInfo` without loading weights. `rvc.create()` selects that ID, or the lexically first installed ID **only if the file is absent**. Invalid TOML, a missing or unknown ID, or no voices is an error. `rvc.create("masha")` bypasses default selection. Silero in Python does not enable conversion unless you supply the converter.

Run from the data root with [Silero](silero.md) installed (`[silero,normalize,rvc]`):

```python
from lumivox_ttslab import SpeechPipeline, write_wav
from lumivox_ttslab.rvc import RVC, default_voice, list_voices

root = "model/rvc"
print([(v.id, v.name) for v in list_voices(root)])
print(default_voice(root).name)
with RVC(root) as rvc, rvc.create() as voice:
    with SpeechPipeline.silero("model/silero/v5_6_ru.pt", device="cuda", voice_converter=voice, rvc_context=True) as pipe:
        stream = pipe.stream()
        stream.push_text("Как прошёл твой день?")
        stream.end_input()
        pcm = b"".join(block.pcm for block in stream)
        write_wav("converted.wav", pcm, sample_rate=pipe.sample_rate)
```

For standalone conversion of an existing mono S16LE clip (bytes, at least 50 ms), without any TTS backend:

To reuse generated ContentVec context, prepare it once from a complete mono S16LE recording of at least 8 seconds, then pass it to any native RVC voice conversion. Only the first 8 seconds after filtering are used; preparation uses the same GPU as the RVC voice. Keep the context in memory and reuse it across target voices; it is not exported audio or a persistent cache. Conversion without `context` remains supported.

```python
from wave import open as open_wave
from lumivox_ttslab.rvc import RVC

with open_wave("input.wav", "rb") as wav:
    assert wav.getnchannels() == 1 and wav.getsampwidth() == 2
    sample_rate = wav.getframerate()
    pcm = wav.readframes(wav.getnframes())
    assert len(pcm) >= sample_rate * 8 * 2

with RVC("model/rvc", device="cuda") as rvc, rvc.create("masha") as voice:
    context = voice.prepare_context(pcm, sample_rate=sample_rate)
    converted = voice.convert(pcm, sample_rate=sample_rate, context=context)
```

```python
from wave import open as open_wave
from lumivox_ttslab.rvc import RVC
from lumivox_ttslab import write_wav

with open_wave("input.wav", "rb") as wav, RVC("model/rvc") as rvc:
    assert wav.getnchannels() == 1 and wav.getsampwidth() == 2
    with rvc.create("masha") as voice:
        audio = voice.convert(wav.readframes(wav.getnframes()), sample_rate=wav.getframerate())
        write_wav("native.wav", audio.pcm, sample_rate=audio.sample_rate)
```

`RVC(root, *, device="cuda", logger=None)` also accepts `cuda:N`. `voices()` and `list_voices(root)` enumerate IDs and names without opening checkpoints. `create(voice_id=None, *, pitch=0, index_rate=0.0, protect=0.5, rms_mix_rate=1.0, precision=Precision.AMP_FP16)` loads and warms one generator before returning. Reuse it across requests. `Precision` is a strict `enum.Enum`: `Precision.AMP_FP16.value == "amp_fp16"` (default) and `Precision.FP32.value == "fp32"`. For example, `rvc.create("masha", precision=Precision.FP32)` selects FP32 inference. The mutable `voice.precision` property can be changed without reloading the voice. Only generator inference uses CUDA FP16 autocast in AMP mode; generator weights, ContentVec and RMVPE stay FP32. Weights are not statically converted and there is no automatic precision fallback. Pitch is integer semitones −24…24. Positive index rate (≤1) requires a matching index; no silent fallback. Lower protect (0…0.5) reduces retrieval on unvoiced frames. RMS mix 0 follows input volume, 1 keeps generated volume. `voice.sample_rate` is native. Use `output_sample_rate=24000` to resample, `cancelled=event.is_set` to raise `concurrent.futures.CancelledError` between stages. Inference is serialized per engine; repeated calls can differ. Closing the engine closes every voice. Only `SpeechPipeline.silero()` borrows the voice; close the pipeline first. By default conversion runs once per completed segment, preserves original offsets and returns 24 kHz. No per-block Qwen conversion. `RVCVoice.prepare_context(pcm: bytes, *, sample_rate: int) -> RVCContext` requires at least 8 seconds of complete mono S16LE PCM. It filters the input and uses its first 8 seconds on the voice's GPU. A prepared context can be reused with any target voice from the compatible native RVC setup; it remains in memory and does not change standalone conversion defaults. Check for intelligible words, clean consonants and natural endings by listening; successful decoding alone is insufficient.

```python
from lumivox_ttslab.rvc import Precision, RVC

with RVC("model/rvc") as rvc:
    voice = rvc.create("masha", precision=Precision.FP32)
    voice.precision = Precision.AMP_FP16  # switches inference mode without reloading
    voice.close()
```

The blind precision comparison covered Masha only, with whole segments and no index.

For earlier converted PCM use `SpeechPipeline.silero(..., voice_converter=voice, windowed=True)` with a built-in `RVCVoice`. Consume all 24 kHz blocks in order and count each source span once at `audio.is_final`. Russian segments use overlapping conversions; short, English or mixed segments may yield only one block. Expect more processing, potentially different timbre or consonants and no bitwise or exact duration guarantee against whole conversion. Windowed listening evidence covers Masha with generated xenia context in FP32; audition other voices and settings. Standalone `voice.convert()` still takes whole clips.
