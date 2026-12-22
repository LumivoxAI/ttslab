# RVC voice conversion

Install the trusted TTSlab package with `[silero,normalize,rvc]` in the consuming uv project for CUDA Silero with RVC. `[rvc-index]` is optional and adds FAISS retrieval. Consumer deployment needs only the Silero model, the RVC deployment artifacts, and the selected voice. Obtain those files from a trusted deployment; consumer setup does not require this checkout, training code, teacher models, or research data. The library does not download model files or play audio. Use only authorized local voice data.

## Deployment artifacts

Under the directory passed to `RVC`, deploy:

```text
model/rvc/
├── bridge/
│   ├── model.safetensors
│   └── model.sha256
└── voices/
    └── <voice-id>/
        ├── model.pth
        ├── voice.toml       # optional display name
        └── model.index      # optional; requires [rvc-index]
model/silero-tts/v5_6_ru.pt
```

`bridge/model.sha256` must be deployed alongside `model.safetensors` and contain its 64-character hexadecimal SHA-256 digest. The previously approved trusted artifact is a known example with digest `a6dad13e1f0afb84ade58cb8a247a6c7a109e397872c7aa9ec2422d4957fa9c8`; compatible local W640 artifacts can use their own matching digest file. Do not treat that example digest as a requirement for every compatible artifact. Voice generators are exported v2 F0 HiFi-GAN checkpoints at 40 or 48 kHz, speaker 0. `voice.toml` may contain `name = "Display name"`; without it, the ID is displayed. An index is optional and must match its voice. Deploy all files from trusted sources together; do not put training checkpoints or teacher models in production.

The Silero model is the Russian v5.6 model at `model/silero-tts/v5_6_ru.pt`. No English model is used with the supported RVC configuration. No standalone PCM conversion API, classical RVC mode, context PCM, generic converter support, windowed conversion, or source-audio export is provided.

Download `model.safetensors` and `model.sha256` from [W640 v1.0.0](https://huggingface.co/LumivoxAI/silero-rvc-bridge/tree/d4c5943b44464b94487f809629b16f284adabbb5) into `root/bridge/` without login (CC BY-NC-SA 4.0). Verify against the approved digest above.

## API
`RVC(root, device="cuda", logger=None)` loads the W640 bridge artifact and catalog. The `root` is the RVC data directory (for example `"model/rvc"`); `device` may be `"cuda"` or `"cuda:N"`. There is no mode flag or fallback. `rvc.create(voice_id=None, pitch=0, index_rate=0.0, protect=0.5, precision=Precision.AMP_FP16)` returns an `RVCVoice`; it loads and warms the selected voice. `voice.precision` is mutable. `pitch` is integer semitones from −24 to 24. A positive `index_rate` requires the matching installed index; there is no silent fallback. `protect` controls retrieval protection. The bridge has no RMS-mix option.

Pass a deployed voice ID as `voice_id` when selecting a voice. Reuse and close the RVC and voice objects with context managers.

Conversion is available only through `SpeechPipeline.silero()`, passing the RVC voice as `voice_converter`. Use CUDA with Russian voice `xenia`, omit `english_path`, and set `windowed=False`. English and mixed-language segments are unsupported. Prepared segments of 41 seconds or longer are rejected. The pipeline uses no prior segment context for conversion and exposes no source-PCM export.

```python
from lumivox_ttslab import SpeechPipeline, write_wav
from lumivox_ttslab.rvc import RVC

with RVC("model/rvc", device="cuda") as rvc:
    with rvc.create() as voice:
        with SpeechPipeline.silero(
            "model/silero-tts/v5_6_ru.pt", device="cuda", ru_voice="xenia",
            voice_converter=voice, windowed=False,
        ) as pipe:
            stream = pipe.stream()
            stream.push_text("Как прошёл твой день?")
            stream.end_input()
            pcm = b"".join(block.pcm for block in stream)
            write_wav("converted.wav", pcm, sample_rate=pipe.sample_rate)
```

## Local recipe boundary

Maintainers may use `recipes/silero-rvc` for setup, preparation, training, evaluation, listening, export and clean. Its recipe is independent of study data and existing data directories; `clean` preserves deployed weights. Export writes the bridge model and adjacent digest together. This local workflow is not part of consumer installation; consumers deploy the model, digest, voice and Silero weights from a trusted deployment.
