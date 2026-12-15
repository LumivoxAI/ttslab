# TTSlab

[Development](development.md) · [English](../en/index.md) · [Русский](../ru/index.md)

On Linux with Python 3.13 or 3.14, run this in the consuming uv project. Replace the path with the TTSlab checkout to install CPU/CUDA inference dependencies:

```sh
uv add '/path/to/ttslab[silero]'
```

## Write a PCM WAV

TTSlab writes complete mono S16LE PCM `bytes` to an uncompressed WAV file.
Pass a string or `Path` and the actual sample rate in Hz. `write_wav` replaces
the destination and returns `None`. It does not resample or play audio.
Odd byte counts and invalid rates raise `ValueError` before opening the file;
oversized RIFF payloads raise `OverflowError`.

## Synthesize with local Silero weights

Download the upstream files yourself and set `SILERO_RU` and `SILERO_EN` to
their local paths. Russian is required; an available English package is loaded
at construction too. Each file is verified at load time, so only these
pinned artifacts are accepted:

| Voice | Upstream file | SHA-256 |
|---|---|---|
| Russian | `https://models.silero.ai/models/tts/ru/v5_6_ru.pt` | `04cc9b1d08ce38bcaa9d02c488d80d3e6806d17f7eaa7c95982f36a3cbf50b2e` |
| English | `https://models.silero.ai/models/tts/en/v3_en.pt` | `02b71034d9f13bc4001195017bac9db1c6bb6115e03fea52983e8abcff13b665` |

Example, assuming both environment variables point to those files:

```python
import os
from pathlib import Path

from lumivox_ttslab.silero import SileroTTS
from lumivox_ttslab import write_wav

with SileroTTS(Path(os.environ["SILERO_RU"]), english_path=Path(os.environ["SILERO_EN"]),
               device="cuda", warmup=True) as tts:
    pcm = b"".join(tts.synthesize("Привет! Hello!"))
    write_wav("speech.wav", pcm, sample_rate=tts.sample_rate)
```

Use `device="cpu"` (default) without a GPU. `"cuda"` and `"cuda:0"` require
CUDA-enabled Torch and a compatible NVIDIA driver; no automatic CPU fallback.
Construct once before serving turns. Both loaded voices synthesize short probes
before return unless `warmup=False`. Calls are blocking and serialized per instance.
Context exit or idempotent `close()` waits for the current model call and releases
weights, not the shared CUDA cache or context. Further rendering raises `RuntimeError`;
construct a new instance to reload.
Each chunk is a complete Russian (`xenia`) or ASCII Latin (`en_0`) run, mono
S16LE at 24 kHz. Blank input yields nothing. The default limit is 600 trimmed
characters; output is limited to 60 seconds per request. Missing or omitted
English weights, unsupported input and lone `ё` trigger spoken Russian notices.
A wrong digest raises `ValueError` rather than selecting another voice.

Russian stress, ё and homographs are automatic but fallible. There is no
comparable English switch, transliteration or general abbreviation expansion.
Digits without supported words are read individually in Russian; expand numbers
in prose before synthesis or they disappear. No weights are bundled or fetched.
The model artifacts come from
[Silero Models](https://github.com/snakers4/silero-models) under CC BY-NC-SA 4.0;
review that license before use. This package's own license does not cover them.
