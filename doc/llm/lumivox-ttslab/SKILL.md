---
name: lumivox-ttslab
description: Install lumivox-ttslab, synthesize with local Silero weights, or write PCM WAV files in Python. Not for speech recognition or device playback.
---

# TTSlab

On Linux with Python 3.13 or 3.14, install the checkout and CPU/CUDA inference extra in the consuming uv project:

```sh
uv add '/path/to/ttslab[silero]'
```

## Synthesize with local Silero weights

Set `SILERO_RU` and `SILERO_EN` to local model paths. Russian is required;
English loads at construction when available. Each file is checked before
loading; a SHA-256 mismatch raises `ValueError`:

- Russian `v5_6_ru.pt`: `04cc9b1d08ce38bcaa9d02c488d80d3e6806d17f7eaa7c95982f36a3cbf50b2e`
- English `v3_en.pt`: `02b71034d9f13bc4001195017bac9db1c6bb6115e03fea52983e8abcff13b665`

Upstream files: <https://models.silero.ai/models/tts/ru/v5_6_ru.pt> and <https://models.silero.ai/models/tts/en/v3_en.pt>.
They are not bundled or downloaded automatically. Example:

```python
import os
from pathlib import Path

from lumivox_ttslab import write_wav
from lumivox_ttslab.silero import SileroTTS

with SileroTTS(Path(os.environ["SILERO_RU"]), english_path=Path(os.environ["SILERO_EN"]),
               device="cuda", warmup=True) as tts:
    pcm = b"".join(tts.synthesize("Привет! Hello!"))
    write_wav("speech.wav", pcm, sample_rate=tts.sample_rate)
```

Verify `speech.wav` with `wave.open`: one channel, two bytes per sample,
24000 Hz and nonzero frames. For WAV alone omit `[silero]` and the models.

Use `device="cpu"` (default) without a GPU. `"cuda"` or `"cuda:N"` requires
CUDA-enabled Torch and a compatible NVIDIA driver; no silent CPU fallback.
Reuse one instance across turns. Paths are strings or `Path`; optional
`logger=None` accepts a Core logger for one setup outcome. By default the
constructor runs three probes per loaded voice before returning. `warmup=False`
skips probes, not loading. Use `with` or call `close()` (safe repeatedly):
wait for the active run, release weights but not the CUDA context or shared
cache. Further rendering raises `RuntimeError`; reload via a new instance.
`synthesize(text)` is a blocking iterator, serialized per model call on
one instance. Each mono S16LE chunk at 24 kHz is a complete Russian (`xenia`)
or ASCII Latin (`en_0`) run, not streaming within a run. Blank input yields
nothing. Exceeding `max_chars` after trimming or 60 s of output raises
`ValueError`. Missing or omitted English weights, unsupported input and lone
`ё` produce spoken Russian notices. Without supported words, decimal digits
are read individually in Russian. Expand numbers in prose first or they vanish.
No general abbreviation expansion or transliteration. Russian stress, ё and
homographs are automatic but fallible; English has no equivalent switch.
Model use is governed by Silero Models'
CC BY-NC-SA 4.0 license, not this package's Apache-2.0 license:
<https://github.com/snakers4/silero-models>.

## Write a PCM WAV

`write_wav(path, pcm, sample_rate=...)` writes complete mono S16LE `bytes` to
an uncompressed WAV and replaces the destination. It does not resample or play
audio. Odd byte counts and invalid rates raise `ValueError` before opening the
file; oversized RIFF payloads raise `OverflowError`.
