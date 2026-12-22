# Synthesize with local Silero weights

Install `uv add '/path/to/ttslab[silero]'`. Set `SILERO_RU` and `SILERO_EN` to local model paths (in the workspace: `$DATA_ROOT/model/silero-tts/v5_6_ru.pt` and `$DATA_ROOT/model/silero-tts/v3_en.pt`). Russian is required;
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
`SileroTTS(ru_path, *, english_path=None, device="cpu", warmup=True,
max_chars=600, pronunciation=None, accent_path=None, accent=None, logger=None)`
accepts the pronunciation settings at construction. `synthesize(text,
ru_voice="xenia", en_voice="en_0")` is a blocking iterator, serialized per model
call on one instance. Override voice defaults per request without reloading
weights. Omitting `pronunciation` uses
`RussianPronunciation.silero()`. `stress="none"` disables native Russian
stress and ё handling; `auto` leaves Silero's native predictions enabled.
`accent_path` and `accent` are mutually exclusive setup options and are accepted
only with `stress="ruaccent"`; provide one local Small asset path or a shared
`RussianAccent` instance. Path construction makes the adapter own its accentor;
a supplied instance is borrowed, thread-safe and may be shared. `prepare(text)`
returns a `Reading`; pass it to the same adapter's `synthesize` to bypass
re-preparation. See [Russian pronunciation](preparation.md#prepare-russian-pronunciation). `lumivox_ttslab.silero` exposes `RU_VOICES`
(`aidar`, `baya`, `kseniya`, `xenia`, `eugene`) and `EN_VOICES` (`en_0` through
`en_117`). Invalid names including `random` raise `ValueError` on iteration.
Only the defaults are warmed. Each mono S16LE chunk at 24 kHz is a complete
Russian or ASCII Latin run, not streaming within a run. Blank input yields
nothing. Exceeding `max_chars` after trimming or 60 s of output raises
`ValueError`. Missing or omitted English weights, unsupported input and lone
`ё` produce spoken Russian notices. Without supported words, decimal digits
are read individually in Russian. Expand numbers in prose first or they vanish.
No general abbreviation expansion or transliteration. Russian stress, ё and
homographs are automatic but fallible; English has no equivalent switch.
Model use is governed by Silero Models'
CC BY-NC-SA 4.0 license, not this package's Apache-2.0 license:
<https://github.com/snakers4/silero-models>.
