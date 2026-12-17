---
name: lumivox-ttslab
description: Install lumivox-ttslab, synthesize with Silero or stream Russian Qwen3-TTS from local weights, measure or normalize completed PCM loudness, or write WAV files in Python. Not for speech recognition or device playback.
---

# TTSlab

On Linux with Python 3.13 or 3.14, install the checkout and CPU/CUDA inference extra in the consuming uv project:

```sh
uv add '/path/to/ttslab[silero]'
```

## Stream Russian speech with Qwen3-TTS

Install `uv add '/path/to/ttslab[qwen]'` (or `[silero,qwen]` for both).
Use a BF16-capable NVIDIA GPU, a CUDA 12.8 compatible driver and system SoX.
The extra pins Torch/torchaudio 2.10.0, faster-qwen3-tts 0.5.4, qwen-tts-hf
0.1.1.post1 and Transformers 5.15.1. Do not co-install `qwen-tts` (same import
namespace). Download the complete trusted
[Qwen3-TTS 1.7B RU Stress CF](https://huggingface.co/siriusfreak/qwen3-tts-12hz-1.7b-ru-stress-cf/tree/c16b3af3db3095120efc1ebb73f6522442bcb3b1)
snapshot (Apache-2.0), including `speech_tokenizer/`. It is already merged.
Supply an authorized single-speaker mono WAV (up to 30 s) and its verbatim UTF-8
transcript (1–600 characters after trimming). The adapter requires a local model
folder and processes references locally. `HF_HUB_OFFLINE=1` is optional and
controls Hub access, not voice privacy. Initialize before worker threads:
the upstream loader temporarily redirects stdout and may log model paths.

Check cancellation after the first block and reuse through normal exhaustion:

```sh
export QWEN_MODEL=/local/model
export QWEN_AUDIO=/local/voice/data.wav
export QWEN_TEXT=/local/voice/data.lab
```

```python
import os
from contextlib import closing
from lumivox_ttslab.qwen import QwenTTS

with QwenTTS(os.environ["QWEN_MODEL"], reference_audio=os.environ["QWEN_AUDIO"],
             reference_text=os.environ["QWEN_TEXT"]) as tts:
    with closing(tts.synthesize("Скажи з+амок. На двери висит зам+ок.")) as stream:
        first = next(stream)
        assert tts.sample_rate == 24000 and first and len(first) % 2 == 0
    with closing(tts.synthesize("Добрый день!")) as stream:
        size = sum(map(len, stream))
        assert 0 < size <= 60 * tts.sample_rate * 2
        print(size // 2, "samples")
```

Paths accept `str` or `Path`. Reuse one instance per model. The adapter rereads
both reference files on each utterance and rebuilds the voice on content changes.
Default `warmup=True` captures graphs and finishes one real voice probe; `False`
defers both to first use. Optional `logger` takes a Core logger for one setup result.

Pass one prepared string. Keep the original in the caller: `+` before a Russian
vowel becomes a single combining acute after it. No script routing, general number
or abbreviation expansion. Blank text yields nothing. `max_chars=600` (1–600)
counts trimmed characters. `chunk_size=4` selects 2, 4 or 8 codec frames per
block, not a latency guarantee. `non_streaming_mode=None` or `False` conditions
on text stepwise; `True` uses the full text and may exceed the context limit.
Both stream mono S16LE bytes at 24 kHz. Invalid text raises `ValueError`;
invalid output or truncation beyond 750 frames / 60 s raises `RuntimeError`,
possibly after partial audio.

The first `next()` of a new utterance cancels the previous one. Use `closing`
for early exits and consumer exceptions. Adapter `close()` is idempotent and
waits only for the current block. Resuming an interrupted generator raises
`concurrent.futures.CancelledError`; new synthesis after close raises `RuntimeError`.

## Measure and match completed recordings

Install `uv add '/path/to/ttslab[loudness]'` (NumPy and the native `loudness`
wheel; no model needed). Use `[silero,loudness]` for both. Without the extra,
measurement of a full block raises `ImportError`. Pass complete mono S16LE
`bytes` and the actual integer rate (8000–96000 Hz in multiples of 10).
Never buffer live replies or adjust chunks. Neither synthesis nor WAV export
applies gain automatically.

```python
import math
import struct
from lumivox_ttslab import measure_loudness, normalize_loudness

pcm = b"".join(struct.pack("<h", round(3276.8 * math.sin(math.tau * i / 24))) for i in range(24000))
level = measure_loudness(pcm, sample_rate=24000)
assert level is not None and abs(level + 23) < 0.15
result = normalize_loudness(pcm, sample_rate=24000, target_lufs=-26)
assert result.output_lufs is not None and abs(result.output_lufs + 26) < 0.2
assert result.input_lufs == level and result.gain_db < 0 and len(result.pcm) == len(pcm)
```

Integrated BS.1770 loudness is a float in LUFS. Empty, shorter than 400 ms,
silent or gated-out audio returns `None`; normalization leaves it unchanged.
Odd byte counts, invalid rates and non-finite or boolean targets raise `ValueError`.
Choose a finite target explicitly; for comparison use the lowest measured level.
`NormalizationResult` is immutable. It holds PCM at the same rate and length,
input and remeasured output LUFS (possibly `None`), and the constant gain in dB
before rounding to nearest, ties to even. No compression. Boost is capped at
+12 dB and disabled below −50 LUFS. Measurable clips are attenuated if necessary
to keep sample peaks ≤ −1 dBFS, not a true-peak guarantee. Check the achieved
level: limits, quantization and gating can prevent an exact match.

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
`synthesize(text, ru_voice="xenia", en_voice="en_0")` is a blocking iterator,
serialized per model call on one instance. Override these keyword defaults per
request without reloading weights. `lumivox_ttslab.silero` exposes `RU_VOICES`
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

## Compare local runs in a browser

From the TTSlab checkout (not an installed wheel), run
`just gui --data /path/to/data` (just 1.54+) or
`uv run --extra silero --extra qwen python -m tools.tts_gui --data /path/to/data` and open
`http://127.0.0.1:8080` (`--port` overrides it). Keep the dev group for NiceGUI,
tomli-w and loudness. NiceGUI needs writable `/dev/shm` for POSIX semaphores.
Press Ctrl+C once to cancel pending work, finish the current model call or block and release weights.
Place the pinned weights in `model/silero/` under the data
root or set server paths under «Технические настройки». Select CPU (default)
or an available CUDA GPU there. Both voice selectors stay on the main panel.
English is optional. Edit `tools/tts_gui/phrases.toml` and restart to add examples
(`[[phrases]]` with unique `name` and nonblank `text`). Click «Создать» twice;
verify reuse and pin A and B. Play with A/B keys outside inputs or «A → B».
Use native controls if autoplay is blocked. Matching only attenuates measurable
pinned clips for playback. Download WAV and TOML separately and check matching
stems, original samples, text and settings. TOML contains local paths. This local
single-user tool shares 12 runs across tabs in memory, evicting the oldest
unpinned first.

Both engines load on demand. CPU Silero needs neither CUDA nor Qwen files.
Follow the Qwen requirements above. Select Qwen, enter the snapshot directory in
«Технические настройки Qwen» and select `reference/<id>/data.wav` + `data.lab`
(default `yuliya_gorokhova_v2_short`; reload the page for new directories).
Use 2/4/8 codec frames (default 4); «Весь текст сразу» switches from stepwise
(`None`) to full-text conditioning. Both stream blocks; playback waits for completion.
Changing settings, cancelling or disconnecting discards pending output at a block
boundary (whole call for Silero). Loading another Qwen configuration replaces the old one.
Pin one clip per backend. Check TOML for the reference ID without audio or transcript,
`first_pcm_s` to first nonempty host bytes, `synthesis_s` through exhaustion and
`rtf` = synthesis / audio duration. Timings exclude setup and playback.

## Write a PCM WAV

`write_wav(path, pcm, sample_rate=...)` writes complete mono S16LE `bytes` to
an uncompressed WAV and replaces the destination. It does not resample or play
audio. Odd byte counts and invalid rates raise `ValueError` before opening the
file; oversized RIFF payloads raise `OverflowError`.
