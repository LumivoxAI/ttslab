---
name: lumivox-ttslab
description: Install lumivox-ttslab, use bounded incremental-text SpeechPipeline streams with local Silero or F5, normalize Russian text with NormNorm, mark stress with RUAccent, stream Russian Qwen3-TTS, synthesize with Silero or F5, measure completed PCM loudness, or write WAV files in Python. Not for speech recognition or device playback.
---

# TTSlab

On Linux with Python 3.13 or 3.14, install the checkout and CPU/CUDA inference extra in the consuming uv project:

```sh
uv add '/path/to/ttslab[silero]'
```

## Synthesize Russian speech with F5-TTS

Install `uv add '/path/to/ttslab[f5,normalize,accent]'` to use F5 with the same
optional text-preparation stages as the GUI. F5-TTS requires an NVIDIA GPU with a
CUDA-capable PyTorch runtime and a compatible driver. The `[f5]` extra pins
Torch and torchaudio 2.10.0 and Vocos 0.1.0; it also installs soundfile and
NumPy. Supply local checkpoint and vocabulary files and a Vocos directory; the adapter
never downloads model files.
Choose SFT-256K from
[ESpeech-TTS-1_SFT-256K](https://huggingface.co/ESpeech/ESpeech-TTS-1_SFT-256K/tree/2bd8087e9b7e3a89e7b546e2fb1893f2f0ba137c)
(Apache-2.0) or RL-V2 from
[ESpeech-TTS-1_RL-V2](https://huggingface.co/ESpeech/ESpeech-TTS-1_RL-V2/tree/f582b6e5897fe8a5835059405a8439d13bdf7684)
(Apache-2.0). Their vocabularies are byte-identical. Under the data root place:

```text
model/f5/sft_256k/espeech_tts_256k.pt
model/f5/sft_256k/vocab.txt
model/f5/rl_v2/espeech_tts_podcaster.pt
model/f5/rl_v2/vocab.txt
model/vocos/vocos-mel-24khz/config.yaml
model/vocos/vocos-mel-24khz/pytorch_model.bin
```

SFT-256K upstream revision is `2bd8087e9b7e3a89e7b546e2fb1893f2f0ba137c`;
checkpoint SHA-256 is `8a615f95dfc731f31c5d1431b1918c6dee98568cf3bd66cf5fe567ada9b440f3`.
The RL-V2 local filename differs from upstream `espeech_tts_rlv2.pt`; its SHA-256
is `2422df03cd4e939411edae06ab063b89340f70a6dee8cdeab812c4add1bdaa6c`.
Both vocabularies have SHA-256
`2a05f992e00af9b0bd3800a8d23e78d520dbd705284ed2eedb5f4bd29398fa3c`.
Vocos config SHA-256 is `da9033922f969a47f0c160010226919e59f27761fd5066f3828d46de6650b0fc`
and weights SHA-256 is
`97ec976ad1fd67a33ab2682d29c0ac7df85234fae875aefcc5fb215681a91b2a`.
Review upstream model and vocoder terms. No weights or reference data are bundled.

Use an authorized local single-speaker mono WAV and its verbatim UTF-8 transcript
at `reference/<id>/data.wav` and `reference/<id>/data.lab` (reference audio up
to 12 seconds). Keep those files local. `F5TTS.synthesize` blocks for one whole
phrase and returns complete mono S16LE PCM at 24 kHz; this is not streaming.
The target is at most 600 trimmed characters, estimated combined reference and
output duration must not exceed 30 seconds. The callable API does not prepare text: pass the final prepared
string and preserve its written original in the caller. Manual `+` stress marks
are supported.

```python
from pathlib import Path
from lumivox_ttslab.f5 import F5Generation, F5TTS
from lumivox_ttslab.accent import RussianAccent
from lumivox_ttslab.normalization import RussianNormalizer

root = Path("/local/data")
normalizer = RussianNormalizer()
accent = RussianAccent(root / "model/ruaccent/570b67d7dd5f76feeccaee992aada4b3cd7aac3a")
def prepare(text: str) -> str:
    return accent.prepare(normalizer.prepare(text)).marked
with F5TTS(root / "model/f5/sft_256k/espeech_tts_256k.pt",
           root / "model/f5/sft_256k/vocab.txt",
           root / "model/vocos/vocos-mel-24khz", device="cuda") as tts:
    pcm = tts.synthesize(
        prepare("Скажи з+амок."),
        reference_audio=root / "reference/my-voice/data.wav",
        reference_text=prepare((root / "reference/my-voice/data.lab").read_text(encoding="utf-8")),
        generation=F5Generation(seed=42, speed=1.0, steps=16),
    )
    assert tts.sample_rate == 24000 and pcm and len(pcm) % 2 == 0
```

For RL-V2, substitute `model/f5/rl_v2/espeech_tts_podcaster.pt` and
`model/f5/rl_v2/vocab.txt`.

`F5TTS(checkpoint, vocab, vocos, *, device="cuda", logger=None)` accepts
checkpoint and vocabulary `str` or `Path` files and a Vocos directory containing
`config.yaml` and `pytorch_model.bin`. `device` is `cuda` or `cuda:N`; no CPU fallback. `F5Generation` is immutable:
both models default to seed 42, speed 1.0 and 16 steps in the API and GUI;
ranges are seed 0–2147483647, speed 0.3–2 and steps 4–64. Switching «Модель F5»
between «SFT-256K» (default) and «RL-V2» preserves the selected step count. `synthesize`
accepts `cancel: threading.Event | None`; cancellation raises
`concurrent.futures.CancelledError` between Euler steps. Use `close()` or a
context manager. For text processing, install `[normalize,accent]` and run
`RussianNormalizer.prepare` followed by `RussianAccent.prepare` separately for
the target and reference transcript; pass each `.marked` to F5 in its
corresponding argument and retain `.original` separately. The GUI enables both
stages by default for target and reference,
with independent switches; the Python API does not apply either automatically.

## Stream speech from incremental text

Install `uv add '/path/to/ttslab[f5,normalize,accent]'` for F5 or
`uv add '/path/to/ttslab[silero,normalize]'` for Silero. This API is separate
from the existing `F5TTS.synthesize` and `SileroTTS.synthesize` calls. Importing
`lumivox_ttslab` does not import model runtimes. Pipeline construction loads and
warms the chosen backend; there is no flush or separate warmup call.

```python
from pathlib import Path
from lumivox_ttslab import SpeechPipeline
from lumivox_ttslab.f5 import F5Generation

with SpeechPipeline.f5(
    Path("model/f5/sft_256k/espeech_tts_256k.pt"),
    Path("model/f5/sft_256k/vocab.txt"),
    Path("model/vocos/vocos-mel-24khz"),
    reference_audio=Path("reference/my-voice/data.wav"),
    reference_text=Path("reference/my-voice/data.lab").read_text(encoding="utf-8"),
    accent_path=Path("model/ruaccent/570b67d7dd5f76feeccaee992aada4b3cd7aac3a"),
    device="cuda", generation=F5Generation(),
) as pipe:
    stream = pipe.stream()
    stream.push_text("Добрый ")
    stream.push_text("день!")
    stream.end_input()
    for audio in stream:
        print(audio.start, audio.end, len(audio.pcm))
```

`SpeechPipeline.f5(checkpoint, vocab, vocos, *, reference_audio, reference_text,
accent_path, device="cuda", generation=F5Generation(),
max_pending_chars=4096, max_pending_audio=2)` and
`SpeechPipeline.silero(ru_path, *, english_path=None, device="cpu",
ru_voice="xenia", en_voice="en_0", max_pending_chars=4096,
max_pending_audio=2)` accept `str | Path`. `pipe.sample_rate` is read-only.
`pipe.stream(speculative=False)` creates the one active stream. `push_text(str)`
accepts arbitrary fragments; preparation waits for sufficient right context.
`end_input()` marks EOF; empty or whitespace-only input is normal EOF.
`commit()` releases speculative generation, and `cancel()` cancels the stream.
Both are idempotent and safe from any thread; neither waits for a blocked writer
or inference. Iterate the stream for `Audio` values with complete mono S16LE
`pcm`, `sample_rate`, and half-open `start`/`end` offsets into the original
Python string, including whitespace. These are segment offsets, not word times.

There is one synthesis slot. A second stream raises `BusyError` until prior
generation ends or is cancelled, regardless of unread PCM. The blocking
single-writer input queue is bounded by `max_pending_chars` (minimum 64); output
is bounded by `max_pending_audio` segments (minimum 1). There is one blocking
reader. `wait_drained()` waits for physical worker completion, not PCM
consumption. Iteration cancellation raises `concurrent.futures.CancelledError`.
`pipe.close()` cancels the active stream and joins its worker. Use a context
manager. `SynthesisError` is the runtime base error; `InputTooLong` and
`UnsupportedText` identify preparation failures. Oversized segments are
backtracked to a source boundary; unsupported text is never substituted or lost.

For long streams run the writer and reader independently. Keep `commit()` and
`cancel()` on a separate control path: either queue can stall the writer. Drain
output concurrently with `wait_drained()` or cancel first. The host gates
speculative playback and discards delivered audio on interruption.

With `speculative=True`, at most one source segment is generated before
`commit()`, including after EOF. `F5Generation` comes from `lumivox_ttslab.f5`.
F5 is CUDA-only; its character vocabulary rejects prepared characters absent
from that vocabulary (no unknown-token substitution). Digits rely on
normalization to Russian words. Other scripts work only if every prepared
character is supported. NormNorm then RUAccent prepare both target and reference.
Silero uses NormNorm and native stress, routing ASCII Latin to English and Cyrillic to Russian; other
scripts are rejected. English requires its optional model. Limits are 600
prepared characters and 60 seconds of audio per segment across runs, including
normalization expansion. Neither backend guarantees pronunciation or speaker
identity; keep authorized references local and review critical speech.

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
from lumivox_ttslab.qwen import QwenGeneration, QwenTTS

profile = QwenGeneration(seed=42, temperature=0.9, top_k=50, top_p=1.0,
                         do_sample=True, repetition_penalty=1.05)
with QwenTTS(os.environ["QWEN_MODEL"], reference_audio=os.environ["QWEN_AUDIO"],
             reference_text=os.environ["QWEN_TEXT"], generation=profile) as tts:
    with closing(tts.synthesize("Скажи з+амок. На двери висит зам+ок.")) as stream:
        first = next(stream)
        assert tts.sample_rate == 24000 and first and len(first) % 2 == 0
    with closing(tts.synthesize("Добрый день!", generation=QwenGeneration(seed=7))) as stream:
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

## Reproducible Qwen generation

`QwenGeneration` is immutable. Its defaults are `seed=42`, `temperature=0.9`,
`top_k=50`, `top_p=1.0`, `do_sample=True` and `repetition_penalty=1.05`.
Pass it to `QwenTTS(..., generation=...)` for an instance default, or to
`tts.synthesize(text, generation=...)` to replace the complete settings for one
utterance. `seed` is an integer 0–4294967295 or `None` for random; temperature
and repetition penalty are finite and >0; `top_k` is integer ≥0 (`0` disables
it), and `0 < top_p <= 1`.

The seed covers both Talker and Predictor. Other controls affect only Talker;
Predictor still samples even with `do_sample=False`.
CUDA RNG state is restored per block and no process-wide seed is set. Avoid
unrelated concurrent sampling on the same GPU. Same inputs and environment are
intended to replay with the same numeric seed, not to preserve speaker identity
across different text. For GUI auto-seed replay, record and reuse the explicit
numeric seed.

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

## Normalize Russian text

Install `uv add '/path/to/ttslab[normalize]'`. This uses
[NormNorm 0.2.1](https://github.com/usunrise88/NormNorm), a GitHub
wheel for Linux x86_64 with glibc 2.34+. It needs no model weights and performs
no downloads. Only the separate accent stage restores contextual ё.
Both stages are optional and off by default.

```python
from lumivox_ttslab.normalization import RussianNormalizer

normalizer = RussianNormalizer()
result = normalizer.prepare("Встреча 12.05 в 14:30, температура +5 °C.")
assert result.original == "Встреча 12.05 в 14:30, температура +5 °C."
assert normalizer.prepare("2 + 2").normalized == "два плюс два"
assert normalizer.prepare("+5 °C").normalized == "плюс пять градусов Цельсия"
assert normalizer.prepare("C++").normalized == "C++"
print(result.normalized)
```

`NormalizedText` is frozen, preserving exact `.original` and `.normalized`
strings, including manual stress. Reuse one normalizer. Check ambiguous units,
addresses and case endings; `C++` stays literal with no spoken-form guarantee.
With `[normalize,accent]`, use `accent.prepare(result)` after loading `accent`
as below. This keeps the written original. Pass the final `AccentedText` to
Silero to disable native stress/ё/homograph prediction. To bypass either stage,
pass the original string to the accentor or `result.normalized` to Silero.
For Qwen use plain text without external stress marks, not `AccentedText`.

## Prepare Russian pronunciation

Use local [RUAccent Small](https://huggingface.co/ruaccent/accentuator-v2) (MIT)
without a synthesizer. Download the trusted snapshot once outside the library:

```sh
uv add '/path/to/ttslab[accent]'
export RUACCENT_DIR=/path/to/local/ruaccent/570b67d7dd5f76feeccaee992aada4b3cd7aac3a
uvx --from huggingface_hub hf download ruaccent/accentuator-v2 \
  --revision 570b67d7dd5f76feeccaee992aada4b3cd7aac3a --local-dir "$RUACCENT_DIR" \
  --include 'homograph_small/*' 'stress_small/*' stress_patch.json.gz
```

Reuse one CPU instance (`threads=4` by default, positive; optional `logger=`).
Missing model directories fail locally. Expand numbers and abbreviations first.

```python
import os
from lumivox_ttslab.accent import RussianAccent

accent = RussianAccent(os.environ["RUACCENT_DIR"])
prepared = accent.prepare("Пока я в душе, выключи чайник.")
assert "д+уше" in prepared.marked and "душе" in prepared.original
```

`AccentedText` retains the exact original. `.marked` restores ё and uses `+`
before a stressed vowel. Manual `+` and combining acute marks take precedence.
For Silero use `[accent,silero]`, set `SILERO_RU` as below and pass the object,
not `.marked`, to disable native Russian stress, ё and homograph prediction:

```python
from lumivox_ttslab.silero import SileroTTS

with SileroTTS(os.environ["SILERO_RU"]) as tts:
    assert next(tts.synthesize(prepared))
```

The character limit includes marks. Pass the original string to bypass external
processing. For the supported Qwen checkpoint only, pass `.marked` for conversion
to combining accents. Do not assume other engines understand `+`. Check the text
first, then listen: a correct mark does not guarantee correct speech.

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
`uv run --extra silero --extra qwen --extra f5 --extra normalize --extra accent --with onnxruntime-gpu==1.25.1 python -m tools.tts_gui --data /path/to/data` and open
`http://127.0.0.1:8080` (`--port` overrides it). Omit the ONNX `--with` outside
the Lumivox workspace. Keep the dev group for NiceGUI, tomli-w and loudness.
NiceGUI needs writable `/dev/shm` for POSIX semaphores.
Press Ctrl+C once to cancel pending work, finish the current model call or block and release weights.
«Нормализовать текст» is available for all engines, «Расставлять ударения и ё» for Silero and F5.
Both stages default on for F5 and off otherwise. The page remembers each engine's switches
separately. Loading F5 replaces Qwen and vice versa.
Click «Обновить предпросмотр» to see «Исходный»,
«Нормализованный» and «С ударениями» without loading TTS or creating audio/history.
Only enabled stages run. Missing optional dependencies or accent artifacts show
an error, never a fallback. Generation and replay use the same pipeline and
snapshot effective input. Qwen receives normalized text but no external stress.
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

All three engines load on demand. CPU Silero needs neither CUDA nor Qwen/F5 files.
Select F5, choose «Референс F5» and «Устройство F5», then adjust seed, speed
and steps. «Повторить» reuses the saved profile; verify the settings in TOML.
F5 cancellation is checked between Euler steps. Keep the same files for replay;
small numerical differences are possible after switching engines.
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

## Blind Parity listening (checkout only)

For a prepared private study run `python .agent/research/parity_ab.py DIRECTORY`
from the checkout and open `http://127.0.0.1:18761/`. No model is loaded.
Replay both or either clip, choose by prosody, revise before revealing scores.
The 12 pairs use balanced random order, matched loudness and identical text and
seed within each ICL vs X-Vector pair. Reuse the directory to resume; responses
are in `answers.json`. Never publish the server, key, recordings or responses.

To prepare a fresh study use the Qwen setup above and the pinned project fixtures
only: the exact snapshot under `ROOT/model/qwen3-tts/qwen3-tts-12hz-1.7b-ru-stress-cf/c16b3af3db3095120efc1ebb73f6522442bcb3b1`
and original `ROOT/reference/yuliya_gorokhova_v2_short/{data.wav,data.lab}`.
Run `uv run --extra qwen python .agent/research/parity_render.py --data ROOT`
(in the Lumivox workspace add `--with onnxruntime-gpu==1.25.1` before `python`).
Wait for all pairs and serve the printed directory under `ROOT/study`.

## Write a PCM WAV

`write_wav(path, pcm, sample_rate=...)` writes complete mono S16LE `bytes` to
an uncompressed WAV and replaces the destination. It does not resample or play
audio. Odd byte counts and invalid rates raise `ValueError` before opening the
file; oversized RIFF payloads raise `OverflowError`.
