# TTSlab

[Development](development.md) · [English](../en/index.md) · [Русский](../ru/index.md)

Install TTSlab into the consuming uv project from your trusted package or deployment source; inference extras are selected in the project environment. Runtime model files are supplied separately from a trusted deployment, never from this documentation or an automatic download. Consumer RVC setup needs no repository checkout.

For interactive A/B listening from the checkout, use the [local comparison tool](development.md#listening-tool). The checkout-only Fish GUI is a serial listening lane. An opt-in consumer API can also generate offline candidates; see [Fish Speech 1.5](#generate-offline-candidates-with-fish-speech-15).

## Write a PCM WAV

TTSlab writes complete mono S16LE PCM `bytes` to an uncompressed WAV file.
Pass a string or `Path` and the actual sample rate in Hz. `write_wav` replaces
the destination and returns `None`. It does not resample or play audio.
Odd byte counts and invalid rates raise `ValueError` before opening the file;
oversized RIFF payloads raise `OverflowError`.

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

## Generate offline candidates with Fish Speech 1.5

Fish Speech 1.5 is an **opt-in offline candidate generator**, separate from the checkout-only listening GUI. Install the trusted TTSlab package in the consuming uv project; no TTSlab checkout or GUI is required:

```sh
uv add '/path/to/ttslab[fish]'
uv run python -m lumivox_ttslab.fish_setup --data /data
```

Use a native BF16 NVIDIA GPU with a CUDA 12.8 compatible driver. Replace `/data` with your data root. Fish Speech 1.5 is from Fish Audio. The `[fish]` extra supplies all Python dependencies; there is no separate dependency overlay or `uv pip install` step. Provision explicitly from a trusted source. For this example the model directory is `/data/model/fish-speech/fish-speech-1.5/`, and the worker executes trusted Python code from `/data/model/fish-speech/runtime/fish-speech-1.5.0/` (upstream source). The module CLI requires `--data`; both `uv run python -m lumivox_ttslab.fish_setup --data /data` and the installed `fish-setup --data /data` console command are available. Setup downloads only the pinned upstream source and model weights; it does not fetch files implicitly during synthesis. Review the [upstream v1.5.0 code license](https://github.com/fishaudio/fish-speech/blob/v1.5.0/LICENSE), [upstream guide](https://github.com/fishaudio/fish-speech/blob/v1.5.0/docs/en/index.md), and [pinned model files](https://huggingface.co/fishaudio/fish-speech-1.5/tree/275a984d33c33659e39eed41ff5bcd6e67517f4c) before use: the upstream code license and guide disagree, and weights are CC BY-NC-SA 4.0. No permission to use generated output, voice material or prompts for a particular purpose is implied. Keep inputs, outputs and derived material local unless you have separate authorization.

```python
from pathlib import Path
from lumivox_ttslab.fish import FishError, FishGeneration, FishSpeechTTS

model = Path("/data/model/fish-speech/fish-speech-1.5")
with FishSpeechTTS(model, device="cuda", mode="batch") as tts:
    pcm = tts.synthesize("Сирена. Включи свет.",
                         generation=FishGeneration(seed=42))
    assert tts.sample_rate == 44100 and pcm and len(pcm) % 2 == 0
    texts = ["Сирена.", "Сирена. Включи свет."]
    profiles = [FishGeneration(seed=43), FishGeneration(seed=44)]
    for i, item in enumerate(tts.synthesize_batch(texts, generation=profiles)):
        if isinstance(item, FishError):
            print(i, str(item))
        else:
            print(i, len(item) // 2, "samples")
```

`FishSpeechTTS(model: str | Path, *, device="cuda", mode="batch"|"serial", logger=None)` is a context manager; `close()` is idempotent. `FishSpeechTTS`, `FishGeneration` and `FishError` are exported from `lumivox_ttslab.fish`. It returns mono 44.1 kHz S16LE PCM bytes and does not play or write audio. `FishGeneration` defaults to seed 42, temperature 0.6, top-p 0.9 and repetition penalty 1.2; temperature and repetition penalty are strictly between 0 and 2, top-p is in (0, 1], and seed is uint32. Choose and record seeds explicitly. A seed is a replay input, not a speaker identity or guarantee of identical audio across modes, batch widths or runtime changes.

`mode="serial"` is the original GUI-like single-call lane. `mode="batch"` is an experimental fixed-width-16 CUDA-graph lane; it groups only compatible prompt lengths and sampling settings (seed is independent per item). `synthesize_batch(texts, *, generation=...)` preserves order for 1–256 items. Pass one `FishGeneration` to broadcast settings or one per text; a settings sequence must match the text count. A failed item is returned as `FishError`, not silently replaced. Batch constraints: each trimmed raw text is 1–600 characters, and text plus prompt must fit within 128 encoded positions. Serial retains the 1–600 raw-character limit without this 128-position batch limit. Both cap generation at 1024 new tokens. Input errors raise `ValueError` before inference; single-call failed audio raises `FishError`.

Batch throughput is conditional on GPU, prompt lengths, grouping, and workload; do not assume faster output for every call or extrapolate pilot throughput. Batch and serial exact audio can differ even with the same seed. The API does not automatically label quality, verify words, detect singing, or guarantee speech, natural prosody, correct stress, command onset, identity, or equivalence to another engine. The caller must screen candidates and audit both accepted and rejected clips by ear. A worker failure or GPU exhaustion aborts the call; correct the cause and recreate the instance. Check command wording, omissions, onset/clipping and unrelated or negative prompts for false activations; keep negative examples distinct from positive calls. Keep spoken prosody and singing distinct; ASR match, pitch or waveform diversity alone is not acceptance. Do not treat generated clips as ground truth or automatically label them for training. Avoid selective retries and report failures and unclear cases.

Fish may sing even for spoken commands; a small local listening review found two-sentence punctuation often helped, but this is not a guaranteed remedy and changes timing/context. For task-specific listening guidance and the GUI's serial-only behavior, see the [Fish GUI and QC notes](../llm/lumivox-ttslab/references/gui.md#fish-speech-15).

## Synthesize Russian speech with F5-TTS

Install `uv add '/path/to/ttslab[f5]'` for synthesis. For GUI-equivalent text
preparation, use `uv add '/path/to/ttslab[f5,normalize,accent]'`. F5-TTS requires an NVIDIA GPU with a
CUDA-capable PyTorch runtime and a compatible driver. The `[f5]` extra pins
Torch and torchaudio 2.10.0 and Vocos 0.1.0; it also installs soundfile and
NumPy. Supply local checkpoint and vocabulary files and a Vocos directory; the adapter
never downloads model files.
Choose either ESpeech SFT-256K or RL-V2 and use their shared vocabulary, plus
[charactr/vocos-mel-24khz](https://huggingface.co/charactr/vocos-mel-24khz).
The data-root layout is:

```text
model/f5/sft_256k/espeech_tts_256k.pt
model/f5/sft_256k/vocab.txt -> ../rl_v2/vocab.txt
model/f5/rl_v2/espeech_tts_podcaster.pt
model/f5/rl_v2/vocab.txt
model/vocos/vocos-mel-24khz/config.yaml
model/vocos/vocos-mel-24khz/pytorch_model.bin
```
SFT-256K is [ESpeech-TTS-1_SFT-256K](https://huggingface.co/ESpeech/ESpeech-TTS-1_SFT-256K/tree/2bd8087e9b7e3a89e7b546e2fb1893f2f0ba137c)
(Apache-2.0), checkpoint SHA-256
`8a615f95dfc731f31c5d1431b1918c6dee98568cf3bd66cf5fe567ada9b440f3`.
Its upstream vocabulary is byte-identical to RL-V2 (`2a05f992e00af9b0bd3800a8d23e78d520dbd705284ed2eedb5f4bd29398fa3c`);
use this shared vocabulary or an identical verified copy. RL-V2 is from
[ESpeech-TTS-1_RL-V2](https://huggingface.co/ESpeech/ESpeech-TTS-1_RL-V2/tree/f582b6e5897fe8a5835059405a8439d13bdf7684)
(Apache-2.0); local `espeech_tts_podcaster.pt` is upstream `espeech_tts_rlv2.pt`
with SHA-256 `2422df03cd4e939411edae06ab063b89340f70a6dee8cdeab812c4add1bdaa6c`.
Vocos `config.yaml` and `pytorch_model.bin` hashes are
`da9033922f969a47f0c160010226919e59f27761fd5066f3828d46de6650b0fc` and
`97ec976ad1fd67a33ab2682d29c0ac7df85234fae875aefcc5fb215681a91b2a`.
Artifacts and references are not bundled; review upstream model and vocoder terms.


Use a local single-speaker mono WAV and its verbatim UTF-8 transcript at
`reference/<id>/data.wav` and `reference/<id>/data.lab`. Keep reference material
local and authorized; F5 accepts references up to 12 seconds. The API blocks
for one complete phrase (at most 600 trimmed characters and 30 seconds estimated
including reference) and returns complete mono S16LE PCM at 24 kHz. This is not streaming synthesis.

```python
from pathlib import Path
from lumivox_ttslab.f5 import F5Generation, F5TTS
from lumivox_ttslab import RussianPronunciation

root = Path("/local/data")
pronunciation = RussianPronunciation.f5()
with F5TTS(root / "model/f5/sft_256k/espeech_tts_256k.pt",
           root / "model/f5/sft_256k/vocab.txt",
           root / "model/vocos/vocos-mel-24khz",
           device="cuda", pronunciation=pronunciation,
           accent_path=root / "model/ruaccent/570b67d7dd5f76feeccaee992aada4b3cd7aac3a") as tts:
    reading = tts.prepare("Скажи з+амок.")
    pcm = tts.synthesize(
        reading,
        reference_audio=root / "reference/my-voice/data.wav",
        reference_text=(root / "reference/my-voice/data.lab").read_text(encoding="utf-8"),
        generation=F5Generation(seed=42, speed=1.0, steps=16),
    )
    assert tts.sample_rate == 24000 and pcm and len(pcm) % 2 == 0
```

For RL-V2 instead, use `model/f5/rl_v2/espeech_tts_podcaster.pt` and
`model/f5/rl_v2/vocab.txt` in the same constructor.

`F5TTS(checkpoint, vocab, vocos, *, device="cuda", pronunciation=None,
accent_path=None, accent=None, logger=None)` takes explicit `str` or `Path` files
for checkpoint and vocabulary, and a Vocos directory containing `config.yaml` and
`pytorch_model.bin`. Use `cuda` or `cuda:N`; there is no CPU fallback. Omitting
`pronunciation` uses `RussianPronunciation.f5()`. `auto` and `ruaccent` require
exactly one local `accent_path` or shared `RussianAccent`; other modes reject either.
`F5Generation` is immutable. Both models default to `seed=42`, `speed=1.0`,
`steps=16` in the API and GUI. Supported ranges are seed 0–2147483647,
speed 0.3–2 and steps 4–64. `synthesize` accepts `cancel` as a
`threading.Event`; cancellation raises `concurrent.futures.CancelledError`
between Euler steps. Use `close()` or a context manager to release resources.
F5 applies its pronunciation config to strings and accepts `Reading` from
`tts.prepare()` for either the target or `reference_text`, bypassing repeated
preparation. Keep manual `+` and acute marks;
normalization is separate, so call `RussianNormalizer.prepare` only when number
expansion or other normalization is desired. Target and reference are prepared
consistently by the adapter.

## RVC voice conversion

Download [W640 v1.0.0](https://huggingface.co/LumivoxAI/silero-rvc-bridge/tree/v1.0.0) (`model.safetensors` and `model.sha256`) into `root/bridge/` without login. Check the digest below. CC BY-NC-SA 4.0; Silero and voice weights are separate.

Maintainers only: [validate or publish the approved W640 pair](../llm/lumivox-ttslab/references/training.md#publication). Consumers need no publishing credentials.

Install the trusted TTSlab package with `[silero,normalize,rvc]` in the consuming uv project for Russian Silero with W640 voice conversion on CUDA. `[rvc-index]` is optional and adds FAISS retrieval. `RVC(root, device="cuda", logger=None)` always loads `root/bridge/model.safetensors` and its adjacent `root/bridge/model.sha256`; the digest file contains 64 hexadecimal SHA-256 characters. The known approved artifact example has SHA-256 `a6dad13e1f0afb84ade58cb8a247a6c7a109e397872c7aa9ec2422d4957fa9c8`; compatible local W640 artifacts may use another matching digest. Deploy the model and digest with the selected voice and `model/silero-tts/v5_6_ru.pt` from a trusted deployment. Consumer setup needs no checkout, training code or teacher models.

Create a voice with `rvc.create(voice_id=None, pitch=0, index_rate=0.0, protect=0.5, precision=Precision.AMP_FP16)`. The generator is loaded and warmed when created; `voice.precision` is mutable. Conversion is available only through `SpeechPipeline.silero()` on CUDA, with Russian `xenia`, no `english_path` and `windowed=False`. English/mixed segments and prepared segments of at least 41 seconds are unsupported. There is no classic RVC mode, standalone `convert()`, generic converter, context PCM or source-audio export. The GUI enables RVC by default when installed and has no mode switch. See the [RVC deployment guide](../llm/lumivox-ttslab/references/rvc.md).

## Stream speech from incremental text

`SpeechPipeline` and `SpeechStream` provide bounded, single-stream incremental
text synthesis. Install the matching backend and required text preparation:

```sh
uv add '/path/to/ttslab[f5,normalize,accent]'
# or: uv add '/path/to/ttslab[silero,normalize]'
```

This API is distinct from `F5TTS.synthesize` (complete-phrase PCM) and
`SileroTTS.synthesize` (low-level chunks). It does not import model runtimes at
package import time. Construction loads and warms the selected backend; there is
no separate flush or warmup operation. Models and references remain local.

With `SpeechPipeline.silero(..., windowed=True)`, a Russian segment can yield
multiple PCM blocks with identical `start`, `end` and `reading`. Play every block
in order; count the text once when `audio.is_final` is true. This ends a segment,
not the stream. `max_pending_audio` counts blocks; speculative credit covers the
entire first segment. Text boundaries do not change. Earlier PCM can cost more
compute and is not bit-identical. English and mixed segments stay whole.
Windowed generation is available only without RVC; RVC requires `windowed=False`.
Short segments may yield a single block. By default every `Audio`
ends its segment (`is_final=True`).

In both modes, if no suitable punctuation occurs in 192 characters, Silero
prefers a safe space before и, а, но or или in the second half of that window.
Otherwise it uses the usual space fallback. This is not a syntax guarantee.

For adjacent plain Russian statements ending in periods, `SpeechPipeline.silero()`
can use the previous prepared segment for pronunciation without waiting for more
text. Only new speech is returned. Questions, mixed-language segments, unsafe
alignment and over-budget pairs use independent synthesis. This does not change
source offsets or readings. This text context is independent of voice conversion.

```python
from pathlib import Path
from lumivox_ttslab import (SpeechPipeline, SpeechStream, Audio, BusyError,
                            SynthesisError, InputTooLong, UnsupportedText)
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
pronunciation=None, accent_path=None, accent=None, device="cuda",
generation=F5Generation(), max_pending_chars=4096, max_pending_audio=2)` and
`SpeechPipeline.silero(ru_path, *, english_path=None, device="cpu",
ru_voice="xenia", en_voice="en_0", pronunciation=None, accent_path=None,
accent=None, max_pending_chars=4096, max_pending_audio=2,
voice_converter=None, windowed=False)` accept `str` or `Path`. Use `[f5,normalize,accent]` or
`[silero,normalize]` respectively. `pipe.sample_rate` is read-only.
`pipe.stream(speculative=False)` creates a single active stream. `push_text(str)`
accepts arbitrary fragments (including whitespace); right context is preserved
until a source segment can be prepared. `end_input()` declares EOF. Empty or
whitespace-only input is normal EOF. `commit()` releases speculative generation;
`cancel()` cancels the stream. Both are idempotent and safe from any thread and
never wait for a blocked writer or inference. A `SpeechStream` is independently
iterable; each `Audio` has `pcm`, `sample_rate`, and half-open `start`/`end`
character offsets into the original Python string, including whitespace. These
are segment offsets, not word timestamps.

There is one synthesis slot per pipeline. A second stream raises `BusyError` until
generation ends or is cancelled, regardless of unread PCM. Input writing blocks
under bounded backpressure. `max_pending_chars` must be at least 64 and
`max_pending_audio` at least 1. There is one blocking reader. `wait_drained()`
waits for physical worker completion, not for the consumer to read buffered PCM.
`concurrent.futures.CancelledError` reports cancellation during iteration.
`pipe.close()` cancels an active stream and joins its worker; context management
is preferred. `SpeechStream`, `Audio`, `BusyError`, `SynthesisError`,
`InputTooLong` and `UnsupportedText` are also exported from `lumivox_ttslab`.
`SynthesisError` is the base runtime failure; `InputTooLong` and
`UnsupportedText` identify backend preparation failures. Oversized source
segments are backtracked to a source boundary; unsupported content is never
silently dropped or substituted.

For long streams run the writer and reader independently. Keep `commit()` and
`cancel()` on a separate control path: either queue can stall the writer. Drain
output concurrently with `wait_drained()` or cancel first. The host gates
speculative playback and discards delivered audio on interruption.

With `speculative=True`, at most one source segment may be generated ahead of
`commit()`, even after EOF. Ordinary streams have no credit limit.
Segment boundaries preserve original source offsets and can
include surrounding whitespace. Neither backend provides word-level timing.

Use [F5 setup](#synthesize-russian-speech-with-f5-tts) for CUDA and local artifacts.
NormNorm then RUAccent prepare both transcript and target. Prepared characters
must be in the F5 vocabulary. Silero uses NormNorm with native Russian stress;
ASCII Latin runs require English weights. Its 600 prepared characters and 60 s
of audio apply per segment across all runs. Both reject unresolved digits;
verify critical readings and keep authorized references local.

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

### Reproducible Qwen generation

`QwenGeneration` is immutable.

Defaults are `seed=42`, `temperature=0.9`, `top_k=50`, `top_p=1.0`,
`do_sample=True` and `repetition_penalty=1.05`. Seeds are integers from 0 through
4294967295, or `None` for a fresh random seed. Temperature and repetition penalty
must be finite and greater than zero; `top_k` is an integer ≥ 0 (zero disables
that limit), and `top_p` is in `(0, 1]`. Use `generation` on `QwenTTS` for an
instance default, or pass it to `synthesize` to replace the complete settings for
that request.

The seed covers both Talker and Predictor. Other controls affect only Talker;
Predictor still samples even with `do_sample=False`.
Per-block CUDA RNG state is restored, so this does not seed the process globally.
Avoid concurrent unrelated sampling on the same GPU while synthesizing. With the
same inputs, settings and environment, a replay is intended to reproduce the
same output; it does not preserve speaker identity across different text. For
replay, use an explicit numeric seed (including in GUI auto-seed mode) and keep
model, reference files and all other settings unchanged.

## Design Russian speech with Qwen3-TTS

Install `uv add '/path/to/ttslab[qwen]'` and use the separate local VoiceDesign
checkpoint, including `speech_tokenizer/`. `QwenVoiceDesignTTS(Path(...))` needs
no audio or transcript reference. `synthesize(text, *, instruct, generation=...)`
yields one complete 24 kHz mono S16LE block; join it when a complete buffer is
needed. `synthesize_batch(...)` returns an ordered list of complete blocks with
string broadcasting or index-paired sequences. See the skill's shared
[VoiceDesign setup, runnable examples, batch guidance and prompt candidates](../llm/lumivox-ttslab/references/qwen.md#qwen-voicedesign-complete-russian-speech-without-a-reference).
Use 1–32 nonblank pairs; start with 8–16 short phrases on a 16 GB RTX 5070 Ti.
Long outputs can exhaust memory. Save the seed, order and batch boundaries;
regrouping changes the audio. Candidate prompts are not guaranteed controls.

## Normalize Russian text

Install `uv add '/path/to/ttslab[normalize]'`. This extra uses
[NormNorm 0.2.1](https://github.com/usunrise88/NormNorm),
provided as a GitHub wheel for Linux x86_64 with glibc 2.34 or newer. It needs no
model weights and performs no downloads. The normalizer leaves contextual ё
restoration to the accent stage.
Both normalization and accentuation are off unless you call them.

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

`NormalizedText` is frozen and stores both the exact `.original` and the
`.normalized` string. Manual stress marks are preserved. Literal `C++` does not
ensure correct pronunciation. Check readings for ambiguous units, addresses
and case endings; write critical values in words when necessary.

Reuse one normalizer. For `[normalize,accent]`, set `RUACCENT_DIR` as below.
Pass the entire result to retain the written original:

```python
import os
from lumivox_ttslab.normalization import RussianNormalizer
from lumivox_ttslab.accent import RussianAccent

normalized = RussianNormalizer().prepare("В душе температура +5 °C.")
accented = RussianAccent(os.environ["RUACCENT_DIR"]).prepare(normalized)
assert accented.original == normalized.original
print(normalized.original, "→", normalized.normalized, "→", accented.marked)
```

To bypass normalization, pass the original string to accentuation; to bypass
accentuation, pass the normalized string to Silero and leave its native
stress/ё/homograph prediction enabled. To disable those native predictions, pass
the final `AccentedText` instead.
For Qwen, pass `.normalized` or your original string; do not apply external
accentuation or supply external stress marks. Use the [listening tool](development.md#listening-tool)
to preview each stage without loading a synthesizer.

## Prepare Russian pronunciation

`RussianPronunciation` provides selective pronunciation corrections independently
of number expansion and other normalization. Rules only add stress notation before
a vowel or `ё`, preserve letters and case, and do not infer morphology or resolve
contextual `е/ё`. Explicit `+`, combining acute and written `ё` take precedence
over user, domain and system rules. Within each tier, conflicts resolve leftmost
first, then by longest match, then declaration order. The narrow system defaults
correct `сколько и все` only before a real ending or dash, and `всё равно`; there
is no global rewrite of `все` or `равно`.

```python
from lumivox_ttslab import RussianPronunciation, PronunciationRule

config = RussianPronunciation(
    stress="auto", rules=True,
    user=(PronunciationRule("имя", "и+мя"),),
)
without_system_rules = config.set(rules=False)
assert config.rules and not without_system_rules.rules
```

`RussianPronunciation`, `PronunciationRule` and `Reading` are exported from
`lumivox_ttslab`. `RussianPronunciation(*, stress="auto"|"none"|"ruaccent",
rules=True, user=(), domain=())` is frozen. `.set(**changes)` returns a new config and
`rules` toggles system rules only. Each dictionary is a tuple of
`PronunciationRule(pattern, replacement, regex=False)`: literals match a word or
phrase, regex supports backreferences, and both are case-insensitive. Rule
compilation needs no model artifacts. Recommendations are
`RussianPronunciation.silero()` (`auto`, rules on), `.f5()` (`ruaccent`, rules
on) and `.qwen()` (`auto`, rules off).

Silero supports `auto`, `none` and `ruaccent`; `none` disables native stress and
ё handling. F5 supports `auto`, `none` and `ruaccent`; both `auto` and `ruaccent`
use RUAccent Small, while `none` skips it. Qwen accepts only `auto` with rules
disabled and rejects custom rules or explicit external stress. Do not run two
full accentors. Install `[accent]` and supply either a local `accent_path` or a
shared `RussianAccent` object for Silero `ruaccent` or F5 `auto`/`ruaccent`;
provide exactly one, and neither is accepted when unused.

Omitting `pronunciation=` on model constructors or `SpeechPipeline.silero()` /
`.f5()` selects that backend's recommendation; `QwenTTS` also accepts it. The low-level adapter `prepare(text)` returns `Reading(original, text, corrections)`;
for example, `reading = tts.prepare("Это имя.")` applies the configured rules.
Synthesis accepts either a string (prepared using its config) or a `Reading`
(already prepared; bypasses preparation). Silero additionally accepts legacy
`AccentedText` as prepared input. F5 applies the same preparation to target and
reference transcript. Keep `Reading.original` for display and source offsets;
only its prepared text goes to the model. Pipelines expose each segment's actual
reading as `Audio.reading`; reference transcripts are not logged.

Standalone `RussianAccent` remains available for applications that need direct
RUAccent output. Install `[accent]` and download the trusted local Small snapshot
once outside the library; reuse a CPU instance. See the
[full artifact command](../llm/lumivox-ttslab/references/preparation.md#prepare-russian-pronunciation).
`AccentedText` retains exact `.original` and
`.marked` uses `+` before a stressed vowel and restores ё. Manual `+` and acute
marks take precedence. Review important readings and listen; a correct mark does
not guarantee correct speech.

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
Select voices per call: `tts.synthesize(text, ru_voice="aidar", en_voice="en_7")`.
`lumivox_ttslab.silero.RU_VOICES` lists `aidar`, `baya`, `kseniya`, `xenia` and
`eugene`; `EN_VOICES` lists `en_0` through `en_117`. Invalid or random voices
raise `ValueError` on iteration. Changing voices does not reload weights.
Warmup uses the defaults, not every speaker.
Each chunk is a complete Russian (default `xenia`) or ASCII Latin (default `en_0`) run, mono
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
