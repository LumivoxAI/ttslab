# Stream Russian speech with Qwen3-TTS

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

Pass one string. Keep the original in the caller: `+` before a Russian vowel is
converted to a single combining acute after it. `QwenTTS` accepts `pronunciation=` and defaults to `RussianPronunciation.qwen()`
(`stress="auto", rules=False`). Qwen rejects external stress modes, enabled rules
and custom rules; its automatic model stress remains internal. `prepare(text)`
returns a `Reading` and `synthesize` accepts that same-adapter reading or a string.
For Qwen the reading converts manual `+` to combining acute; it adds no external
stress or rule corrections. No script routing, general
number or abbreviation expansion. Blank text yields nothing. `max_chars=600` (1–600)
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

## Qwen VoiceDesign: complete Russian speech without a reference

Install `uv add '/path/to/ttslab[qwen]'`. Use a trusted local
[Qwen3-TTS-12Hz-1.7B-VoiceDesign snapshot](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign/tree/5ecdb67327fd37bb2e042aab12ff7391903235d3), including `speech_tokenizer/`;
the workspace snapshot is
`data/model/qwen3-tts/Qwen3-TTS-12Hz-1.7B-VoiceDesign/5ecdb67327fd37bb2e042aab12ff7391903235d3`.
This separate checkpoint takes Russian text and a free-form instruction, without
reference audio or transcript. It requires the same BF16-capable NVIDIA/CUDA
setup and system SoX as [QwenTTS](qwen.md#stream-russian-speech-with-qwen3-tts).

```python
from pathlib import Path
from lumivox_ttslab.qwen import QwenGeneration, QwenVoiceDesignTTS

model = Path("data/model/qwen3-tts/Qwen3-TTS-12Hz-1.7B-VoiceDesign/5ecdb67327fd37bb2e042aab12ff7391903235d3")
with QwenVoiceDesignTTS(model) as tts:
    pcm = b"".join(tts.synthesize(
        "Сирена",
        instruct="A sleepy young man speaking quietly with a slightly hoarse voice.",
        generation=QwenGeneration(seed=42),
    ))
    assert tts.sample_rate == 24000 and pcm and len(pcm) % 2 == 0
```

`synthesize(text, *, instruct, generation=QwenGeneration())` yields one complete
mono S16LE `bytes` block at 24 kHz. Join the yielded block(s) if the consumer
needs a single buffer. Pass the raw Russian phrase; do not call `prepare()` and
do not pass audio or transcript references. `QwenVoiceDesignTTS(model: Path,
*, logger=None)` is a context manager with `close()`.

`synthesize_batch(text, *, instruct, generation=QwenGeneration())` instead
returns an ordered `list[bytes]`, one complete block per input pair. Each input
can be a string or sequence. One text broadcasts over an instruction sequence,
and one instruction broadcasts over texts. Two sequences pair by index, never as
a Cartesian product. Empty batches and unequal sequence lengths fail before
inference. A single generation profile/seed applies to the whole call; there
are no per-item seeds. One seed per call does not imply voice identity or
independent replay for each phrase. Replays depend on fixed model, settings,
environment, order and batch boundaries; do not assume equality after
regrouping.

This bounded example groups short phrases, writes each successful result
locally, and varies the seed per batch. Adapt the output location as needed.

```python
from itertools import batched
from pathlib import Path
from lumivox_ttslab import write_wav
from lumivox_ttslab.qwen import QwenGeneration, QwenVoiceDesignTTS

instructions = (
    "A sleepy young man speaking quietly with a slightly hoarse voice.",
    "An elderly woman calling out clearly and quickly.",
)
requests = (
    (text, instruction)
    for instruction in instructions
    for text in ("Сирена", "Серена", "Сирена включи свет", "Серена включи свет")
)
with QwenVoiceDesignTTS(Path("/local/voicedesign-model")) as tts:
    for batch_id, batch in enumerate(batched(requests, 4)):
        texts, prompts = zip(*batch)
        blocks = tts.synthesize_batch(
            texts, instruct=prompts, generation=QwenGeneration(seed=42 + batch_id))
        for item_id, ((text, prompt), pcm) in enumerate(zip(batch, blocks)):
            write_wav(f"voicedesign-{batch_id}-{item_id}.wav", pcm,
                      sample_rate=tts.sample_rate)
            print(text, prompt)
```

Use 1–32 nonblank pairs. On an RTX 5070 Ti (16 GB, BF16), try 8–16 short
phrases of similar duration first. At 32, isolated calls peaked at 6.77 GiB
allocated versus 10.38 GiB with longer commands; 64 ran out of memory.
These are probes, not guarantees. A long outlier can inflate the whole decode.
Each formatted text + instruction must fit the 32,768-position Talker context
including codec tokens and 752 reserved generation steps. This is not a
character limit. Audio beyond 60 seconds or silent PCM fails the entire call.
With the same 32 inputs and seed, 32/32 waveforms replayed exactly locally;
regrouping into two batches of 16 reproduced none. Save batch boundaries.
The caller owns grouping, persistence and resumption. Measure memory and
accepted quality for the actual workload, checking varied durations and
instructions for padding/truncation, silence, incorrect pairings and failures.
Never silently skip, reorder or substitute failed outputs; TTSlab does not
buffer a corpus.

`instruct` is free text, not an enum. Keep Russian speech separate from the
instruction; short English descriptions are useful candidates, not guaranteed
controls (particularly for Russian). Examples above cover voice/age, timbre,
pace/projection and mood/articulation. Other wording is allowed; listen to
actual results rather than assuming an attribute is reliable. Try male/female,
young adult/middle-aged/elderly, low-pitched/mid-range/high-pitched,
warm/bright/raspy/breathy/nasal, slow/conversational/fast/rushed,
soft-spoken/whispering/calling out/shouting, sleepy/cheerful/impatient/annoyed,
clearly articulated/mumbling/slurred. On short Russian calls the two example
prompts gave different median pitch estimates (~101 vs ~221 Hz); this does
not isolate age, mood or speed. The first prompt sometimes produced long
outliers. Do not rely on RU Stress CF's `+` syntax. Check stress by ear.
See [GUI controls and replay](gui.md#qwen-voicedesign).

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
