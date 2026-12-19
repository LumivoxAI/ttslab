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
