# Stream speech from incremental text

Install `uv add '/path/to/ttslab[f5,normalize,accent]'` for F5 or
`uv add '/path/to/ttslab[silero,normalize]'` for Silero. This API is separate
from the existing `F5TTS.synthesize` and `SileroTTS.synthesize` calls. Importing
`lumivox_ttslab` does not import model runtimes. Pipeline construction loads and
warms the chosen backend; there is no flush or separate warmup call.

With `SpeechPipeline.silero(..., windowed=True)`, a Russian segment can yield
multiple PCM blocks with identical `start`, `end` and `reading`. Play every block
in order; count the text once when `audio.is_final` is true. This ends a segment,
not the stream. `max_pending_audio` counts blocks; speculative credit covers the
entire first segment. Text boundaries do not change. Earlier PCM can cost more
compute and is not bit-identical. English and mixed segments stay whole.
Use `voice_converter=voice` with a built-in `RVCVoice` for windowed conversion.
Short segments may yield a single block. Generic converters require whole segments;
combining them with `windowed=True` raises `ValueError`. By default every `Audio`
ends its segment (`is_final=True`).

In both modes, if no suitable punctuation occurs in 192 characters, Silero
prefers a safe space before и, а, но or или in the second half of that window.
Otherwise it uses the usual space fallback. This is not a syntax guarantee.

For consecutive plain Russian statements ending in periods, Silero can condition
pronunciation on the previous prepared segment in this stream. No extra text wait
or repeated audio. `Audio.reading` and source offsets cover only the new segment.
Questions, mixed scripts, ambiguous joins and pairs over 600 prepared characters
including the separator use independent synthesis. `rvc_context=False` disables
only RVC context, not this text context. Low-level Silero calls remain independent.

Pass an optional [RVC voice](rvc.md) as `voice_converter=` to `SpeechPipeline.silero()` only. The pipeline borrows it and by default converts each complete segment to 24 kHz before delivery. Native `RVCVoice` instances use generated context automatically by default; set `rvc_context=False` to disable it, or `True` to enable it explicitly. Generic converters are unchanged. No fallback on conversion error.

Run the F5 example from the data root with the prepared model and reference files.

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
pronunciation=None, accent_path=None, accent=None, device="cuda",
generation=F5Generation(), max_pending_chars=4096, max_pending_audio=2)` and
`SpeechPipeline.silero(ru_path, *, english_path=None, device="cpu",
ru_voice="xenia", en_voice="en_0", pronunciation=None, accent_path=None,
accent=None, max_pending_chars=4096, max_pending_audio=2,
voice_converter=None, rvc_context=True, windowed=False)` accept `str | Path`. Omitted pronunciation
uses the backend recommendation. For F5, an accent path or shared `RussianAccent`
is required for `stress="auto"` or `"ruaccent"`; for Silero it is required only
for `"ruaccent"`. `accent_path` and `accent` cannot both be set.
`Audio.reading` contains the actual prepared `Reading` for each output segment;
there is no reference transcript logging. `rvc_context` applies only when
`voice_converter` is a native `RVCVoice`: it prepares reusable ContentVec context
from the initial Silero speech and applies it to all converted segments. The
configured Russian voice is used for context generation regardless of segment
language; only Russian xenia has listening evidence. `False` disables context.
Generic converters retain their existing behavior. `pipe.sample_rate` is read-only.
`pipe.stream(speculative=False)` creates the one active stream. `push_text(str)`
accepts arbitrary fragments; preparation waits for sufficient right context.
`end_input()` marks EOF; empty or whitespace-only input is normal EOF.
`commit()` releases speculative generation, and `cancel()` cancels the stream.
Both are idempotent and safe from any thread; neither waits for a blocked writer
or inference. Iterate the stream for `Audio` values with mono S16LE
`pcm`, `sample_rate`, and half-open `start`/`end` offsets into the original
Python string, including whitespace. These are segment offsets, not word times.

There is one synthesis slot. A second stream raises `BusyError` until prior
generation ends or is cancelled, regardless of unread PCM. The blocking
single-writer input queue is bounded by `max_pending_chars` (minimum 64); output
is bounded by `max_pending_audio` blocks (minimum 1). There is one blocking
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
