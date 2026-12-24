# Fish Speech 1.5: offline candidates

Use Fish Audio's reference-free generator for **local noncommercial evaluation**, not live replies or automatic training labels. On Linux with Python 3.13–3.14 use a native BF16 NVIDIA GPU and a CUDA 12.8 compatible driver. Install the trusted package with `[fish]` in the consumer project. Replace the sample paths; no GUI required.

```sh
uv add '/path/to/ttslab[fish]'
uv run python -m lumivox_ttslab.fish_setup --data /data
```

The second command (also `uv run fish-setup --data /data`) downloads and SHA-256 checks [Fish Speech v1.5.0 source](https://github.com/fishaudio/fish-speech/tree/v1.5.0) and [weights, revision 275a984](https://huggingface.co/fishaudio/fish-speech-1.5/tree/275a984d33c33659e39eed41ff5bcd6e67517f4c). For offline deployment copy both `model/fish-speech/runtime/fish-speech-1.5.0/` and `model/fish-speech/fish-speech-1.5/` under the same data root. The worker executes local Python code from the runtime: use trusted files only. Synthesis never downloads assets. Weights are CC BY-NC-SA 4.0; the [Apache code license](https://github.com/fishaudio/fish-speech/blob/v1.5.0/LICENSE) and [upstream guide](https://github.com/fishaudio/fish-speech/blob/v1.5.0/docs/en/index.md) disagree. Installation does not grant corpus, training, upload or redistribution rights. Check the intended use separately.

```python
from pathlib import Path
from lumivox_ttslab.fish import FishError, FishGeneration, FishSpeechTTS

model = Path('/data/model/fish-speech/fish-speech-1.5')
texts = ['Сирена. Включи свет.', 'За окном завыли сирены.', 'Сирена. Включи свет.']
profiles = [FishGeneration(seed=42 + i) for i in range(len(texts))]
with FishSpeechTTS(model, mode='batch') as tts:
    outputs = tts.synthesize_batch(texts, generation=profiles)
    assert len(outputs) == len(texts) and tts.sample_rate == 44100
    for i, item in enumerate(outputs):
        if isinstance(item, FishError):
            print(i, 'failed', str(item))
            continue
        assert item and len(item) % 2 == 0
        print(i, len(item) // 2, 'samples, pending review')
    clip = tts.synthesize(texts[0], generation=profiles[0])
    assert clip and len(clip) % 2 == 0
```

- `FishSpeechTTS(model: str | Path, *, device='cuda', mode='batch', logger=None)` owns one isolated resident process. `cuda:N` selects a device. Optional Core logger reports setup only. Serialize work off the event loop; reuse the instance and close it with `with` or idempotent `close()`. Output is complete mono 44,100 Hz S16LE `bytes`, not a stream.
- Both modes accept raw text, 1–600 characters after stripping. No reference, external normalization or accent stage. Default `batch` also limits the encoded prompt including system context to 128 positions. `mode='serial'` uses the original sequential GUI control and has no 128-position restriction. Both cap generation at 1024 new tokens. There is no automatic switch to serial.
- `synthesize_batch` takes 1–256 texts, returns one `bytes` or `FishError` per index. A single `FishGeneration` broadcasts **including seed**; use an equal-length sequence for independent settings. Keyword defaults: `seed=42` (uint32), `temperature=0.6`, `repetition_penalty=1.2` (both strictly between 0 and 2), `top_p=0.9` (0 < p ≤ 1). Invalid inputs raise `ValueError` for the whole call before inference. Shorten overlong prompts. An unusable clip or token limit is an item error; `synthesize` raises it. Worker failure or GPU exhaustion aborts the call; correct the cause and recreate the instance.
- Batch groups equal encoded lengths and sampling settings except seed, at fixed width 16. Supply a bounded mix of short phrases with repeated lengths; one outlier can stall its group. Measure through accepted PCM on the real mix, not just tokens/s. Keep original text, mode, seed, settings, versions and acceptance reason. Seeds do not identify speakers or preserve audio between modes. The fast mode was **not shown equivalent** to serial on difficult calls.

## Screening

The caller owns screening, retry, quotas and storage. Validate exact words, endings, stress, missing or cut-off commands, artifacts and singing separately. An exact ASR match can still be sung or mispronounced. A singing classifier can prioritize review but can also flag speech. Audit both accepted and rejected examples by ear, stratified by context. Never label a negative from its prompt alone: a spoken target instead of a related inflection invalidates that negative. Keep disputed examples out of training. For spoken requests compare `Сирена. Включи свет.` when a pause is acceptable, or a `, пожалуйста` ending for connected calls. Neither prevents singing. Keep a serial control; do not infer rates from selected disagreements.
