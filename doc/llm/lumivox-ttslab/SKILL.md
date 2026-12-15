---
name: lumivox-ttslab
description: Install or troubleshoot lumivox-ttslab and write PCM to WAV in Python. Not for speech recognition, device playback or running Silero inference.
---

# TTSlab

On Linux with Python 3.13 or 3.14, run this from the consuming uv project. Replace the path with the TTSlab checkout.

```sh
uv add /path/to/ttslab
```

## Write a PCM WAV

TTSlab writes complete mono S16LE PCM `bytes` to an uncompressed WAV file.
Pass a string or `Path` and the actual sample rate in Hz. `write_wav` replaces
the destination and returns `None`. It does not resample or play audio.
Odd byte counts and invalid rates raise `ValueError` before opening the file;
oversized RIFF payloads raise `OverflowError`.

Silero TTS is planned, not installed. No voice, weights, synthesis API or
model extra is available. To verify output without a model, run this with
`uv run python` (100 ms of silence):

```python
import wave
from tempfile import TemporaryDirectory
from pathlib import Path

from lumivox_ttslab import write_wav

with TemporaryDirectory() as directory:
    path = Path(directory) / "silence.wav"
    write_wav(path, bytes(9600), sample_rate=48000)
    with wave.open(str(path), "rb") as audio:
        assert audio.getparams()[:4] == (1, 2, 48000, 4800)
```
