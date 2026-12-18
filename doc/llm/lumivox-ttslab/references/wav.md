# Write a PCM WAV

`write_wav(path, pcm, sample_rate=...)` writes complete mono S16LE `bytes` to
an uncompressed WAV and replaces the destination. It does not resample or play
audio. Odd byte counts and invalid rates raise `ValueError` before opening the
file; oversized RIFF payloads raise `OverflowError`.

Install `uv add /path/to/ttslab` without extras. Verify with a temporary file:

```python
import wave
from pathlib import Path
from tempfile import TemporaryDirectory
from lumivox_ttslab import write_wav

with TemporaryDirectory() as directory:
    path = Path(directory) / "clip.wav"
    pcm = bytes(480)
    write_wav(path, pcm, sample_rate=24000)
    with wave.open(str(path)) as clip:
        assert (clip.getnchannels(), clip.getsampwidth(), clip.getframerate()) == (1, 2, 24000)
        assert clip.getnframes() == 240 and clip.readframes(240) == pcm
```
