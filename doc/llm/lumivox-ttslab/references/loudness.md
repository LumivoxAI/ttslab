# Measure and match completed recordings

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
