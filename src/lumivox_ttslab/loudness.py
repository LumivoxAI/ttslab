"""Opt-in loudness processing for complete mono S16LE recordings."""

import math
from dataclasses import dataclass

_MAX_PEAK = math.floor(32768 * 10 ** (-1 / 20))


@dataclass(frozen=True, slots=True)
class NormalizationResult:
    """Original and achieved integrated LUFS, with gain before S16 rounding."""

    pcm: bytes
    input_lufs: float | None
    output_lufs: float | None
    gain_db: float


def measure_loudness(pcm: bytes, *, sample_rate: int) -> float | None:
    """Return integrated LUFS, or None without a complete, audible 400 ms block."""
    if not isinstance(sample_rate, int) or not 8000 <= sample_rate <= 96000 or sample_rate % 10:
        raise ValueError("sample_rate must be an integer multiple of 10 Hz from 8000 to 96000")
    if not isinstance(pcm, bytes):
        raise TypeError("expected mono S16LE bytes")
    if len(pcm) % 2:
        raise ValueError("expected complete 16-bit samples")
    if len(pcm) // 2 < sample_rate * 4 // 10:
        return None

    try:
        import numpy as np
        from loudness import integrated_loudness
    except ImportError as exc:
        raise ImportError("install lumivox-ttslab[loudness] to measure loudness") from exc

    samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32)
    samples *= 1 / 32768
    level = float(integrated_loudness(samples, sample_rate))
    return None if level == -math.inf else level


def normalize_loudness(pcm: bytes, *, sample_rate: int, target_lufs: float) -> NormalizationResult:
    """Apply one gain capped at +12 dB and −1 dBFS sample peak. Never boost below −50 LUFS."""
    if isinstance(target_lufs, bool) or not isinstance(target_lufs, (int, float)) or not math.isfinite(target_lufs):
        raise ValueError("target_lufs must be a finite number")
    level = measure_loudness(pcm, sample_rate=sample_rate)
    if level is None:
        return NormalizationResult(pcm, None, None, 0.0)

    import numpy as np

    samples = np.frombuffer(pcm, dtype="<i2")
    # Widen before negating: -32768 has no positive int16 counterpart.
    peak = max(-int(samples.min()), int(samples.max()))
    headroom_db = 20 * math.log10(_MAX_PEAK / peak)
    gain_db = min(target_lufs - level, headroom_db, 0.0 if level < -50 else 12.0)
    if not gain_db:
        return NormalizationResult(pcm, level, level, 0.0)

    scaled = samples * (10 ** (gain_db / 20))
    np.rint(scaled, out=scaled)
    output = scaled.astype("<i2").tobytes()
    return NormalizationResult(output, level, measure_loudness(output, sample_rate=sample_rate), gain_db)
