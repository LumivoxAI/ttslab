"""Finite audio output for speech synthesis."""

import os
import wave


def write_wav(path: str | os.PathLike[str], pcm: bytes, *, sample_rate: int) -> None:
    """Write mono S16LE samples at their original rate, without resampling."""
    if isinstance(sample_rate, bool) or not isinstance(sample_rate, int) or not 0 < sample_rate <= 0xFFFFFFFF // 2:
        raise ValueError("sample_rate must be a positive integer with a WAV-compatible byte rate")
    if len(pcm) % 2:
        raise ValueError("expected complete 16-bit samples")
    if len(pcm) > 0xFFFFFFFF - 36:
        raise OverflowError("audio exceeds the RIFF size limit")

    with wave.open(os.fspath(path), "wb") as output:
        output.setparams((1, 2, sample_rate, 0, "NONE", "not compressed"))
        output.writeframes(pcm)
