import wave
from pathlib import Path

import pytest

from lumivox_ttslab import write_wav


@pytest.mark.parametrize("rate", [16_000, 48_000])
def test_wav_preserves_samples_and_rate(tmp_path: Path, rate: int) -> None:
    path = tmp_path / "speech.wav"
    pcm = b"\x00\x80\x00\x00\xff\x7f"
    write_wav(path, pcm, sample_rate=rate)
    with wave.open(str(path), "rb") as audio:
        assert audio.getnchannels() == 1
        assert audio.getsampwidth() == 2
        assert audio.getframerate() == rate
        assert audio.getnframes() == 3
        assert audio.readframes(3) == pcm


@pytest.mark.parametrize("pcm, rate", [(b"x", 48_000), (b"", 0), (b"", True), (b"", 2**31)])
def test_invalid_audio_preserves_destination(tmp_path: Path, pcm: bytes, rate: int) -> None:
    path = tmp_path / "speech.wav"
    path.write_bytes(b"original")
    with pytest.raises(ValueError):
        write_wav(path, pcm, sample_rate=rate)
    assert path.read_bytes() == b"original"
