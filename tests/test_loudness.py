import math

import numpy as np
import pytest

from lumivox_ttslab import NormalizationResult, measure_loudness, normalize_loudness


def tone(rate: int = 24000, amplitude: float = 0.1) -> bytes:
    wave = np.sin(np.arange(rate) * (2 * math.pi * 1000 / rate))
    return bytes(np.rint(wave * (32768 * amplitude)).astype("<i2"))


@pytest.mark.parametrize("rate", [8000, 16000, 22050, 24000, 44100, 48000, 96000])
def test_ffmpeg_reference(rate: int) -> None:
    # FFmpeg ebur128, mono 1 kHz sine, -20 dBFS peak, S16.
    assert measure_loudness(tone(rate), sample_rate=rate) == pytest.approx(-23, abs=0.15)


@pytest.mark.parametrize("pcm", [b"", bytes(48000), tone(amplitude=0.0001), tone()[:19198]])
def test_no_measurement(pcm: bytes) -> None:
    assert measure_loudness(pcm, sample_rate=24000) is None
    assert normalize_loudness(pcm, sample_rate=24000, target_lufs=-18) == NormalizationResult(pcm, None, None, 0)


def test_first_complete_block() -> None:
    assert measure_loudness(tone()[:19200], sample_rate=24000) == pytest.approx(-23, abs=0.15)


@pytest.mark.parametrize("target, expected_gain", [(-30, -7), (-18, 5), (-5, 12)])
def test_constant_gain(target: float, expected_gain: float) -> None:
    pcm = tone()
    result = normalize_loudness(pcm, sample_rate=24000, target_lufs=target)
    assert result.input_lufs == pytest.approx(-23, abs=0.15)
    assert result.gain_db == pytest.approx(expected_gain, abs=0.15)
    assert result.output_lufs == pytest.approx(-23 + expected_gain, abs=0.2)
    assert result.output_lufs == measure_loudness(result.pcm, sample_rate=24000)
    assert isinstance(result.pcm, bytes) and len(result.pcm) == len(pcm)
    assert pcm == tone()
    expected = np.frombuffer(pcm, "<i2") * 10 ** (result.gain_db / 20)
    np.testing.assert_array_equal(np.frombuffer(result.pcm, "<i2"), np.rint(expected))


def test_peak_in_incomplete_tail() -> None:
    pcm = tone() + b"\x00\x80\xff\x7f"
    result = normalize_loudness(pcm, sample_rate=24000, target_lufs=-12)
    assert result.gain_db == pytest.approx(-1, abs=0.001)
    assert result.output_lufs == pytest.approx(-24, abs=0.2)
    peak = math.floor(32768 * 10 ** (-1 / 20))
    assert np.frombuffer(result.pcm, "<i2")[-2:].tolist() == [-peak, peak - 1]


def test_quiet_audio_can_only_be_attenuated() -> None:
    pcm = tone(amplitude=0.002)
    result = normalize_loudness(pcm, sample_rate=24000, target_lufs=-20)
    assert result.input_lufs == pytest.approx(-57, abs=0.2)
    assert result.pcm == pcm and result.gain_db == 0
    assert normalize_loudness(pcm, sample_rate=24000, target_lufs=-80).output_lufs is None


@pytest.mark.parametrize("rate", [0, -16000, 7990, 22051, 96010, True, 24000.0])
def test_invalid_rate(rate: int) -> None:
    with pytest.raises(ValueError, match="sample_rate"):
        measure_loudness(b"", sample_rate=rate)


@pytest.mark.parametrize("target", [math.inf, -math.inf, math.nan, False])
def test_invalid_target(target: float) -> None:
    with pytest.raises(ValueError, match="target_lufs"):
        normalize_loudness(b"", sample_rate=24000, target_lufs=target)


def test_partial_sample() -> None:
    with pytest.raises(ValueError, match="16-bit"):
        normalize_loudness(b"x", sample_rate=24000, target_lufs=-20)
