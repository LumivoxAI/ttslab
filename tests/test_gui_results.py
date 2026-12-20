import io
import math
import wave
import tomllib
from pathlib import Path

import numpy as np
import pytest

from lumivox_ttslab import NormalizationResult
from lumivox_ttslab.rvc import Precision
from tools.tts_gui.results import Result, Settings, wav, match, metadata


def tone(rate: int = 24000, amplitude: float = 0.1) -> bytes:
    samples = np.sin(np.arange(rate) * (2 * math.pi * 1000 / rate))
    pcm: bytes = np.rint(samples * (32768 * amplitude)).astype("<i2").tobytes()
    return pcm


def result(
    *,
    text: str = 'Привет, "мир"!\nСледующая строка.',
    pcm: bytes | None = None,
    stem: str = "run-a",
    sample_rate: int = 24000,
    setup_s: float | None = 0.25,
) -> Result:
    return Result(
        text,
        Settings(ru_path=Path("weights/ru.pt")),
        tone(sample_rate) if pcm is None else pcm,
        sample_rate,
        0.5,
        0.2,
        setup_s,
        False,
        ("diagnostic",),
        stem,
    )


def test_settings_validation() -> None:
    with pytest.raises(TypeError, match="ru_path"):
        Settings(ru_path="weights/ru.pt")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="max_chars"):
        Settings(ru_path=Path("ru.pt"), max_chars=0)
    with pytest.raises(ValueError, match="device"):
        Settings(ru_path=Path("ru.pt"), device=" ")
    with pytest.raises(ValueError, match="точность вычислений"):
        Settings(ru_path=Path("ru.pt"), rvc_precision="fp32")  # type: ignore[arg-type]


def test_result_is_immutable_and_derives_audio_properties() -> None:
    run = result()
    assert run.duration_s == pytest.approx(1.0)
    assert run.lufs == pytest.approx(-23, abs=0.15)
    assert run.rtf == pytest.approx(0.5)
    with pytest.raises((AttributeError, TypeError)):
        run.text = "changed"  # type: ignore[misc]
    with pytest.raises(ValueError, match="16-bit"):
        result(pcm=b"x")
    with pytest.raises(ValueError, match="Empty"):
        result(pcm=b"")


def test_wav_uses_actual_rate_and_optional_pcm() -> None:
    original = result()
    adjusted = tone(amplitude=0.05)
    for payload, expected in ((wav(original), original.pcm), (wav(original, adjusted), adjusted)):
        with wave.open(io.BytesIO(payload)) as stream:
            assert stream.getframerate() == original.sample_rate
            assert stream.getnchannels() == 1
            assert stream.getsampwidth() == 2
            assert stream.readframes(stream.getnframes()) == expected


def test_metadata_round_trips_exact_snapshot_and_omits_unavailable_lufs() -> None:
    run = result()
    data = tomllib.loads(metadata(run).decode("utf-8"))
    assert data["text"] == run.text
    assert data["stem"] == run.stem
    assert data["backend"] == "Silero"
    assert data["model"]["ru_voice"] == "xenia" and "en_voice" not in data["model"]
    assert data["ttslab_version"]
    assert data["settings"]["ru_path"] == "weights/ru.pt"
    assert "rvc_context" not in data["settings"]
    assert "rvc_precision" not in data["settings"]
    rvc = result()
    rvc_settings = Settings(
        ru_path=Path("weights/ru.pt"), rvc_voice="voice-a", rvc_context=False, rvc_precision=Precision.FP32
    )
    rvc = Result(
        rvc.text,
        rvc_settings,
        rvc.pcm,
        rvc.sample_rate,
        rvc.synthesis_s,
        rvc.first_pcm_s,
        rvc.setup_s,
        rvc.english_loaded,
        stem="rvc-run",
    )
    rvc_metadata = tomllib.loads(metadata(rvc).decode("utf-8"))
    assert rvc_metadata["settings"]["rvc_context"] is False
    assert rvc_metadata["settings"]["rvc_precision"] == rvc_settings.rvc_precision.value
    assert data["sample_rate"] == 24000
    assert data["duration_s"] == 1.0
    assert data["lufs"] == pytest.approx(run.lufs)
    assert data["setup_s"] == 0.25
    assert data["warnings"] == ["diagnostic"]

    short = result(pcm=b"\0\0" * 100, stem="short", setup_s=None)
    unavailable = tomllib.loads(metadata(short).decode("utf-8"))
    assert "lufs" not in unavailable
    assert "setup_s" not in unavailable


def test_match_uses_lowest_measured_level_and_keeps_unavailable() -> None:
    quieter = result(pcm=tone(amplitude=0.05), stem="quiet")
    louder = result(pcm=tone(amplitude=0.1), stem="loud")
    short = result(pcm=b"\0\0" * 100, stem="short")
    original = louder.pcm
    matched = match((louder, short, quieter))

    assert set(matched) == {"loud", "short", "quiet"}
    assert isinstance(matched["short"], NormalizationResult)
    assert matched["short"] == NormalizationResult(short.pcm, None, None, 0.0)
    assert matched["quiet"].gain_db == 0
    assert matched["loud"].gain_db < 0
    assert matched["loud"].output_lufs == pytest.approx(quieter.lufs, abs=0.2)
    assert louder.pcm == original


def test_peak_limited_clip_sets_target_without_changing_downloads() -> None:
    spiky = result(pcm=b"\x00\x80" + tone()[2:], stem="spiky")
    other = result(pcm=tone(amplitude=0.2), stem="other")
    before = metadata(other), wav(other)
    pair = match((spiky, other))
    assert pair["spiky"].gain_db < -0.9
    assert pair["other"].output_lufs == pytest.approx(pair["spiky"].output_lufs, abs=0.2)
    assert (metadata(other), wav(other)) == before


def test_match_all_unavailable_and_duplicate_stems() -> None:
    short_a = result(pcm=b"\0\0", stem="same")
    short_b = result(pcm=b"\0\0", stem="other")
    assert match((short_a, short_b)) == {
        "same": NormalizationResult(short_a.pcm, None, None, 0.0),
        "other": NormalizationResult(short_b.pcm, None, None, 0.0),
    }
    with pytest.raises(ValueError, match="unique"):
        match((short_a, result(pcm=b"\0\0", stem="same")))
