from array import array
from pathlib import Path

import pytest

from lumivox_ttslab import Audio, SpeechPipeline
from lumivox_ttslab.silero import SileroTTS

DATA = Path(__file__).resolve().parents[2] / "data" / "model" / "silero"
RU_MODEL = DATA / "v5_6_ru.pt"
EN_MODEL = DATA / "v3_en.pt"
pytestmark = pytest.mark.model


def _check_audio(tts: SileroTTS, text: str, runs: int = 1) -> None:
    chunks = list(tts.synthesize(text))
    assert len(chunks) == runs
    for chunk in chunks:
        assert max(array("h", chunk)) > 500


def test_pipeline_preserves_context_without_replaying_the_clause() -> None:
    import numpy as np

    prefix = "Ох, философия — это точно не моя стихия, "
    left = "я в ней как рыба в пустыне."
    target = "Если уж припирать к стенке, то ближе всего мне экзистенциализм."
    with SpeechPipeline.silero(RU_MODEL, english_path=EN_MODEL) as pipe:

        def render(text: str) -> list[Audio]:
            stream = pipe.stream()
            stream.push_text(text)
            stream.end_input()
            return list(stream)

        first, second, last = render(prefix + left + " " + target)
        assert (first.end, second.end, last.start, last.end) == (40, 68, 68, 132)
        assert last.reading and last.reading.text == target
        (alone,) = render(target)
        assert last.pcm != alone.pcm
        for before, after in [(left, "Ты готова?"), ("Hello, мир.", target)]:
            _, tail = render(before + " " + after)
            assert tail.pcm == render(after)[0].pcm
        old = pipe.stream(speculative=True)
        old.push_text(left + " " + target)
        old.end_input()
        next(old)
        old.cancel()
        assert render(target) == [alone]

    with SileroTTS(RU_MODEL) as tts:
        (combined,) = tts.synthesize(left + " " + target)
    # Pinned xenia plan: 153 frames through the period, excluding the separator space.
    expected = np.frombuffer(combined, "<i2", offset=153 * 300 * 2)
    np.testing.assert_allclose(np.frombuffer(last.pcm, "<i2"), expected, atol=8, rtol=0)


def test_bilingual_speech() -> None:
    tts = SileroTTS(RU_MODEL, english_path=EN_MODEL)
    assert tts.sample_rate == 24_000
    _check_audio(tts, "Hello, how are you?")
    _check_audio(tts, "По-английски: Hello, how are you? Вот так.", 3)
    _check_audio(tts, "Hello, мир!", 2)
    for text in ("ёлка и Ёж", "42", "Ё", "你好！", "..."):
        _check_audio(tts, text)


def test_named_voices() -> None:
    with SileroTTS(RU_MODEL, english_path=EN_MODEL, warmup=False) as tts:
        samples = {
            b"".join(tts.synthesize("Добрый день!", ru_voice=v))
            for v in ("aidar", "baya", "kseniya", "xenia", "eugene")
        }
        assert len(samples) == 5 and all(samples)
        mixed = list(tts.synthesize("Привет! Hello! Пока!", ru_voice="aidar", en_voice="en_117"))
        assert len(mixed) == 3 and all(mixed)
        for ru, en in [("en_0", "en_0"), ("aidar", "en_118")]:
            with pytest.raises(ValueError, match="voice"):
                list(tts.synthesize("Привет! Hello!", ru_voice=ru, en_voice=en))


def test_missing_english_and_input_bounds(tmp_path: Path) -> None:
    tts = SileroTTS(RU_MODEL, english_path=tmp_path / "absent.pt", max_chars=8, warmup=False)
    _check_audio(tts, "  English!  ")
    assert list(tts.synthesize(" \n ")) == []
    with pytest.raises(ValueError, match="8 characters"):
        list(tts.synthesize("  слишком длинно  "))
    with pytest.raises(ValueError, match="positive"):
        SileroTTS(RU_MODEL, max_chars=0)


def test_untrusted_packages_are_not_missing_voices(tmp_path: Path) -> None:
    invalid = tmp_path / "wrong.pt"
    invalid.write_bytes(b"not a Silero package")
    with pytest.raises(ValueError, match="SHA-256"):
        SileroTTS(invalid)
    with pytest.raises(ValueError, match="SHA-256"):
        SileroTTS(RU_MODEL, english_path=invalid)


def test_close_between_runs_and_reload() -> None:
    with SileroTTS(RU_MODEL, english_path=EN_MODEL, warmup=False) as tts:
        parts = tts.synthesize("Привет! Hello!")
        assert next(parts)
    tts.close()
    with pytest.raises(RuntimeError, match="closed"):
        next(parts)
    with SileroTTS(RU_MODEL, warmup=False) as other:
        _check_audio(other, "Привет!")


def test_cuda_lifetime() -> None:
    import torch

    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    with SileroTTS(RU_MODEL, english_path=EN_MODEL, device="cuda") as tts:
        _check_audio(tts, "Добрый день! Hello!", 2)
        resident = torch.cuda.memory_allocated()
    # The first CUDA call creates persistent runtime workspaces, not model weights.
    released = torch.cuda.memory_allocated()
    assert released < resident
    with SileroTTS(RU_MODEL, english_path=EN_MODEL, device=f"cuda:{torch.cuda.current_device()}") as other:
        _check_audio(other, "Добрый день! Hello!", 2)
    assert torch.cuda.memory_allocated() == released
