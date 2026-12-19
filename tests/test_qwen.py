from typing import Any
from pathlib import Path
from threading import Event
from contextlib import closing
from unittest.mock import Mock, call
from collections.abc import Iterator
from concurrent.futures import CancelledError, ThreadPoolExecutor

import numpy as np
import pytest

from lumivox_ttslab import qwen


@pytest.fixture
def engine(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Mock:
    model = Mock()
    model.generate_voice_clone_streaming.side_effect = lambda **kwargs: blocks()
    model.prepare.side_effect = lambda *args: object()
    monkeypatch.setattr(qwen, "_load", lambda path: model)
    monkeypatch.setattr(qwen, "_cuda_rng", Mock())
    monkeypatch.setattr(qwen, "_prepare", model.prepare)
    model.audio = tmp_path / "reference.wav"
    model.audio.write_bytes(b"first")
    model.text = tmp_path / "reference.txt"
    model.text.write_text("first transcript")
    return model


def blocks(**kwargs: Any) -> Iterator[tuple[Any, int, dict[str, int]]]:
    yield np.array([0, 0.5, -0.5, 1.1, -1.1], dtype=np.float32), 24000, {"total_steps_so_far": 4}
    yield np.array([0.25], dtype=np.float32), 24000, {"total_steps_so_far": 5}


def make(engine: Mock, *, warmup: bool = False, **kwargs: Any) -> qwen.QwenTTS:
    return qwen.QwenTTS(
        engine.audio.parent, reference_audio=engine.audio, reference_text=engine.text, warmup=warmup, **kwargs
    )


def test_warm_voice_and_content_invalidation(engine: Mock) -> None:
    with make(engine, warmup=True) as tts:
        engine.warmup.assert_called_once()
        assert list(tts.synthesize("Готово.")) == [
            np.array([0, 16384, -16384, 32767, -32768], dtype="<i2").tobytes(),
            b"\x00\x20",
        ]
        engine.audio.write_bytes(b"other")
        list(tts.synthesize("Ещё."))
        engine.text.write_text("updated")
        list(tts.synthesize("Ещё."))
    with make(engine) as other:
        list(other.synthesize("Снова."))
    prompts = [c.kwargs["voice_clone_prompt"] for c in engine.generate_voice_clone_streaming.call_args_list]
    assert prompts[0] is prompts[1] and len(set(prompts)) == 4
    assert engine.prepare.call_args_list == [
        call(engine, b"first", "first transcript"),
        call(engine, b"other", "first transcript"),
        call(engine, b"other", "updated"),
        call(engine, b"other", "updated"),
    ]


@pytest.mark.parametrize(
    "options",
    [
        {"seed": -1},
        {"seed": 2**32},
        {"seed": True},
        {"top_k": 1.5},
        {"top_k": -1},
        {"temperature": 0},
        {"temperature": float("nan")},
        {"top_p": 0},
        {"top_p": 1.01},
        {"repetition_penalty": float("inf")},
        {"do_sample": 1},
    ],
)
def test_invalid_generation(options: dict[str, Any]) -> None:
    with pytest.raises((ValueError, TypeError), match=next(iter(options))):
        qwen.QwenGeneration(**options)


def test_stress_and_bounds(engine: Mock) -> None:
    raw = "з+амок, зам+ок; за́мок, +Аня! Ёж, +ё, м+у́ка, 2+2, C++"
    with make(engine, max_chars=len(raw)) as tts:
        assert not list(tts.synthesize(" \n "))
        with pytest.raises(ValueError, match="characters"):
            next(tts.synthesize(raw + "!"))
        list(tts.synthesize(f" {raw} "))
        engine.generate_voice_clone_streaming.assert_called_once()
        assert engine.generate_voice_clone_streaming.call_args.kwargs["text"] == (
            "за́мок, замо́к; за́мок, А́ня! Ёж, ё́, му́ка, 2+2, C++"
        )


def test_manual_reference_and_prepared_target(engine: Mock) -> None:
    engine.text.write_text("Зам+ок.")
    with make(engine) as tts:
        list(tts.synthesize(tts.prepare("Всё равно, з+амок.")))
    assert engine.prepare.call_args.args[-1] == "Замо́к."
    assert engine.generate_voice_clone_streaming.call_args.kwargs["text"] == "Всё равно, за́мок."


def test_phrase_rng_replay_and_failure(engine: Mock, monkeypatch: pytest.MonkeyPatch) -> None:
    from random import Random

    rng = Random(10)
    cuda = Mock(get_state=rng.getstate, set_state=rng.setstate, manual_seed=rng.seed)
    monkeypatch.setattr(qwen, "_cuda_rng", lambda: cuda)
    monkeypatch.setattr("secrets.randbits", Mock(side_effect=[0, 2**32 - 1]))

    def samples(**kwargs: Any) -> Iterator[Any]:
        for _ in range(2):
            value = rng.random()
            if kwargs["text"] == "ошибка":
                raise RuntimeError("sampling failed")
            yield np.array([value]), 24000, {"total_steps_so_far": 1}

    engine.generate_voice_clone_streaming.side_effect = samples
    randomize = qwen.QwenGeneration(seed=None)
    with make(engine, generation=qwen.QwenGeneration(seed=0)) as tts:
        stream = tts.synthesize("тест")
        first = next(stream)
        rng.random()
        before = rng.getstate()
        original = [first, *stream]
        assert original == list(tts.synthesize("тест", generation=randomize))
        assert original != list(tts.synthesize("тест", generation=randomize))
        with pytest.raises(RuntimeError, match="sampling failed"):
            next(tts.synthesize("ошибка"))
        assert rng.getstate() == before
        assert original == list(tts.synthesize("тест"))


def test_interruption_never_drains_or_resumes_stale_audio(engine: Mock) -> None:
    stopped = Mock()

    def interrupted(**kwargs: Any) -> Iterator[Any]:
        try:
            yield next(blocks())
            pytest.fail("drained cancelled response")
        finally:
            stopped()

    engine.generate_voice_clone_streaming.side_effect = interrupted
    with make(engine) as tts:
        abandoned = tts.synthesize("один")
        next(abandoned)
        with pytest.raises(LookupError), closing(tts.synthesize("два")) as current:
            next(current)
            with pytest.raises(CancelledError):
                next(abandoned)
            raise LookupError
        assert stopped.call_count == 2
        engine.generate_voice_clone_streaming.side_effect = blocks
        assert list(tts.synthesize("три"))[-1] == b"\x00\x20"


def test_close_during_block(engine: Mock) -> None:
    entered, finish, closing_started = Event(), Event(), Event()

    def slow(**kwargs: Any) -> Iterator[Any]:
        entered.set()
        assert finish.wait(5)
        yield from blocks()

    engine.generate_voice_clone_streaming.side_effect = slow
    tts = make(engine)
    stream = tts.synthesize("тест")

    def stop() -> None:
        closing_started.set()
        tts.close()

    with ThreadPoolExecutor(2) as pool:
        first = pool.submit(next, stream)
        assert entered.wait(5)
        shutdown = pool.submit(stop)
        assert closing_started.wait(5)
        finish.set()
        assert first.result(timeout=5)
        shutdown.result(timeout=5)
    tts.close()
    with pytest.raises(CancelledError):
        next(stream)
    with pytest.raises(RuntimeError, match="closed"):
        next(tts.synthesize("снова"))


@pytest.mark.parametrize(
    "bad",
    [
        [],
        [(np.zeros(1), 16000, 1)],
        [(np.array([np.nan]), 24000, 1)],
        [(np.zeros(1), 24000, 751)],
        [(np.zeros(1440001), 24000, 1)],
    ],
)
def test_bad_audio_and_truncation(engine: Mock, bad: list[tuple[Any, int, int]]) -> None:
    engine.generate_voice_clone_streaming.side_effect = lambda **kw: (
        (audio, rate, {"total_steps_so_far": steps}) for audio, rate, steps in bad
    )
    with make(engine) as tts, pytest.raises(RuntimeError):
        list(tts.synthesize("тест"))


def test_setup_logging_and_warmup_failure(engine: Mock) -> None:
    logger = Mock()
    logger.info.side_effect = RuntimeError("logger unavailable")
    with make(engine, logger=logger) as tts:
        list(tts.synthesize("private"))
    engine.generate_voice_clone_streaming.side_effect = OSError("private failure")
    with pytest.raises(OSError):
        make(engine, logger=logger, warmup=True)
    assert logger.mock_calls == [
        call.info("qwen_initialized", success=True),
        call.info("qwen_initialized", success=False),
    ]
