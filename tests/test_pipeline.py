from threading import Event
from concurrent.futures import CancelledError, ThreadPoolExecutor

import pytest

from lumivox_ttslab import Audio, Reading, BusyError, InputTooLong, SpeechPipeline, SynthesisError, UnsupportedText
from lumivox_ttslab._segments import boundary


class Probe:
    sample_rate = 24000

    def __init__(self, limit: int = 600) -> None:
        self.limit = limit
        self.calls: list[str] = []
        self.started = Event()
        self.release = Event()
        self.release.set()
        self.closed = False

    def prepare(self, text: str, *, final: bool = True) -> Reading:
        if "漢" in text:
            raise UnsupportedText
        reading = text.replace("5", "пять")
        if len(reading) > self.limit:
            raise InputTooLong
        return Reading(text, reading, (), self)

    def render(self, prepared: Reading, cancel: Event) -> bytes:
        self.calls.append(prepared.text)
        self.started.set()
        assert self.release.wait(3)
        if prepared.text == "Сбой":
            raise ValueError("backend")
        return prepared.text.encode("utf-16le")

    def close(self) -> None:
        self.closed = True


def collect(pipe: SpeechPipeline, text: str, step: int = 1) -> list[Audio]:
    stream = pipe.stream()
    for i in range(0, len(text), step):
        stream.push_text(text[i : i + step])
    stream.end_input()
    return list(stream)


@pytest.mark.parametrize(
    "first",
    [
        "Я купил машину в 2025 г.",
        "Книга А. С. Пушкина из г. Москвы.",
        "1. Сегодня 05.06.2026 в 12:05 будет −2,5 °C.",
        "Версия 1.10.3, адрес 192.168.1.1.",
        "«Замо́к закрыт!»",
        "Я купил машину в 2025 г. выпуска.",
        "Я хочу закончить это длинное предложение,",
    ],
)
def test_early_pcm_and_source_offsets(first: str) -> None:
    probe = Probe()
    with ThreadPoolExecutor(1) as pool, SpeechPipeline(probe) as pipe:
        s = pipe.stream()
        result = pool.submit(next, s)
        for c in "  " + first + " Она":
            s.push_text(c)
        audio = result.result(timeout=2)
        assert (audio.start, audio.end) == (0, len(first) + 2)
        assert audio.pcm.decode("utf-16le") == first.replace("5", "пять")
        s.push_text(" здесь.")
        s.end_input()
        s.end_input()
        with pytest.raises(RuntimeError):
            s.push_text("ещё")
        (tail,) = list(s)
        assert (tail.start, tail.end) == (audio.end, audio.end + len(" Она здесь."))
        assert [audio, tail] == collect(pipe, "  " + first + " Она здесь.", 1000)


def test_speculative_credit_and_slot_release_before_read() -> None:
    probe = Probe()
    with SpeechPipeline(probe) as pipe:
        s = pipe.stream(speculative=True)
        with pytest.raises(BusyError):
            pipe.stream()
        s.push_text("Раз. Два.")
        s.end_input()
        assert next(s).end == 4
        with pytest.raises(BusyError):
            pipe.stream()
        assert probe.calls == ["Раз."]
        s.commit()
        s.commit()
        s.wait_drained()
        other = pipe.stream(speculative=True)
        other.push_text("Три.")
        other.end_input()
        other.wait_drained()
        assert next(other).end == 4
        assert next(s).start == 4
        assert probe.calls == ["Раз.", "Два.", "Три."]
        s.cancel()
        with pytest.raises(CancelledError):
            next(s)
    assert probe.closed


def test_cancel_wakes_writer_and_reader_before_physical_drain() -> None:
    probe = Probe()
    probe.release.clear()
    with ThreadPoolExecutor(2) as pool, SpeechPipeline(probe, max_pending_chars=64) as pipe:
        s = pipe.stream()
        writer = pool.submit(s.push_text, "Старое. " * 100)
        reader = pool.submit(next, s)
        assert probe.started.wait(2)
        assert not writer.done()
        s.cancel()
        s.cancel()
        replacement = pipe.stream()
        replacement.cancel()
        replacement.wait_drained()
        current = pipe.stream()
        current.push_text("Новое.")
        current.end_input()
        for task in (reader, writer):
            with pytest.raises(CancelledError):
                task.result(timeout=1)
        assert probe.calls == ["Старое."]
        probe.release.set()
        s.wait_drained()
        assert next(current).pcm.decode("utf-16le") == "Новое."
        assert probe.calls == ["Старое.", "Новое."]


def test_commit_unblocks_large_writer_and_bounded_reader() -> None:
    probe = Probe()
    with ThreadPoolExecutor(1) as pool, SpeechPipeline(probe, max_pending_chars=64, max_pending_audio=1) as pipe:
        s = pipe.stream(speculative=True)

        def produce() -> None:
            s.push_text("Привет. " * 40)
            s.end_input()

        writer = pool.submit(produce)
        assert next(s).end == 7
        assert not writer.done()
        s.commit()
        for _ in range(39):
            assert next(s).pcm.decode("utf-16le") == "Привет."
        writer.result(timeout=2)
        s.end_input()
        assert not list(s)


def test_prepared_limits_no_loss_and_reuse_after_errors() -> None:
    probe = Probe(limit=8)
    with SpeechPipeline(probe) as pipe:
        assert not collect(pipe, "") and not collect(pipe, "  \n ")
        assert len(collect(pipe, "сло5о")) == 1
        assert len(collect(pipe, "слово 5")) == 2
        assert probe.calls == ["слопятьо", "слово", "пять"]
        with pytest.raises(InputTooLong):
            collect(pipe, "сло5оо")
        with pytest.raises(UnsupportedText):
            collect(pipe, "漢")
        assert len(probe.calls) == 3
        with pytest.raises(SynthesisError) as failure:
            collect(pipe, "Сбой")
        assert isinstance(failure.value.__cause__, ValueError)
        assert collect(pipe, "Да")[0].end == 2


def test_clause_cut_preserves_units_and_punctuation_priority() -> None:
    prefix = "слово " * 18
    text = prefix + "и проверь подключение всех беспроводных датчиков движения на втором этаже загородного дома."
    assert boundary(text[:191], False, "", prefer_clause=True) is None
    assert boundary(text[:192], False, "", prefer_clause=True) == len(prefix.rstrip())
    assert boundary(text, True, "", prefer_clause=True) == len(prefix.rstrip())
    assert boundary(text, True, "") == text.rindex(" ", 0, 192)
    for suffix in ("21 и ещё ", "ул. И Ленина ", "илиада "):
        t = prefix + suffix + "слово " * 20
        assert boundary(t, False, "", prefer_clause=True) == boundary(t, False, "")
    comma = prefix + "и проверь, потом " + "слово " * 20
    assert boundary(comma, False, "", prefer_clause=True) == comma.index(",") + 1


def test_no_punctuation_and_bounded_indivisible_input() -> None:
    with SpeechPipeline(Probe(), max_pending_chars=64) as pipe:
        text = "слово " * 24
        clips = collect(pipe, text)
        assert len(clips) > 1
        assert " ".join(a.pcm.decode("utf-16le") for a in clips) == text.strip()
        assert collect(pipe, "а" * 64)[0].end == 64
        assert [a.end for a in collect(pipe, "а" * 64 + " да")] == [64, 67]
        with pytest.raises(InputTooLong):
            collect(pipe, "а" * 65)
