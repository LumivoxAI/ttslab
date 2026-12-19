from typing import Any
from pathlib import Path
from threading import Event
from concurrent.futures import CancelledError

import pytest

from lumivox_ttslab._speech import InputTooLong, UnsupportedText
from lumivox_ttslab._silero_renderer import SileroRenderer

torch = pytest.importorskip("torch")
pytest.importorskip("normnorm")


class FakeVoice:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str, int]] = []

    def apply_tts(self, *, text: str, speaker: str, sample_rate: int, **options: bool) -> Any:
        self.calls.append((text, speaker, sample_rate))
        return torch.tensor([0.0, 0.5], dtype=torch.float32)


@pytest.fixture
def renderer(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> tuple[SileroRenderer, FakeVoice, FakeVoice]:
    russian, english = FakeVoice(), FakeVoice()
    voices = iter((russian, english))
    monkeypatch.setattr("lumivox_ttslab.silero._load", lambda *_: next(voices))
    english_path = tmp_path / "en"
    english_path.touch()
    instance = SileroRenderer("ru", english_path=english_path, device="cpu", ru_voice="xenia", en_voice="en_0")
    russian.calls.clear()
    english.calls.clear()
    return instance, russian, english


def test_prepare_strips_and_rejects_empty(renderer: tuple[SileroRenderer, FakeVoice, FakeVoice]) -> None:
    instance, _, _ = renderer
    assert instance.prepare("  Привет.  ").text == "Привет."
    with pytest.raises(UnsupportedText):
        instance.prepare("  ")


def test_render_routes_mixed_script_runs_and_joins_pcm(
    renderer: tuple[SileroRenderer, FakeVoice, FakeVoice],
) -> None:
    instance, russian, english = renderer
    pcm = instance.render(instance.prepare("Привет, hello! Пока."), Event())
    assert len(pcm) == 12
    assert [call[1] for call in russian.calls] == ["xenia", "xenia"]
    assert [call[1] for call in english.calls] == ["en_0"]
    assert [call[0] for call in russian.calls] == ["Привет,", "Пока."]


def test_render_checks_cancellation_between_script_runs(
    renderer: tuple[SileroRenderer, FakeVoice, FakeVoice],
) -> None:
    instance, russian, english = renderer
    cancel = Event()

    def cancel_after_first_call(*, text: str, speaker: str, sample_rate: int, **options: bool) -> Any:
        russian.calls.append((text, speaker, sample_rate))
        cancel.set()
        return torch.tensor([0.0, 0.5], dtype=torch.float32)

    russian.apply_tts = cancel_after_first_call  # type: ignore[method-assign]
    with pytest.raises(CancelledError):
        instance.render(instance.prepare("Привет hello"), cancel)
    assert len(russian.calls) == 1
    assert english.calls == []


def test_prepare_rejects_unsupported_script(renderer: tuple[SileroRenderer, FakeVoice, FakeVoice]) -> None:
    instance, _, _ = renderer
    with pytest.raises(UnsupportedText):
        instance.prepare("Привет 世界")


def test_prepare_enforces_expanded_text_limit(renderer: tuple[SileroRenderer, FakeVoice, FakeVoice]) -> None:
    instance, _, _ = renderer
    with pytest.raises(InputTooLong):
        instance.prepare("Привет " + "а" * 600)


def test_render_checks_cancellation_before_model_call(
    renderer: tuple[SileroRenderer, FakeVoice, FakeVoice],
) -> None:
    instance, russian, _ = renderer
    cancel = Event()
    cancel.set()
    with pytest.raises(CancelledError):
        instance.render(instance.prepare("Привет."), cancel)
    assert russian.calls == []
