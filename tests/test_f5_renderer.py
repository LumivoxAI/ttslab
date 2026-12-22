"""Local pipeline acceptance on the two assistant paths, not playback timings."""

import os
from time import perf_counter
from array import array
from pathlib import Path
from threading import Event
from concurrent.futures import CancelledError

import pytest

from lumivox_ttslab import Reading, SpeechPipeline, UnsupportedText
from lumivox_ttslab._f5_renderer import F5Renderer
from lumivox_ttslab._silero_renderer import SileroRenderer

pytestmark = pytest.mark.model
DATA = Path(os.environ.get("TTSLAB_DATA", Path(__file__).resolve().parents[2] / "data"))
MODELS = DATA / "model"


def _open(backend: str) -> SpeechPipeline:
    if backend == "silero":
        return SpeechPipeline.silero(MODELS / "silero-tts/v5_6_ru.pt", english_path=MODELS / "silero-tts/v3_en.pt")
    ref = DATA / "reference/yuliya_gorokhova_v2_short"
    return SpeechPipeline.f5(
        MODELS / "f5/sft_256k/espeech_tts_256k.pt",
        MODELS / "f5/sft_256k/vocab.txt",
        MODELS / "vocos/vocos-mel-24khz",
        reference_audio=ref / "data.wav",
        reference_text=(ref / "data.lab").read_text(encoding="utf-8"),
        accent_path=MODELS / "ruaccent/570b67d7dd5f76feeccaee992aada4b3cd7aac3a",
    )


@pytest.mark.parametrize("backend", ["f5", "silero"])
def test_live_attempts(backend: str, monkeypatch: pytest.MonkeyPatch) -> None:
    with _open(backend) as pipe:
        stream = pipe.stream(speculative=True)
        phrase = "Сегодня 05.06.2026."
        begin = perf_counter()
        for char in phrase + " Дальше":
            stream.push_text(char)
        audio = next(stream)
        first = perf_counter() - begin
        assert (audio.start, audio.end, audio.sample_rate) == (0, len(phrase), 24000)
        assert max(array("h", audio.pcm)) > 500
        stream.push_text(" Hello!" if backend == "silero" else " будет дождь.")
        stream.end_input()
        stream.commit()
        (tail,) = list(stream)
        assert tail.start == audio.end and tail.pcm
        bad = pipe.stream()
        bad.push_text("你好")
        bad.end_input()
        with pytest.raises(UnsupportedText):
            next(bad)

        entered = Event()
        adapter = F5Renderer if backend == "f5" else SileroRenderer

        def observe(self: F5Renderer | SileroRenderer, prepared: Reading, cancel: Event) -> bytes:
            entered.set()
            if isinstance(self, F5Renderer):
                return f5_render(self, prepared, cancel)
            return silero_render(self, prepared, cancel)

        f5_render, silero_render = F5Renderer.render, SileroRenderer.render
        monkeypatch.setattr(adapter, "render", observe)
        old = pipe.stream()
        old.push_text("Напомни мне об этой встрече пятого мая после обеда.")
        old.end_input()
        assert entered.wait(5)
        Event().wait(0.025)
        before = perf_counter()
        old.cancel()
        returned = perf_counter()
        new = pipe.stream()
        new.push_text("Хорошо.")
        new.end_input()
        old.wait_drained()
        drained = perf_counter()
        replacement = next(new)
        ready = perf_counter()
        assert replacement.pcm and replacement.end == len("Хорошо.")
        assert not list(new)
        with pytest.raises(CancelledError):
            next(old)
        print(
            f"{backend}: first={first * 1000:.2f} cancel={(returned - before) * 1000:.3f} "
            f"drain={(drained - before) * 1000:.2f} replacement={(ready - before) * 1000:.2f} ms"
        )
