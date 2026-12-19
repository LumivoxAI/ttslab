"""One fixed F5 reference and generation profile per resident pipeline."""

import re
from pathlib import Path
from threading import Event
from concurrent.futures import CancelledError

from .f5 import _HOP, F5TTS, F5Generation, _frames
from .accent import RussianAccent
from ._speech import InputTooLong, UnsupportedText
from .normalization import NormalizedText, RussianNormalizer
from .pronunciation import Reading, RussianPronunciation


class F5Renderer:
    sample_rate = F5TTS.sample_rate

    def __init__(
        self,
        checkpoint: str | Path,
        vocab: str | Path,
        vocos: str | Path,
        *,
        reference_audio: str | Path,
        reference_text: str,
        pronunciation: RussianPronunciation | None = None,
        accent_path: str | Path | None = None,
        accent: RussianAccent | None = None,
        device: str,
        generation: F5Generation,
    ) -> None:
        from ._f5 import _reference

        self._generation = generation
        self._normalizer = RussianNormalizer()
        self._reference = _reference(Path(reference_audio))
        self._start = int(self._reference[0].shape[-1]) // _HOP
        self._model = F5TTS(
            checkpoint,
            vocab,
            vocos,
            device=device,
            pronunciation=pronunciation,
            accent_path=accent_path,
            accent=accent,
        )
        try:
            transcript = self._prepare(reference_text).text
            if not transcript.endswith((".", "!", "?", "…")):
                transcript += "."
            self._transcript = transcript + " "
            self.render(self.prepare("Готово!"), Event())
        except BaseException:
            self.close()
            raise

    def _prepare(self, text: str, *, final: bool = True) -> Reading:
        engine = self._model._engine
        if engine is None:
            raise RuntimeError("F5TTS is closed")
        source = " ".join(text.split())
        if any(c.isalpha() and c not in engine.tokens for c in source):
            raise UnsupportedText("Unsupported script for F5")
        normalized = self._normalizer.prepare(source)
        if source != text:
            normalized = NormalizedText(text, normalized.normalized)
        reading = self._model.prepare(normalized, final=final)
        marked = reading.text
        if not re.search("[а-яА-ЯёЁa-zA-Z]", marked) or any(c.isnumeric() or c not in engine.tokens for c in marked):
            raise UnsupportedText("Unsupported F5 reading or unresolved number")
        return reading

    def prepare(self, text: str, *, final: bool = True) -> Reading:
        reading = self._prepare(text, final=final)
        prepared = reading.text
        frames = _frames(self._start, self._transcript, prepared, self._generation.speed)
        if len(prepared) > 600 or frames * _HOP > 30 * self.sample_rate:
            raise InputTooLong("Prepared segment exceeds F5 character or duration limit")
        return reading

    def render(self, prepared: Reading, cancel: Event) -> bytes:
        if cancel.is_set():
            raise CancelledError
        engine = self._model._engine
        if engine is None:
            raise RuntimeError("F5TTS is closed")
        try:
            return engine.render(prepared.text, self._reference, self._transcript, self._generation, cancel)
        except Exception:
            import torch

            torch.cuda.current_stream(engine.device).synchronize()
            raise

    def close(self) -> None:
        self._model.close()
