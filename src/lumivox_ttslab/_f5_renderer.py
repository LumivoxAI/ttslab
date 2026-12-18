"""One fixed F5 reference and generation profile per resident pipeline."""

import re
from pathlib import Path
from threading import Event
from concurrent.futures import CancelledError

from .f5 import _HOP, F5TTS, F5Generation, _frames
from .accent import RussianAccent
from ._speech import InputTooLong, UnsupportedText
from .normalization import RussianNormalizer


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
        accent_path: str | Path,
        device: str,
        generation: F5Generation,
    ) -> None:
        from ._f5 import _reference

        self._generation = generation
        self._normalizer = RussianNormalizer()
        self._accent = RussianAccent(accent_path)
        self._reference = _reference(Path(reference_audio))
        self._start = int(self._reference[0].shape[-1]) // _HOP
        self._model = F5TTS(checkpoint, vocab, vocos, device=device)
        try:
            transcript = self._prepare(reference_text)
            if not transcript.endswith((".", "!", "?", "…")):
                transcript += "."
            self._transcript = transcript + " "
            self.render(self.prepare("Готово!"), Event())
        except BaseException:
            self.close()
            raise

    def _prepare(self, text: str) -> str:
        engine = self._model._engine
        if engine is None:
            raise RuntimeError("F5TTS is closed")
        source = " ".join(text.split())
        if any(c.isalpha() and c not in engine.tokens for c in source):
            raise UnsupportedText("Unsupported script for F5")
        marked = self._accent.prepare(self._normalizer.prepare(source)).marked.strip()
        if not re.search("[а-яА-ЯёЁa-zA-Z]", marked) or any(c.isnumeric() or c not in engine.tokens for c in marked):
            raise UnsupportedText("Unsupported F5 reading or unresolved number")
        return marked

    def prepare(self, text: str) -> str:
        prepared = self._prepare(text)
        frames = _frames(self._start, self._transcript, prepared, self._generation.speed)
        if len(prepared) > 600 or frames * _HOP > 30 * self.sample_rate:
            raise InputTooLong("Prepared segment exceeds F5 character or duration limit")
        return prepared

    def render(self, prepared: str, cancel: Event) -> bytes:
        if cancel.is_set():
            raise CancelledError
        engine = self._model._engine
        if engine is None:
            raise RuntimeError("F5TTS is closed")
        try:
            return engine.render(prepared, self._reference, self._transcript, self._generation, cancel)
        except Exception:
            import torch

            torch.cuda.current_stream(engine.device).synchronize()
            raise

    def close(self) -> None:
        self._model.close()
