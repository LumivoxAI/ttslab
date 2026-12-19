"""Strict streaming policy over the existing warmed Silero adapter."""

import re
from pathlib import Path
from threading import Event
from concurrent.futures import CancelledError

from .silero import EN_VOICES, RU_VOICES, SileroTTS, _phrases
from ._speech import InputTooLong, UnsupportedText
from .normalization import RussianNormalizer

_LETTER = re.compile(r"[A-Za-zА-Яа-яЁё]")


def _check_script(text: str) -> None:
    if any(c.isalpha() and not _LETTER.fullmatch(c) for c in text):
        raise UnsupportedText("Unsupported script for Silero")


class SileroRenderer:
    sample_rate = SileroTTS.sample_rate

    def __init__(
        self,
        ru_path: str | Path,
        *,
        english_path: str | Path | None,
        device: str,
        ru_voice: str,
        en_voice: str,
    ) -> None:
        if ru_voice not in RU_VOICES or en_voice not in EN_VOICES:
            raise ValueError("unknown Silero voice for the selected language")
        self._ru_voice = ru_voice
        self._en_voice = en_voice
        self._normalizer = RussianNormalizer()
        self._model = SileroTTS(ru_path, english_path=english_path, device=device)

    def context_pcm(self) -> bytes:
        return self._model._context_pcm(self._ru_voice)

    def prepare(self, text: str) -> str:
        _check_script(text)
        prepared = self._normalizer.prepare(text).normalized.strip()
        _check_script(prepared)
        if len(prepared) > self._model._max_chars:
            raise InputTooLong("Prepared Silero segment exceeds the model limit")
        if not _LETTER.search(prepared) or any(c.isnumeric() for c in prepared):
            raise UnsupportedText("No supported words or unresolved number")
        # Reject every low-level notice path before dispatching even the first run.
        for language, phrase in _phrases(prepared):
            if language == "en" and self._model._english is None:
                raise UnsupportedText("English Silero voice is not installed")
            if language == "ru" and not re.search("[а-яА-Я]", phrase):
                raise UnsupportedText("No speakable Russian words")
        return prepared

    def render(self, prepared: str, cancel: Event) -> bytes:
        runs = self._model.synthesize(prepared, ru_voice=self._ru_voice, en_voice=self._en_voice)
        parts: list[bytes] = []
        while not cancel.is_set():
            part = next(runs, None)
            if part is None:
                return b"".join(parts)
            parts.append(part)
        raise CancelledError

    def close(self) -> None:
        self._model.close()
