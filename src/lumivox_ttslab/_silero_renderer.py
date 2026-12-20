"""Strict streaming policy over the existing warmed Silero adapter."""

import re
from pathlib import Path
from threading import Event
from collections.abc import Iterator
from concurrent.futures import CancelledError

from .rvc import RVCVoice
from .accent import RussianAccent
from .silero import _WARMUP, EN_VOICES, RU_VOICES, SileroTTS, _phrases
from ._speech import Attempt, InputTooLong, UnsupportedText
from .normalization import RussianNormalizer
from .pronunciation import Reading, RussianPronunciation
from ._silero_context import statement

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
        pronunciation: RussianPronunciation | None = None,
        accent_path: str | Path | None = None,
        accent: RussianAccent | None = None,
        bridge: RVCVoice | None = None,
    ) -> None:
        if ru_voice not in RU_VOICES or en_voice not in EN_VOICES:
            raise ValueError("unknown Silero voice for the selected language")
        self._bridge = bridge
        self._ru_voice = ru_voice
        self._en_voice = en_voice
        self._normalizer = RussianNormalizer()
        self._model = SileroTTS(
            ru_path,
            english_path=english_path,
            device=device,
            pronunciation=pronunciation,
            accent_path=accent_path,
            accent=accent,
            warmup=bridge is None,
        )

    def warm_bridge(self) -> None:
        for text in _WARMUP:
            self._model._states("", text)

    def warm_windows(self) -> None:
        # The split JIT graph profiles independently of the stock waveform graph.
        for text in _WARMUP:
            for _ in self._model._windows(self._ru_voice, "", text):
                pass

    def prepare(self, text: str, *, final: bool = True) -> Reading:
        _check_script(text)
        reading = self._model.prepare(self._normalizer.prepare(text.strip()), final=final)
        prepared = reading.text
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
        return reading

    def _left(self, text: str, cancel: Event) -> str:
        if cancel.is_set():
            raise CancelledError
        if isinstance(cancel, Attempt):
            left = cancel.clause
            cancel.clause = text if statement(text) else ""
            if left and cancel.clause and len(left) + 1 + len(text) <= self._model._max_chars:
                return left
        return ""

    def blocks(self, prepared: Reading, cancel: Event) -> Iterator[tuple[bytes, bool]]:
        if re.search("[a-zA-Z]", prepared.text):
            yield self.render(prepared, cancel), True
            return
        left = self._left(prepared.text, cancel)
        yield from self._model._windows(self._ru_voice, left, prepared.text)

    def render(self, prepared: Reading, cancel: Event) -> bytes:
        left = self._left(prepared.text, cancel)
        if self._bridge is not None:
            states = self._model._states(left, prepared.text)
            return self._bridge._synthesize(states, cancel.is_set)
        if left:
            return self._model._continuation(self._ru_voice, left, prepared.text)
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
