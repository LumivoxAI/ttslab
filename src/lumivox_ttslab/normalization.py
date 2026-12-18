"""Standalone Russian text normalization without model weights."""

import re
from functools import partial
from contextlib import suppress
from dataclasses import dataclass
from collections.abc import Callable

from lumivox_core.logger import Logger

_RANGE_SIGN = re.compile(r"(?<=\d)(?:…|\.\.\.)(?=[+−-]\d)")
_STRESS = re.compile(r"(?<!\+)\+(?=[аеёиоуыэюя])", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class NormalizedText:
    """Keep the written input alongside the reading before accentuation."""

    original: str
    normalized: str


class RussianNormalizer:
    """Expand Russian numbers and abbreviations, leaving contextual ё to the accentor."""

    def __init__(self, *, logger: Logger | None = None) -> None:
        ready = False
        try:
            from normnorm import process

            self._process: Callable[[str], dict[str, str]] = partial(process, restore_yo=False)
            ready = True
        finally:
            if logger is not None:
                with suppress(Exception):
                    logger.info("russian_normalizer_initialized", success=ready)

    def prepare(self, text: str) -> NormalizedText:
        """Verbalize the input without interpreting manual stress as arithmetic."""
        # NormNorm 0.2.1 leaves a sign attached to an ellipsis unspoken.
        source = _RANGE_SIGN.sub(r"\g<0> ", text) if "…" in text or "..." in text else text
        if not _STRESS.search(source):
            return NormalizedText(text, self._process(source)["text"])
        # A non-letter splits a word: NormNorm expands the suffix in «зам+ок.» to «около».
        # Keep it a single Cyrillic token without hiding numeric signs or arithmetic.
        marker = "ъьщ"
        while marker in source:
            marker += "щ"
        reading = self._process(_STRESS.sub(marker, source))["text"]
        return NormalizedText(text, reading.replace(marker, "+"))
