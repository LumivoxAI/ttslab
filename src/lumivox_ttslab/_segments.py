"""Streaming source cuts. Only EOF, never a push boundary, completes a token."""

import re
from threading import Event
from concurrent.futures import CancelledError

from ._speech import Renderer, InputTooLong
from .pronunciation import Reading

_BREAK = re.compile(r"""([.!?…,:;]+)[»”"')\]]*\s+(?=\S)""")
_SPACE = re.compile(r"(?<=\S)\s+(?=\S)")
_CONJUNCTION = re.compile(r"\s+(?:и|а|но|или)\s+\S", re.I)
_INITIAL = re.compile(r"(?:^|\s)(?:[A-ZА-ЯЁ]|[А-Яа-яЁё]\.[А-Яа-яЁё])$")
_ABBREVIATION = re.compile(r"\b(?:ул|д|кв|стр|им|тов|проф|рис|см|г-н|dr|mr|mrs|ms)$", re.I)


def _joined(left: str, right: str) -> bool:
    if left.endswith("."):
        stem = left[:-1]
        if _INITIAL.search(stem) or _ABBREVIATION.search(stem) or stem.isdecimal():
            return True
        if stem == "г" or (stem.endswith(" г") and not stem[:-2].rstrip()[-1:].isdigit()):
            return True
        return right.islower()
    return False


def _cuts(text: str) -> list[int]:
    """Fallbacks for oversized input; keep initials, quantities and units together."""
    cuts = []
    for match in _SPACE.finditer(text):
        start, end = match.span()
        if text[start - 1].isdecimal() or _joined(text[:start], text[end]):
            continue
        cuts.append(start)
    return cuts


def boundary(text: str, eof: bool, full: str, *, prefer_clause: bool = False) -> int | None:
    # Only inspect a fixed prefix even if a large push arrived all at once.
    window = text[:192]
    for match in _BREAK.finditer(window):
        mark = match[1]
        if mark == "." and _joined(window[: match.start() + 1], window[match.end()]):
            continue
        if mark in (",", ":", ";") and match.start() < 32:
            continue
        return match.start() + len(match[0].rstrip())
    if len(window) == 192 or full:
        cuts = _cuts(window)
        if cuts:
            if prefer_clause and len(window) == 192:
                for cut in reversed(cuts):
                    if cut < 96:
                        break
                    if _CONJUNCTION.match(window, cut):
                        return cut
            return cuts[-1]
        if len(text) > len(window) and (cuts := _cuts(text)):
            return cuts[0]
        if full:
            # A single word may exactly fill the queue. The blocked writer
            # supplies one lookahead character without appending it twice.
            if full.isspace() and not text[-1].isdecimal() and not text.endswith("."):
                return len(text)
            if text[-1].isspace() and _cuts(text + full):
                return len(text.rstrip())
            raise InputTooLong("No safe cut within the text buffer")
    if eof:
        return len(text)
    return None


def prepare_segment(renderer: Renderer, text: str, cancel: Event, *, final: bool) -> tuple[int, Reading]:
    """Reprepare source prefixes, never slice expanded or stressed text."""
    end = len(text)
    cuts: list[int] | None = None
    while True:
        if cancel.is_set():
            raise CancelledError
        try:
            return end, renderer.prepare(text[:end].strip(), final=final and end == len(text))
        except InputTooLong:
            if cuts is None:
                cuts = _cuts(text)
            if not cuts:
                raise
            # Bound expensive normalization retries for very large expansions.
            index = len(cuts) // 2
            end = cuts[index]
            del cuts[index:]
