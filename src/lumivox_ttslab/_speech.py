"""Shared contracts without inference dependencies."""

from typing import Protocol
from threading import Event


class BusyError(RuntimeError):
    """Another attempt owns this pipeline."""


class SynthesisError(RuntimeError):
    """Preparation or rendering failed for this attempt."""


class InputTooLong(SynthesisError):
    """No safe nonempty prefix fits the input or backend budget."""


class UnsupportedText(SynthesisError):
    """The selected voices cannot render the input faithfully."""


class Renderer(Protocol):
    @property
    def sample_rate(self) -> int: ...

    def prepare(self, text: str) -> str: ...

    def render(self, prepared: str, cancel: Event) -> bytes: ...

    def close(self) -> None: ...
