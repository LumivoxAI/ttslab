"""Shared contracts without inference dependencies."""

from typing import Protocol
from threading import Event
from collections.abc import Callable

from .pronunciation import Reading


class BusyError(RuntimeError):
    """Another attempt owns this pipeline."""


class SynthesisError(RuntimeError):
    """Preparation or rendering failed for this attempt."""


class InputTooLong(SynthesisError):
    """No safe nonempty prefix fits the input or backend budget."""


class UnsupportedText(SynthesisError):
    """The selected voices cannot render the input faithfully."""


class Attempt(Event):
    """Per-stream cancellation signal and worker-owned Silero clause."""

    clause: str = ""


class Renderer(Protocol):
    @property
    def sample_rate(self) -> int: ...

    def prepare(self, text: str, *, final: bool = True) -> Reading: ...

    def render(self, prepared: Reading, cancel: Event) -> bytes: ...

    def close(self) -> None: ...


class ConvertedAudio(Protocol):
    @property
    def pcm(self) -> bytes: ...

    @property
    def sample_rate(self) -> int: ...


class VoiceConverter(Protocol):
    def convert(
        self,
        pcm: bytes,
        *,
        sample_rate: int,
        output_sample_rate: int | None = None,
        cancelled: Callable[[], bool] | None = None,
    ) -> ConvertedAudio: ...
