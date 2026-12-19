"""Local ESpeech SFT-256K and RL-V2 synthesis. One complete mono S16LE phrase per call."""

import re
import hashlib
from types import TracebackType
from typing import Self, Final
from pathlib import Path
from threading import Lock, Event
from contextlib import suppress
from dataclasses import dataclass
from concurrent.futures import CancelledError

from lumivox_core.logger import Logger

from .accent import RussianAccent
from .normalization import NormalizedText
from .pronunciation import Reading, Pronunciation, RussianPronunciation


@dataclass(frozen=True, slots=True, kw_only=True)
class F5Generation:
    """Per-phrase sampling shared by SFT-256K and RL-V2."""

    seed: int = 42
    speed: float = 1.0
    steps: int = 16

    def __post_init__(self) -> None:
        if type(self.seed) is not int or not 0 <= self.seed < 2**31:
            raise ValueError("seed must be an integer in [0, 2147483647]")
        if isinstance(self.speed, bool) or not 0.3 <= self.speed <= 2:
            raise ValueError("speed must be in [0.3, 2]")
        if type(self.steps) is not int or not 4 <= self.steps <= 64:
            raise ValueError("steps must be an integer in [4, 64]")


_HOP = 256


def _frames(start: int, transcript: str, text: str, speed: float) -> int:
    size = len(text.encode())
    if size < 10:
        speed *= 0.3
    return max(start + max(2, int(start * size / len(transcript.encode()) / speed)), len(transcript) + len(text) + 1)


class F5TTS:
    """One trusted local SFT-256K or RL-V2 checkpoint on CUDA, with caller-prepared text."""

    sample_rate: Final = 24_000

    def __init__(
        self,
        checkpoint: str | Path,
        vocab: str | Path,
        vocos: str | Path,
        *,
        device: str = "cuda",
        pronunciation: RussianPronunciation | None = None,
        accent_path: str | Path | None = None,
        accent: RussianAccent | None = None,
        logger: Logger | None = None,
    ) -> None:
        ready = False
        try:
            if not re.fullmatch(r"cuda(?::[0-9]+)?", device):
                raise ValueError("F5 requires cuda or cuda:N")
            config = Path(vocos) / "config.yaml"
            decoder = Path(vocos) / "pytorch_model.bin"
            for path in (Path(checkpoint), Path(vocab), config, decoder):
                if not path.is_file():
                    raise FileNotFoundError(path)
            # Vocos dynamically imports classes named by the YAML. Only load the known mel decoder.
            for path, digest in (
                (Path(vocab), "2a05f992e00af9b0bd3800a8d23e78d520dbd705284ed2eedb5f4bd29398fa3c"),
                (config, "da9033922f969a47f0c160010226919e59f27761fd5066f3828d46de6650b0fc"),
            ):
                if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                    raise ValueError(f"Unexpected ESpeech artifact: {path.name}")
            self._pronunciation = Pronunciation("f5", pronunciation or RussianPronunciation.f5(), accent_path, accent)
            from ._f5 import Engine

            self._lock = Lock()
            self._engine: Engine | None = Engine(Path(checkpoint), Path(vocab), config, decoder, device)
            ready = True
        finally:
            if logger is not None:
                with suppress(Exception):
                    logger.info("f5_initialized", success=ready)

    def prepare(self, text: str | NormalizedText, *, final: bool = True) -> Reading:
        return self._pronunciation.prepare(text, final=final)

    def synthesize(
        self,
        text: str | Reading,
        *,
        reference_audio: str | Path,
        reference_text: str | Reading,
        generation: F5Generation = F5Generation(),
        cancel: Event | None = None,
    ) -> bytes:
        """Use + before stressed vowels. Cancellation discards the entire phrase."""
        if cancel is not None and cancel.is_set():
            raise CancelledError
        text = self._pronunciation.prepare(text).text.strip()
        transcript = self._pronunciation.prepare(reference_text).text.strip()
        if not 1 <= len(text) <= 600 or not transcript:
            raise ValueError("Expected 1–600 characters and a nonempty reference transcript")
        if not transcript.endswith((".", "!", "?", "…")):
            transcript += "."
        with self._lock:
            if self._engine is None:
                raise RuntimeError("F5TTS is closed")
            if cancel is not None and cancel.is_set():
                raise CancelledError
            return self._engine.render(text, Path(reference_audio), transcript + " ", generation, cancel)

    def close(self) -> None:
        """Wait for the current call and release the model and vocoder."""
        with self._lock:
            self._engine = None
            self._pronunciation.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None
    ) -> None:
        self.close()
