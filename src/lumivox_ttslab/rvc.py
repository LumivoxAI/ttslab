"""Local RVC v2 voice catalog and Silero synthesis."""

from __future__ import annotations

import re
import tomllib
from enum import Enum
from types import TracebackType
from typing import TYPE_CHECKING, Self, Final
from pathlib import Path
from weakref import WeakSet
from threading import Lock
from contextlib import suppress
from dataclasses import dataclass
from collections.abc import Callable
from concurrent.futures import CancelledError

from lumivox_core.logger import Logger

if TYPE_CHECKING:
    import torch

    from ._rvc import Model


class Precision(Enum):
    """CUDA compute policy for the RVC generator only."""

    AMP_FP16 = "amp_fp16"
    FP32 = "fp32"


def _check_precision(precision: Precision) -> None:
    if not isinstance(precision, Precision):
        raise TypeError("precision must be a Precision member")


@dataclass(frozen=True, slots=True)
class VoiceInfo:
    id: str
    name: str


def list_voices(root: str | Path) -> tuple[VoiceInfo, ...]:
    """List installed voices by directory ID without importing inference dependencies."""
    folder = Path(root) / "voices"
    result = []
    for path in sorted(folder.iterdir()):
        if not (path / "model.pth").is_file():
            continue
        name = path.name
        metadata = path / "voice.toml"
        if metadata.is_file():
            with metadata.open("rb") as file:
                name = tomllib.load(file).get("name", name)
            if not isinstance(name, str) or not name.strip():
                raise ValueError(f"Expected a nonempty voice name in {metadata}")
        result.append(VoiceInfo(path.name, name))
    return tuple(result)


def default_voice(root: str | Path) -> VoiceInfo:
    """Resolve the catalog default without loading inference dependencies."""
    voices = list_voices(root)
    if not voices:
        raise ValueError(f"No installed RVC voices in {root}")
    path = Path(root) / "config.toml"
    try:
        with path.open("rb") as file:
            voice_id = tomllib.load(file).get("default_voice")
    except FileNotFoundError:
        return voices[0]
    for voice in voices:
        if voice.id == voice_id:
            return voice
    raise ValueError(f"Expected default_voice to name an installed voice in {path}")


class RVC:
    """Shared CUDA bridge for Silero xenia and RVC v2 generators."""

    def __init__(self, root: str | Path, *, device: str = "cuda", logger: Logger | None = None) -> None:
        ready = False
        try:
            if not re.fullmatch(r"cuda(?::[0-9]+)?", device):
                raise ValueError("RVC requires cuda or cuda:N")
            self._root = Path(root).resolve()
            path = self._root / "bridge/model.safetensors"
            if not path.is_file():
                raise FileNotFoundError(path)
            from ._rvc import Engine

            self._lock = Lock()
            self._voices: WeakSet[RVCVoice] = WeakSet()
            self._engine: Engine | None = Engine(self._root, device)
            ready = True
        finally:
            if logger is not None:
                with suppress(Exception):
                    logger.info("rvc_initialized", success=ready)

    def voices(self) -> tuple[VoiceInfo, ...]:
        return list_voices(self._root)

    def create(
        self,
        voice_id: str | None = None,
        *,
        pitch: int = 0,
        index_rate: float = 0.0,
        protect: float = 0.5,
        precision: Precision = Precision.AMP_FP16,
    ) -> RVCVoice:
        """Load the named or default generator. Positive index_rate requires FAISS and model.index."""
        _check_precision(precision)
        if voice_id is None:
            voice_id = default_voice(self._root).id
        if not voice_id or Path(voice_id).name != voice_id or voice_id == "..":
            raise ValueError("Expected a voice directory ID")
        if type(pitch) is not int or not -24 <= pitch <= 24:
            raise ValueError("pitch must be an integer in [-24, 24] semitones")
        for name, value, limit in (
            ("index_rate", index_rate, 1),
            ("protect", protect, 0.5),
        ):
            if isinstance(value, bool) or not 0 <= value <= limit:
                raise ValueError(f"{name} must be in [0, {limit}]")
        with self._lock:
            if self._engine is None:
                raise RuntimeError("RVC is closed")
            path = self._root / "voices" / voice_id
            if not (path / "model.pth").is_file():
                raise FileNotFoundError(path / "model.pth")
            if index_rate and not (path / "model.index").is_file():
                raise FileNotFoundError(path / "model.index")
            from ._rvc import Model

            model = Model(path, self._engine.device, pitch, index_rate, protect, precision)
            self._engine.warmup(model)
            voice = RVCVoice(self, voice_id, model)
            self._voices.add(voice)
            return voice

    def close(self) -> None:
        """Drain current inference and release all generators and shared weights."""
        with self._lock:
            for voice in self._voices:
                voice._model = None
            self._voices.clear()
            self._engine = None

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None
    ) -> None:
        self.close()


class RVCVoice:
    """A loaded generator from RVC.create(), borrowed by any pipeline using it."""

    def __init__(self, owner: RVC, voice_id: str, model: Model) -> None:
        self.id: Final = voice_id
        self.sample_rate: Final = model.rate
        self._owner = owner
        self._model: Model | None = model

    @property
    def precision(self) -> Precision:
        """Generator policy. Changes wait for current inference without reloading weights."""
        model = self._model
        if model is None:
            raise RuntimeError("RVCVoice is closed")
        return model.precision

    @precision.setter
    def precision(self, value: Precision) -> None:
        _check_precision(value)
        with self._owner._lock:
            if self._model is None:
                raise RuntimeError("RVCVoice is closed")
            self._model.precision = value

    def _check_bridge(self, device: str) -> None:
        import torch

        with self._owner._lock:
            engine = self._owner._engine
            if self._model is None or engine is None:
                raise RuntimeError("RVCVoice is closed")
            selected = torch.device(device if device != "cuda" else f"cuda:{torch.cuda.current_device()}")
            if selected != engine.device:
                raise ValueError("Silero and bridge must use the same CUDA device")

    def _synthesize(self, states: torch.Tensor, cancelled: Callable[[], bool]) -> bytes:
        def check() -> None:
            if cancelled():
                raise CancelledError

        with self._owner._lock:
            engine = self._owner._engine
            if self._model is None or engine is None:
                raise RuntimeError("RVCVoice is closed")
            check()
            return engine.synthesize(self._model, states, check)

    def close(self) -> None:
        with self._owner._lock:
            self._model = None
            self._owner._voices.discard(self)

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None
    ) -> None:
        self.close()
