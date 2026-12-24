"""Local Fish Speech 1.5 candidate synthesis, not a live speech pipeline or a labeler."""

import os
import re
import sys
import json
import socket
import subprocess
from types import TracebackType
from typing import Self, Final, Literal
from pathlib import Path
from threading import Lock
from contextlib import suppress
from dataclasses import dataclass
from collections.abc import Sequence
from multiprocessing.connection import Connection

from lumivox_core.logger import Logger

MAX_TOKENS: Final = 1024


@dataclass(frozen=True, slots=True, kw_only=True)
class FishGeneration:
    """One sampling profile. A seed is a replay input, not a speaker ID."""

    seed: int = 42
    temperature: float = 0.6
    top_p: float = 0.9
    repetition_penalty: float = 1.2

    def __post_init__(self) -> None:
        if type(self.seed) is not int or not 0 <= self.seed < 2**32:
            raise ValueError("Fish: seed должен быть целым числом от 0 до 4294967295")
        for name, value in (("temperature", self.temperature), ("repetition_penalty", self.repetition_penalty)):
            if type(value) not in (int, float) or not 0 < value < 2:
                raise ValueError(f"Fish: {name} должен быть больше 0 и меньше 2")
        if type(self.top_p) not in (int, float) or not 0 < self.top_p <= 1:
            raise ValueError("Fish: top_p должен быть больше 0 и не больше 1")


class FishError(RuntimeError):
    """Synthesis failure with a safe message, never raw worker exception text."""


def _requests(texts: Sequence[str], generation: FishGeneration | Sequence[FishGeneration]) -> bytes:
    if isinstance(texts, str) or not isinstance(texts, Sequence) or not 1 <= len(texts) <= 256:
        raise ValueError("Expected a sequence of 1–256 Fish prompts")
    if isinstance(generation, FishGeneration):
        generation = (generation,) * len(texts)
    if not isinstance(generation, Sequence) or len(generation) != len(texts):
        raise ValueError("Expected one FishGeneration or one per prompt")
    rows = []
    for text, profile in zip(texts, generation, strict=True):
        if not isinstance(text, str) or not 1 <= len(text := text.strip()) <= 600:
            raise ValueError("Expected 1–600 characters of raw text per Fish prompt")
        if not isinstance(profile, FishGeneration):
            raise ValueError("Expected FishGeneration for each prompt")
        rows.append((text, profile.seed, profile.temperature, profile.top_p, profile.repetition_penalty))
    return json.dumps(rows).encode()


class FishSpeechTTS:
    """Resident CUDA worker for offline evaluation. Screen all outputs before use.

    Batch mode groups equal-length prompts and sampling settings at width 16.
    Serial mode is the original listening control. They are not sample-equivalent.
    """

    sample_rate: Final = 44100

    def __init__(
        self,
        model: str | Path,
        *,
        device: str = "cuda",
        mode: Literal["batch", "serial"] = "batch",
        logger: Logger | None = None,
    ) -> None:
        self._lock = Lock()
        self._process: subprocess.Popen[bytes] | None = None
        ready = False
        try:
            if not re.fullmatch(r"cuda(?::[0-9]+)?", device) or mode not in ("batch", "serial"):
                raise ValueError("Fish requires cuda or cuda:N and mode='batch' or 'serial'")
            path = Path(model).resolve()
            runtime = path.parent / "runtime"
            for artifact in (
                path / "model.pth",
                path / "firefly-gan-vq-fsq-8x1024-21hz-generator.pth",
                path / "config.json",
                path / "special_tokens.json",
                path / "tokenizer.tiktoken",
                runtime / "fish-speech-1.5.0/tools/llama/generate.py",
            ):
                if not artifact.is_file():
                    raise FileNotFoundError(artifact)
            parent, child = socket.socketpair()
            with parent, child:
                self._process = subprocess.Popen(
                    [
                        sys.executable,
                        "-I",
                        "-m",
                        "lumivox_ttslab._fish_worker",
                        str(child.fileno()),
                        str(path),
                        device,
                        mode,
                    ],
                    pass_fds=(child.fileno(),),
                    start_new_session=True,
                    env={**os.environ, "HF_HUB_OFFLINE": "1", "TQDM_DISABLE": "1"},
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                self._channel = Connection(parent.detach())
            if self._receive() != b"ready":
                raise FishError("Проверьте установку Fish Speech 1.5 и поддержку BF16 на GPU.")
            ready = True
        finally:
            if not ready:
                self.close()
            if logger is not None:
                with suppress(Exception):
                    logger.info("fish_initialized", success=ready)

    def _receive(self) -> bytes:
        if not self._channel.poll(180):
            raise TimeoutError("Fish Speech worker timed out")
        try:
            reply = self._channel.recv_bytes()
        except EOFError:
            raise FishError("Процесс Fish Speech завершился. Проверьте установку и CUDA.") from None
        if reply == b"oom":
            raise MemoryError("Fish Speech ran out of CUDA memory")
        return reply

    def synthesize(self, text: str, *, generation: FishGeneration = FishGeneration()) -> bytes:
        """Return one complete 44.1 kHz mono S16LE clip or raise FishError."""
        result = self.synthesize_batch([text], generation=[generation])[0]
        if isinstance(result, FishError):
            raise result
        return result

    def synthesize_batch(
        self, texts: Sequence[str], *, generation: FishGeneration | Sequence[FishGeneration] = FishGeneration()
    ) -> list[bytes | FishError]:
        """Return one clip or FishError per input, in order. Invalid requests fail as a whole."""
        request = _requests(texts, generation)
        with self._lock:
            if self._process is None:
                raise RuntimeError("FishSpeechTTS is closed")
            try:
                self._channel.send_bytes(request)
                order = self._receive()
                if order == b"too-long":
                    raise ValueError("Fish batch prompts must fit 128 encoded positions including the system message")
                outputs: dict[int, bytes | FishError] = {}
                for index in order:
                    audio = self._receive()
                    if audio == b"limit":
                        outputs[index] = FishError(
                            "Достигнут лимит Fish Speech (около 47 с). Сократите текст или смените seed."
                        )
                    elif not audio:
                        outputs[index] = FishError("Fish Speech не вернул аудио. Измените текст или seed.")
                    else:
                        outputs[index] = audio
                return [outputs[i] for i in range(len(order))]
            except (OSError, FishError, MemoryError, KeyboardInterrupt):
                self._stop()
                raise

    def _stop(self) -> None:
        if self._process is not None:
            self._channel.close()
            self._process.terminate()
            self._process.wait()
            self._process = None

    def close(self) -> None:
        """Wait for the current request and release the isolated CUDA worker."""
        with self._lock:
            self._stop()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None
    ) -> None:
        self.close()
