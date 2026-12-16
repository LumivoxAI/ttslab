"""Blocking incremental Russian Qwen3-TTS inference with one local ICL voice."""

import gc
import re
from io import BytesIO
from types import TracebackType
from typing import Any, Self, Final
from pathlib import Path
from threading import Lock
from contextlib import suppress
from collections.abc import Generator
from concurrent.futures import CancelledError

from lumivox_core.logger import Logger

_STRESS = re.compile(r"(?<!\+)\+([аеёиоуыэюя])\u0301?", re.IGNORECASE)
_MAX_FRAMES = 750  # 60 s at 12.5 Hz
_PROBE = "Добрый день, чем я могу помочь?"


def _load(model: Path) -> Any:
    if not model.is_dir():
        raise NotADirectoryError(model)
    from huggingface_hub.constants import HF_HUB_OFFLINE

    # The pinned Torch loader does not forward local_files_only to Transformers.
    if not HF_HUB_OFFLINE:
        raise RuntimeError("set HF_HUB_OFFLINE=1 before importing Hugging Face libraries")
    import torch
    from faster_qwen3_tts import FasterQwen3TTS

    return FasterQwen3TTS.from_pretrained(
        str(model),
        backend="torch",
        device="cuda",
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        local_files_only=True,
    )


def _prepare(engine: Any, audio: bytes, transcript: str) -> Any:
    import numpy as np
    import soundfile as sf

    # The engine's path cache misses in-place edits. Decode the exact snapshot we keyed.
    with sf.SoundFile(BytesIO(audio)) as source:
        rate = source.samplerate
        if source.channels != 1 or not 0 < source.frames <= 30 * rate:
            raise ValueError("expected a nonempty mono reference of at most 30 seconds")
        samples = np.zeros(source.frames + rate // 2, dtype=np.float32)
        source.read(out=samples[: source.frames])
    return engine.model.create_voice_clone_prompt(
        ref_audio=(samples, rate), ref_text=transcript, x_vector_only_mode=False
    )


class QwenTTS:
    """One CUDA model and one replaceable reference. Start a new stream to interrupt the old one."""

    sample_rate: Final = 24_000

    def __init__(
        self,
        model_path: str | Path,
        *,
        reference_audio: str | Path,
        reference_text: str | Path,
        warmup: bool = True,
        max_chars: int = 600,
        chunk_size: int = 4,
        non_streaming_mode: bool | None = None,
        logger: Logger | None = None,
    ) -> None:
        if not 1 <= max_chars <= 600:
            raise ValueError("max_chars must be between 1 and 600")
        if chunk_size not in (2, 4, 8):
            raise ValueError("chunk_size must be 2, 4 or 8")
        self._max_chars = max_chars
        self._chunk_size = chunk_size
        self._mode = non_streaming_mode
        self._audio = Path(reference_audio).absolute()
        self._text = Path(reference_text).absolute()
        self._lock = Lock()
        self._engine: Any = None
        self._reference: tuple[bytes, str] | None = None
        self._prompt: Any = None
        self._active: Generator[bytes] | None = None
        ready = False
        try:
            self._engine = _load(Path(model_path).resolve())
            if warmup:
                self._engine.warmup()
                for _ in self._decode(_PROBE):
                    pass
            ready = True
        finally:
            if not ready:
                self.close()
            if logger is not None:
                with suppress(Exception):
                    logger.info("qwen_initialized", success=ready)

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, traceback: TracebackType | None
    ) -> None:
        self.close()

    def _cancel(self) -> None:
        if self._active is not None:
            stream, self._active = self._active, None
            stream.close()

    def close(self) -> None:
        """Wait for the current block, not the consumer or the remainder of the utterance."""
        with self._lock:
            if self._engine is None:
                return
            try:
                self._cancel()
            finally:
                self._engine = self._prompt = self._reference = None
                gc.collect()

    def _voice(self, text: str) -> Any:
        transcript = self._text.read_text(encoding="utf-8").strip()
        if not 1 <= len(transcript) <= 600:
            raise ValueError("reference transcript must contain 1 to 600 characters")
        reference = (self._audio.read_bytes(), transcript)
        if reference != self._reference:
            self._prompt = _prepare(self._engine, *reference)
            self._reference = reference
        if self._mode:
            # Full-text conditioning adds both strings to the acoustic prefill.
            # Reserve the entire generation budget so the static graph cannot silently stop early.
            encode = self._engine.model.processor.tokenizer.encode
            if len(encode(text)) + len(encode(transcript)) + len(self._prompt[0].ref_code) + 32 + _MAX_FRAMES >= 2048:
                raise ValueError("Qwen reference and text exceed the generation context")
        return self._prompt

    def _decode(self, text: str) -> Generator[bytes]:
        import numpy as np

        stream = self._engine.generate_voice_clone_streaming(
            text=text,
            voice_clone_prompt=self._voice(text),
            language="Russian",
            non_streaming_mode=self._mode,
            chunk_size=self._chunk_size,
            # One extra frame distinguishes EOS at exactly 60 s from a truncated response.
            max_new_tokens=_MAX_FRAMES + 1,
        )
        remaining = self.sample_rate * 60
        try:
            for audio, rate, timing in stream:
                if timing["total_steps_so_far"] > _MAX_FRAMES or audio.size > remaining:
                    raise RuntimeError("Qwen generation truncated at duration limit")
                if rate != self.sample_rate or audio.ndim != 1 or not audio.size or not np.isfinite(audio).all():
                    raise RuntimeError("invalid Qwen audio block or sample rate")
                remaining -= audio.size
                scaled = audio * 32768.0
                np.clip(scaled, -32768, 32767, out=scaled)
                yield np.rint(scaled, out=scaled).astype("<i2").tobytes()
            if remaining == self.sample_rate * 60:
                raise RuntimeError("Qwen produced no audio")
        finally:
            stream.close()

    def synthesize(self, text: str) -> Generator[bytes]:
        """Yield mono S16LE blocks. Close the generator on early exit; supersession raises CancelledError."""
        phrase = text.strip()
        if not phrase:
            return
        if len(phrase) > self._max_chars:
            raise ValueError(f"text exceeds {self._max_chars} characters")
        stream = self._decode(_STRESS.sub(r"\1" + "\u0301", phrase))
        with self._lock:
            if self._engine is None:
                raise RuntimeError("QwenTTS is closed")
            self._cancel()
            self._active = stream
        try:
            while True:
                with self._lock:
                    if self._active is not stream:
                        raise CancelledError("Qwen synthesis interrupted")
                    block = next(stream, None)
                    if block is None:
                        return
                yield block
        finally:
            with self._lock:
                if self._active is stream:
                    self._cancel()
