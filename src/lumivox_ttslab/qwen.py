"""Blocking incremental Russian Qwen3-TTS inference with one local ICL voice."""

import gc
import math
import secrets
from io import BytesIO
from types import TracebackType
from typing import Any, Self, Final
from pathlib import Path
from threading import Lock
from contextlib import suppress
from dataclasses import dataclass
from collections.abc import Generator
from concurrent.futures import CancelledError

from lumivox_core.logger import Logger

from .normalization import NormalizedText
from .pronunciation import Reading, Pronunciation, RussianPronunciation

_MAX_FRAMES = 750  # 60 s at 12.5 Hz
_PROBE = "Добрый день, чем я могу помочь?"
_RNG_LOCK = Lock()


@dataclass(frozen=True, slots=True, kw_only=True)
class QwenGeneration:
    """Per-phrase CUDA seed and Talker sampling options. None draws a new seed per phrase."""

    seed: int | None = 42
    temperature: float = 0.9
    top_k: int = 50
    top_p: float = 1.0
    do_sample: bool = True
    repetition_penalty: float = 1.05

    def __post_init__(self) -> None:
        if self.seed is not None and (type(self.seed) is not int or not 0 <= self.seed < 2**32):
            raise ValueError("seed must be a uint32 or None")
        if type(self.top_k) is not int or self.top_k < 0:
            raise ValueError("top_k must be a nonnegative integer")
        if not isinstance(self.do_sample, bool):
            raise TypeError("do_sample must be a bool")
        for name, value in (
            ("temperature", self.temperature),
            ("top_p", self.top_p),
            ("repetition_penalty", self.repetition_penalty),
        ):
            if isinstance(value, bool) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if self.top_p > 1:
            raise ValueError("top_p must not exceed 1")


def _cuda_rng() -> Any:
    import torch

    return torch.cuda.default_generators[torch.cuda.current_device()]


def _seeded_blocks(engine: Any, stream: Any, seed: int | None) -> Generator[Any]:
    # Both torch.multinomial and the captured Predictor use the default CUDA generator.
    # Borrow it only while advancing the engine, never across a consumer yield.
    rng = _cuda_rng()
    state = None
    while True:
        with _RNG_LOCK:
            previous = rng.get_state()
            try:
                if state is None:
                    # Even with deferred warmup, graph capture must not consume phrase draws.
                    engine.warmup()
                    rng.manual_seed(secrets.randbits(32) if seed is None else seed)
                else:
                    rng.set_state(state)
                block = next(stream, None)
                if block is None:
                    return
                state = rng.get_state()
            finally:
                rng.set_state(previous)
        yield block


def _load(model: Path) -> Any:
    if not model.is_dir():
        raise NotADirectoryError(model)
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
        generation: QwenGeneration = QwenGeneration(),
        pronunciation: RussianPronunciation | None = None,
        logger: Logger | None = None,
    ) -> None:
        if not 1 <= max_chars <= 600:
            raise ValueError("max_chars must be between 1 and 600")
        if chunk_size not in (2, 4, 8):
            raise ValueError("chunk_size must be 2, 4 or 8")
        self._pronunciation = Pronunciation("qwen", pronunciation or RussianPronunciation.qwen())
        self._max_chars = max_chars
        self._chunk_size = chunk_size
        self._mode = non_streaming_mode
        self._generation = generation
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
                for _ in self._decode(_PROBE, generation):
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
                self._pronunciation.close()
                gc.collect()

    def _voice(self, text: str) -> Any:
        transcript = self.prepare(self._text.read_text(encoding="utf-8")).text.strip()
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

    def _decode(self, text: str, generation: QwenGeneration) -> Generator[bytes]:
        import numpy as np

        stream = self._engine.generate_voice_clone_streaming(
            text=text,
            voice_clone_prompt=self._voice(text),
            language="Russian",
            non_streaming_mode=self._mode,
            chunk_size=self._chunk_size,
            temperature=generation.temperature,
            top_k=generation.top_k,
            top_p=generation.top_p,
            do_sample=generation.do_sample,
            repetition_penalty=generation.repetition_penalty,
            # One extra frame distinguishes EOS at exactly 60 s from a truncated response.
            max_new_tokens=_MAX_FRAMES + 1,
        )
        remaining = self.sample_rate * 60
        try:
            for audio, rate, timing in _seeded_blocks(self._engine, stream, generation.seed):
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

    def prepare(self, text: str | NormalizedText) -> Reading:
        return self._pronunciation.prepare(text)

    def synthesize(self, text: str | Reading, *, generation: QwenGeneration | None = None) -> Generator[bytes]:
        """Yield mono S16LE with an optional one-phrase profile. Close early; supersession raises CancelledError."""
        if isinstance(text, str):
            text = text.strip()
        if len(text if isinstance(text, str) else text.text.strip()) > self._max_chars:
            raise ValueError(f"text exceeds {self._max_chars} characters")
        phrase = self._pronunciation.prepare(text).text.strip()
        if not phrase:
            return
        stream = self._decode(phrase, generation or self._generation)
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
