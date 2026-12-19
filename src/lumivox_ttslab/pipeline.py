"""One resident inference worker, independent synchronous input and output."""

from types import TracebackType
from typing import Self
from pathlib import Path
from functools import partial
from threading import Event, Thread, Condition
from collections import deque
from dataclasses import dataclass
from collections.abc import Callable, Iterator
from concurrent.futures import CancelledError

from .f5 import F5Generation
from .rvc import RVCVoice, RVCContext
from .accent import RussianAccent
from ._speech import Attempt, Renderer, BusyError, SynthesisError, VoiceConverter
from ._segments import boundary, prepare_segment
from .pronunciation import Reading, RussianPronunciation


@dataclass(frozen=True, slots=True)
class Audio:
    """Mono S16LE block. All blocks of a segment share its original [start, end) span."""

    pcm: bytes
    sample_rate: int
    start: int
    end: int
    reading: Reading | None = None
    is_final: bool = True


class SpeechStream(Iterator[Audio]):
    """One writer, one reader. Control operations may run on any thread."""

    def __init__(self, pipe: "SpeechPipeline", speculative: bool) -> None:
        self._pipe = pipe
        self._changed = pipe._changed
        self._cancel = Attempt()
        self._drained = Event()
        self._committed = not speculative
        self._eof = False
        self._overflow = ""
        self._text = ""
        self._audio: deque[Audio] = deque()
        self._error: SynthesisError | None = None

    def _check(self) -> None:
        if self._cancel.is_set():
            raise CancelledError
        if self._error is not None:
            raise self._error

    def push_text(self, text: str) -> None:
        """Append exactly, blocking for input capacity. A push is not a boundary."""
        if not isinstance(text, str):
            raise TypeError("Expected str")
        start = 0
        with self._changed:
            while True:
                self._check()
                if self._eof:
                    raise RuntimeError("Input has ended")
                if start == len(text):
                    return
                space = self._pipe._chars - len(self._text)
                if not space:
                    self._overflow = text[start]
                    self._changed.notify_all()
                    self._changed.wait()
                    continue
                self._text += text[start : start + space]
                start += min(space, len(text) - start)
                self._changed.notify_all()

    def end_input(self) -> None:
        """Finish once, without waiting for generation or granting credit."""
        with self._changed:
            self._check()
            self._eof = True
            self._changed.notify_all()

    def commit(self) -> None:
        with self._changed:
            self._committed = True
            self._changed.notify_all()

    def cancel(self) -> None:
        """Invalidate even unread output of a completed attempt. Never wait for inference."""
        with self._changed:
            self._cancel.set()
            self._audio.clear()
            self._text = ""
            if self._pipe._active is self:
                self._pipe._active = None
                if self._pipe._running is not self:
                    self._drained.set()
            self._changed.notify_all()

    def wait_drained(self) -> None:
        """Wait for the worker to stop processing this attempt, not for playback."""
        self._drained.wait()

    def __next__(self) -> Audio:
        with self._changed:
            while not self._audio:
                self._check()
                if self._drained.is_set():
                    raise StopIteration
                self._changed.wait()
            result = self._audio.popleft()
            self._changed.notify_all()
            return result

    def _generate(self, renderer: Renderer) -> None:
        offset = start = 0
        while True:
            with self._changed:
                self._check()
                text = self._text.lstrip()
                if len(text) != len(self._text):
                    offset += len(self._text) - len(text)
                    self._text = text
                    self._overflow = ""
                    self._changed.notify_all()
                if not text:
                    if self._eof:
                        return
                    self._changed.wait()
                    continue
                if (start and not self._committed) or len(self._audio) >= self._pipe._clips:
                    self._changed.wait()
                    continue
                eof, full = self._eof, self._overflow
            end = boundary(text, eof, full, prefer_clause=self._pipe._prefer_clause)
            if end is None:
                with self._changed:
                    if self._text is text and not (self._eof or self._overflow or self._cancel.is_set()):
                        self._changed.wait()
                continue
            end, prepared = prepare_segment(renderer, text[:end], self._cancel, final=eof and end == len(text))
            with self._changed:
                self._check()
                self._text = self._text[end:]
                self._overflow = ""
                self._changed.notify_all()
            offset += end
            blocks = self._pipe._blocks
            output = blocks(prepared, self._cancel) if blocks else ((renderer.render(prepared, self._cancel), True),)
            for pcm, final in output:
                with self._changed:
                    self._check()
                    self._audio.append(Audio(pcm, renderer.sample_rate, start, offset, prepared, final))
                    self._changed.notify_all()
                    while not final and len(self._audio) >= self._pipe._clips:
                        self._changed.wait()
                        self._check()
            start = offset


class _ConvertedRenderer:
    def __init__(self, renderer: Renderer, converter: VoiceConverter, context: RVCContext | None = None) -> None:
        self._renderer = renderer
        self._convert = converter.convert
        if context is not None and isinstance(converter, RVCVoice):
            self._convert = partial(converter.convert, context=context)

    @property
    def sample_rate(self) -> int:
        return 24000

    def prepare(self, text: str, *, final: bool = True) -> Reading:
        return self._renderer.prepare(text, final=final)

    def render(self, prepared: Reading, cancel: Event) -> bytes:
        pcm = self._renderer.render(prepared, cancel)
        if cancel.is_set():
            raise CancelledError
        converted = self._convert(
            pcm,
            sample_rate=self._renderer.sample_rate,
            output_sample_rate=24000,
            cancelled=cancel.is_set,
        )
        if cancel.is_set():
            raise CancelledError
        if converted.sample_rate != 24000:
            raise SynthesisError("Voice converter must return 24000 Hz audio")
        return converted.pcm

    def close(self) -> None:
        self._renderer.close()


class SpeechPipeline:
    """Use f5() or silero() and close the pipeline after the last attempt."""

    def __init__(self, renderer: Renderer, *, max_pending_chars: int = 4096, max_pending_audio: int = 2) -> None:
        if type(max_pending_chars) is not int or max_pending_chars < 64:
            renderer.close()
            raise ValueError("max_pending_chars must be an integer >= 64")
        if type(max_pending_audio) is not int or max_pending_audio < 1:
            renderer.close()
            raise ValueError("max_pending_audio must be a positive integer")
        self._sample_rate = renderer.sample_rate
        self._chars = max_pending_chars
        self._clips = max_pending_audio
        self._prefer_clause = False
        self._blocks: Callable[[Reading, Event], Iterator[tuple[bytes, bool]]] | None = None
        self._changed = Condition()
        self._active: SpeechStream | None = None
        self._running: SpeechStream | None = None
        self._closed = False
        self._worker = Thread(target=self._run, args=(renderer,), name="ttslab", daemon=True)
        self._worker.start()

    @property
    def sample_rate(self) -> int:
        return self._sample_rate

    @classmethod
    def f5(
        cls,
        checkpoint: str | Path,
        vocab: str | Path,
        vocos: str | Path,
        *,
        reference_audio: str | Path,
        reference_text: str,
        pronunciation: RussianPronunciation | None = None,
        accent_path: str | Path | None = None,
        accent: RussianAccent | None = None,
        device: str = "cuda",
        generation: F5Generation = F5Generation(),
        max_pending_chars: int = 4096,
        max_pending_audio: int = 2,
    ) -> Self:
        from ._f5_renderer import F5Renderer

        renderer = F5Renderer(
            checkpoint,
            vocab,
            vocos,
            reference_audio=reference_audio,
            reference_text=reference_text,
            accent_path=accent_path,
            accent=accent,
            pronunciation=pronunciation,
            device=device,
            generation=generation,
        )
        return cls(renderer, max_pending_chars=max_pending_chars, max_pending_audio=max_pending_audio)

    @classmethod
    def silero(
        cls,
        ru_path: str | Path,
        *,
        english_path: str | Path | None = None,
        pronunciation: RussianPronunciation | None = None,
        accent_path: str | Path | None = None,
        accent: RussianAccent | None = None,
        device: str = "cpu",
        ru_voice: str = "xenia",
        en_voice: str = "en_0",
        max_pending_chars: int = 4096,
        max_pending_audio: int = 2,
        voice_converter: VoiceConverter | None = None,
        rvc_context: bool = True,
        windowed: bool = False,
    ) -> Self:
        """Prepare source speech at setup for native RVC voices unless rvc_context is disabled."""
        from ._silero_renderer import SileroRenderer

        if windowed and voice_converter is not None and not isinstance(voice_converter, RVCVoice):
            raise ValueError("Windowed conversion requires a native RVCVoice")
        source = SileroRenderer(
            ru_path,
            english_path=english_path,
            device=device,
            ru_voice=ru_voice,
            en_voice=en_voice,
            pronunciation=pronunciation,
            accent_path=accent_path,
            accent=accent,
        )
        renderer: Renderer = source
        context = None
        try:
            if windowed:
                source.warm_windows()
            if voice_converter is not None:
                if rvc_context and isinstance(voice_converter, RVCVoice):
                    context = voice_converter.prepare_context(source.context_pcm(), sample_rate=source.sample_rate)
                if not windowed:
                    renderer = _ConvertedRenderer(source, voice_converter, context)
        except BaseException:
            source.close()
            raise
        pipe = cls(renderer, max_pending_chars=max_pending_chars, max_pending_audio=max_pending_audio)
        pipe._prefer_clause = True
        if windowed:
            if isinstance(voice_converter, RVCVoice):
                from ._rvc_windows import converted_blocks

                pipe._blocks = partial(converted_blocks, source, voice_converter, context)
            else:
                pipe._blocks = source.blocks
        return pipe

    def stream(self, *, speculative: bool = False) -> SpeechStream:
        with self._changed:
            if self._closed:
                raise RuntimeError("Pipeline is closed")
            if self._active is not None:
                raise BusyError("Another stream owns the pipeline")
            self._active = SpeechStream(self, speculative)
            self._changed.notify_all()
            return self._active

    def _run(self, renderer: Renderer) -> None:
        try:
            while True:
                with self._changed:
                    while self._active is None and not self._closed:
                        self._changed.wait()
                    if self._closed:
                        return
                    stream = self._running = self._active
                assert stream is not None
                error = None
                try:
                    stream._generate(renderer)
                except SynthesisError as exc:
                    error = exc
                except Exception as exc:
                    error = SynthesisError("Speech synthesis failed")
                    error.__cause__ = exc
                finally:
                    stream._cancel.clause = ""
                with self._changed:
                    if self._active is stream:
                        stream._error = error
                        self._active = None
                    self._running = None
                    stream._drained.set()
                    self._changed.notify_all()
                del stream, error
        finally:
            renderer.close()

    def close(self) -> None:
        with self._changed:
            self._closed = True
            if self._active is not None:
                self._active.cancel()
            self._changed.notify_all()
        self._worker.join()
        self._blocks = None

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None
    ) -> None:
        self.close()
