"""Local, blocking Silero speech synthesis. Install the silero extra for inference."""

import gc
import re
import hashlib
from types import TracebackType
from typing import TYPE_CHECKING, Self, Final, Protocol, cast
from pathlib import Path
from threading import Lock
from contextlib import suppress, nullcontext
from collections.abc import Callable, Iterator

from lumivox_core.logger import Logger

from .accent import AccentedText, RussianAccent
from .normalization import NormalizedText
from .pronunciation import Reading, Pronunciation, RussianPronunciation
from ._silero_context import Unaligned, SuffixModel

if TYPE_CHECKING:
    import torch

_RU_SHA256 = "04cc9b1d08ce38bcaa9d02c488d80d3e6806d17f7eaa7c95982f36a3cbf50b2e"
_EN_SHA256 = "02b71034d9f13bc4001195017bac9db1c6bb6115e03fea52983e8abcff13b665"
RU_VOICES: Final = ("aidar", "baya", "kseniya", "xenia", "eugene")
EN_VOICES: Final = tuple(f"en_{i}" for i in range(118))
_WORD = re.compile(r"[a-zA-Z]+|(?:\+(?=[аеёиоуыэюяАЕЁИОУЫЭЮЯ]))?[а-яА-ЯёЁ]+")
_DIGITS = "ноль один два три четыре пять шесть семь восемь девять".split()
_UNSUPPORTED = "Не могу озвучить этот фрагмент."
_WARMUP = ("Я готов открыть замок.", "Готово.", "Открыть замок?")


def _context_pcm(render: Callable[[str], bytes]) -> bytes:
    # Keep clause boundaries independent of the incremental text segmenter.
    parts = []
    size = 0
    for phrase in (
        "Сегодня днём в Москве около пяти градусов тепла,",
        "облачно, временами небольшой дождь.",
        "К вечеру похолодает до двух градусов,",
        "а ночью температура опустится до минус трёх.",
        "На дорогах возможна гололедица.",
        "Если собираешься возвращаться поздно, лучше возьми тёплую куртку.",
    ):
        part = render(phrase)
        parts.append(part)
        size += len(part)
        if size >= 8 * SileroTTS.sample_rate * 2:
            break
    return b"".join(parts)


class _RussianPart(Protocol):
    q_model_unpacked: bool

    def unpack_q_model(self) -> None: ...


def _phrases(text: str) -> Iterator[tuple[str, str]]:
    # Keep punctuation with the preceding voice. Script is not language detection.
    start = 0
    speaker = ""
    for match in _WORD.finditer(text):
        voice = "en" if match[0].isascii() else "ru"
        if speaker and voice != speaker:
            yield speaker, text[start : match.start()].strip()
            start = match.start()
        speaker = voice
    if speaker:
        yield speaker, text[start:]
    else:
        digits = " ".join(_DIGITS[int(d)] for d in text if d.isdecimal())
        yield "ru", digits or _UNSUPPORTED


class _Voice(Protocol):
    def to(self, device: str) -> None: ...

    def apply_tts(self, *, text: str, speaker: str, sample_rate: int, **options: bool) -> "torch.Tensor": ...


def _load(path: Path, digest: str, device: str) -> _Voice:
    from torch.package import PackageImporter

    with path.open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != digest:
            raise ValueError("unexpected Silero package SHA-256")
        file.seek(0)
        model = PackageImporter(file).load_pickle("tts_models", "model")
    if digest == _RU_SHA256:
        # v5_6_ru also disables global JIT profiling in its lazy unpack branch.
        # Do only the model-local initialization, once, before sharing the voice.
        for part in cast(list[_RussianPart], model.packages):
            if not part.q_model_unpacked:
                part.unpack_q_model()
                part.q_model_unpacked = True
    if device != "cpu":
        model.to(device)
    return cast(_Voice, model)


class SileroTTS:
    """Load and optionally warm all available voices before returning."""

    sample_rate: Final = 24_000

    def __init__(
        self,
        ru_path: str | Path,
        *,
        english_path: str | Path | None = None,
        device: str = "cpu",
        warmup: bool = True,
        max_chars: int = 600,
        pronunciation: RussianPronunciation | None = None,
        accent_path: str | Path | None = None,
        accent: RussianAccent | None = None,
        logger: Logger | None = None,
    ) -> None:
        if max_chars < 1:
            raise ValueError("max_chars must be positive")
        self._pronunciation = Pronunciation(
            "silero", pronunciation or RussianPronunciation.silero(), accent_path, accent
        )
        self._max_chars = max_chars
        self._cuda = device != "cpu"
        self._lock = Lock()
        self._suffix: SuffixModel | None = None
        self._russian: _Voice | None = None
        self._english: _Voice | None = None
        ready = False
        try:
            if self._cuda:
                import torch

                if not re.fullmatch(r"cuda(?::[0-9]+)?", device):
                    raise ValueError("device must be cpu, cuda or cuda:N")
                if not torch.cuda.is_available():
                    raise RuntimeError("CUDA unavailable")
                index = torch.cuda.current_device() if device == "cuda" else int(device[5:])
                if index >= torch.cuda.device_count():
                    raise ValueError("CUDA device unavailable")
                device = f"cuda:{index}"
            self._russian = _load(Path(ru_path), _RU_SHA256, device)
            if english_path is not None and Path(english_path).is_file():
                self._english = _load(Path(english_path), _EN_SHA256, device)
            if warmup:
                # TorchScript profiles and optimizes on successive calls. Exercise
                # homographs as well as a plain statement before the first turn.
                for text in _WARMUP:
                    self._render("xenia", text, 60 * self.sample_rate)
                if self._english is not None:
                    for text in ("Hello.", "All done.", "How can I help?"):
                        self._render("en_0", text, 60 * self.sample_rate)
            ready = True
        finally:
            if not ready:
                self.close()
            if logger is not None:
                with suppress(Exception):
                    logger.info("silero_initialized", success=ready)

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, traceback: TracebackType | None
    ) -> None:
        self.close()

    def close(self) -> None:
        """Wait for the active run and release both packages. Repeated calls are safe."""
        with self._lock:
            self._pronunciation.close()
            if self._russian is None:
                return
            self._suffix = None
            self._russian = self._english = None
            # PackageImporter modules form cycles. Do not flush other users' CUDA cache.
            gc.collect()

    def _context_pcm(self, ru_voice: str) -> bytes:
        with self._lock:
            return _context_pcm(lambda text: self._render(ru_voice, text, 60 * self.sample_rate))

    def _continuation(self, speaker: str, left: str, text: str) -> bytes:
        with self._lock:
            return self._render(
                speaker, text, 60 * self.sample_rate, prepared=not self._pronunciation.native, left=left
            )

    def _windows(self, speaker: str, left: str, text: str) -> Iterator[tuple[bytes, bool]]:
        import torch

        # Private pipeline worker only. Restore the package before any queue wait.
        with torch.inference_mode(), torch.jit.optimized_execution(False) if self._cuda else nullcontext():
            with self._lock:
                if self._suffix is None:
                    self._suffix = SuffixModel(self._russian.packages[0])  # type: ignore[union-attr]
                options = self._options(not self._pronunciation.native)
                try:
                    blocks = self._suffix.render(
                        left, text, windowed=True, speaker=speaker, sample_rate=self.sample_rate, **options
                    )
                except Unaligned:
                    blocks = self._suffix.render(
                        "", text, windowed=True, speaker=speaker, sample_rate=self.sample_rate, **options
                    )
            yield from blocks

    @staticmethod
    def _options(prepared: bool) -> dict[str, bool]:
        if prepared:
            return dict(put_accent=False, put_yo=False, put_stress_homo=False, put_yo_homo=False)
        return {}

    def _render(
        self,
        speaker: str,
        text: str,
        remaining: int,
        *,
        ru_voice: str = "xenia",
        prepared: bool = False,
        left: str = "",
    ) -> bytes:
        import torch

        model = self._russian
        if model is None:
            raise RuntimeError("SileroTTS is closed")
        if speaker.startswith("en_"):
            prepared = False
            if self._english is None:
                speaker, text = ru_voice, "Английский голос не установлен."
            else:
                model = self._english
        elif not re.search("[а-яА-Я]", text):
            # Silero excludes even standalone ё.
            text = _UNSUPPORTED
            prepared = False
        # CUDA JIT specialization fails on complex tensors (pytorch/pytorch#156814).
        # The executor flag is thread-local and restored on exit.
        with torch.inference_mode(), torch.jit.optimized_execution(False) if self._cuda else nullcontext():
            options = self._options(prepared)
            if left:
                if self._suffix is None:
                    self._suffix = SuffixModel(model.packages[0])  # type: ignore[attr-defined]
                try:
                    audio = self._suffix.render(left, text, speaker=speaker, sample_rate=self.sample_rate, **options)
                except Unaligned:
                    audio = model.apply_tts(text=text, speaker=speaker, sample_rate=self.sample_rate, **options)
            else:
                audio = model.apply_tts(text=text, speaker=speaker, sample_rate=self.sample_rate, **options)
            if not 0 < audio.numel() <= remaining:
                raise ValueError("invalid synthesized duration")
            pcm: bytes = audio.mul_(32767).clamp_(-32768, 32767).short().cpu().numpy().tobytes()
            return pcm

    def prepare(self, text: str | NormalizedText, *, final: bool = True) -> Reading:
        return self._pronunciation.prepare(text, final=final)

    def synthesize(
        self, text: str | AccentedText | Reading, *, ru_voice: str = "xenia", en_voice: str = "en_0"
    ) -> Iterator[bytes]:
        """Yield mono S16LE per script run. AccentedText replaces native Russian stress and ё prediction."""
        if ru_voice not in RU_VOICES or en_voice not in EN_VOICES:
            raise ValueError("unknown Silero voice for the selected language")
        if isinstance(text, AccentedText):
            text, prepared = text.marked.strip(), True
        else:
            text, prepared = self._pronunciation.prepare(text).text.strip(), not self._pronunciation.native
        if not text:
            return
        if len(text) > self._max_chars:
            raise ValueError(f"text exceeds {self._max_chars} characters")
        remaining = 60 * self.sample_rate
        for language, phrase in _phrases(text):
            speaker = en_voice if language == "en" else ru_voice
            if len(phrase) > self._max_chars:  # Digit expansion can exceed the input limit.
                phrase = _UNSUPPORTED
                prepared = False
            with self._lock:
                pcm = self._render(speaker, phrase, remaining, ru_voice=ru_voice, prepared=prepared)
            remaining -= len(pcm) // 2
            yield pcm
