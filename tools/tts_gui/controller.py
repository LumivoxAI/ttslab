from __future__ import annotations

import time
import threading
from typing import Literal
from pathlib import Path
from contextlib import closing, suppress
from collections import OrderedDict
from dataclasses import field, replace, dataclass
from collections.abc import Callable, Generator

from lumivox_core.logger import Logger

from lumivox_ttslab import Reading, SpeechStream, SpeechPipeline, RussianPronunciation
from lumivox_ttslab.f5 import F5TTS, F5Generation
from lumivox_ttslab.rvc import RVC, RVCVoice, Precision, RVCContext, ConvertedAudio
from lumivox_ttslab.qwen import QwenTTS, QwenGeneration
from lumivox_ttslab.accent import RussianAccent
from lumivox_ttslab.silero import SileroTTS, _context_pcm
from lumivox_ttslab.normalization import NormalizedText, RussianNormalizer
from lumivox_ttslab.pronunciation import Pronunciation

from .results import Config, Result, Settings, F5Settings, QwenSettings

Action = Literal["load", "generate", "unload", "all"]
Slot = Literal["A", "B"]
_HISTORY_LIMIT = 12


@dataclass(frozen=True, slots=True)
class Attempt:
    owner: str
    action: Action
    settings: Config
    text: str = ""
    generation: QwenGeneration | F5Generation | None = None
    _cancelled: threading.Event = field(default_factory=threading.Event, compare=False, repr=False)


@dataclass(frozen=True, slots=True)
class Snapshot:
    status: str
    busy: bool
    error: str | None
    loaded: tuple[Config, ...]
    vram: str
    history: tuple[Result, ...]
    a: str | None
    b: str | None


class _Pipeline:
    """Capture the input to the real segment converter during one serialized GUI attempt."""

    def __init__(self, config: Settings, accent: RussianAccent | None = None) -> None:
        self.voice: RVCVoice | None = None
        self.context: RVCContext | None = None
        self.source: list[bytes] = []
        self.pipe = SpeechPipeline.silero(
            config.ru_path,
            english_path=config.english_path,
            device=config.device,
            ru_voice=config.ru_voice,
            en_voice=config.en_voice,
            pronunciation=config.pronunciation,
            accent=accent,
            # The entire editor submission must fit before we start reading audio.
            max_pending_chars=max(4096, config.max_chars),
            voice_converter=self,
        )
        self.sample_rate = self.pipe.sample_rate

    def context_pcm(self) -> bytes:
        # No target is attached during setup. These streams never enter the result or source export.
        def render(text: str) -> bytes:
            stream = self.pipe.stream()
            stream.push_text(text)
            stream.end_input()
            return b"".join(clip.pcm for clip in stream)

        return _context_pcm(render)

    def convert(
        self,
        pcm: bytes,
        *,
        sample_rate: int,
        output_sample_rate: int | None = None,
        cancelled: Callable[[], bool] | None = None,
    ) -> ConvertedAudio:
        if self.voice is None:
            return ConvertedAudio(pcm, sample_rate)
        self.source.append(pcm)
        return self.voice.convert(
            pcm,
            sample_rate=sample_rate,
            output_sample_rate=output_sample_rate,
            context=self.context,
            cancelled=cancelled,
        )

    def close(self) -> None:
        self.pipe.close()


@dataclass(slots=True)
class _Instance:
    settings: Config
    model: SileroTTS | QwenTTS | F5TTS | _Pipeline
    english_loaded: bool
    warnings: tuple[str, ...]
    context: RVCContext | None = None
    context_voice: str | None = None

    def blocks(
        self,
        text: Reading,
        config: Config,
        generation: QwenGeneration | F5Generation | None = None,
        cancel: threading.Event | None = None,
        reference_text: str | Reading = "",
    ) -> Generator[bytes]:
        if isinstance(self.model, QwenTTS):
            yield from self.model.synthesize(
                text, generation=generation if isinstance(generation, QwenGeneration) else None
            )
        elif isinstance(self.model, F5TTS):
            assert isinstance(config, F5Settings) and isinstance(generation, F5Generation)
            yield self.model.synthesize(
                text,
                reference_audio=config.reference / "data.wav",
                reference_text=reference_text,
                generation=generation,
                cancel=cancel,
            )
        else:
            assert isinstance(config, Settings) and not isinstance(self.model, _Pipeline)
            yield from self.model.synthesize(text, ru_voice=config.ru_voice, en_voice=config.en_voice)


class _SetupError(RuntimeError):
    """Safe user-facing diagnostics without exception details or input data."""


class Controller:
    """Serialized owner-scoped lifecycle for the GUI's warm models."""

    def __init__(self, logger: Logger, data: Path | None = None) -> None:
        self._logger = logger.bind(module="ttslab")
        self._data = data or Path(__file__).resolve().parents[2].parent / "data"
        self._lock = threading.RLock()
        self._idle = threading.Condition(self._lock)
        self._instances: OrderedDict[Config, _Instance] = OrderedDict()
        self._estimates: dict[tuple[str, str, bool], int] = {}
        self._vram = "VRAM · нет данных"
        self._history: list[Result] = []
        self._pins: dict[Slot, str | None] = {"A": None, "B": None}
        self._active: Attempt | None = None
        self._running = False
        self._status = "Не загружено"
        self._error: str | None = None
        self._shutdown = False
        self._preparation_lock = threading.Lock()
        self._normalizer: RussianNormalizer | None = None
        self._accent: RussianAccent | None = None
        self._rvc_engine: RVC | None = None
        self._rvc_voice: RVCVoice | None = None
        self._voice_key: tuple[str, int, float, float, float] | None = None
        self._stream: SpeechStream | None = None

    def claim(
        self,
        owner: str,
        action: Action,
        settings: Config,
        text: str = "",
        generation: QwenGeneration | F5Generation | None = None,
    ) -> Attempt:
        if action not in ("load", "generate", "unload", "all"):
            raise ValueError("Неизвестное действие")
        if action == "generate":
            if not text.strip():
                raise ValueError("Введите текст для синтеза")
            if len(text.strip()) > settings.max_chars:
                raise ValueError(f"Текст превышает лимит {settings.max_chars} символов")
        with self._lock:
            if self._shutdown:
                raise RuntimeError("Контроллер завершил работу")
            if self._active is not None:
                raise RuntimeError("Другое действие уже выполняется")
            if action == "generate" and isinstance(settings, F5Settings) and generation is None:
                generation = F5Generation()
            attempt = Attempt(owner, action, settings, text, generation)
            self._active = attempt
            self._error = None
            self._status = {
                "load": "Загрузка",
                "generate": "Подготовка синтеза",
                "unload": "Выгрузка",
                "all": "Выгрузка",
            }[action]
            return attempt

    def execute(self, attempt: Attempt) -> Result | None:
        with self._lock:
            if self._active is not attempt or self._shutdown or self._running:
                return None
            self._running = True
        result: Result | None = None
        try:
            if attempt.action == "load":
                instance, _ = self._get_instance(attempt.settings, attempt)
                self._load_voice(instance, attempt)
            elif attempt.action == "generate":
                config = attempt.settings
                pipeline = isinstance(config, Settings) and config.pipeline
                target = self._normalize(attempt.text, config.normalize_text and not pipeline)
                normalized = target.normalized if isinstance(target, NormalizedText) else target
                self._check_cancelled(attempt)
                instance, setup_s = self._get_instance(config, attempt)
                reading = None if isinstance(instance.model, _Pipeline) else instance.model.prepare(target)
                effective = reading.text if reading is not None else normalized
                if len(effective.strip()) > config.max_chars:
                    raise _SetupError(f"После подготовки текст превышает лимит {config.max_chars} символов")
                voice, context, voice_setup = self._load_voice(instance, attempt)
                if voice_setup is not None:
                    setup_s = (setup_s or 0) + voice_setup
                reference_reading: Reading | str = ""
                if isinstance(config, F5Settings):
                    assert isinstance(instance.model, F5TTS)
                    transcript = (config.reference / "data.lab").read_text(encoding="utf-8")
                    reference_reading = instance.model.prepare(self._normalize(transcript, config.normalize_text))
                self._check_cancelled(attempt)
                with self._lock:
                    self._status = "Синтез"
                if config.device != instance.settings.device:
                    config = replace(config, device=instance.settings.device)
                chunks = []
                first_pcm_s = None
                segments: list[tuple[int, int]] = []
                source: list[bytes] = []
                segment_readings: list[Reading | None] = []
                if isinstance(instance.model, _Pipeline):
                    blocks = self._pipeline_blocks(
                        instance.model, attempt, voice, context, segments, source, segment_readings
                    )
                else:
                    assert reading is not None
                    blocks = instance.blocks(
                        reading,
                        config,
                        attempt.generation,
                        attempt._cancelled,
                        reference_reading,
                    )
                started = time.monotonic()
                with closing(blocks) as stream:
                    for chunk in stream:
                        if chunk:
                            if first_pcm_s is None:
                                first_pcm_s = time.monotonic() - started
                            chunks.append(chunk)
                        self._check_cancelled(attempt)
                synthesis_s = time.monotonic() - started
                self._check_cancelled(attempt)
                if first_pcm_s is None:
                    raise ValueError("Синтез не вернул аудио")
                pcm = b"".join(chunks)
                sample_rate = instance.model.sample_rate
                if voice is not None and not pipeline:
                    source.append(pcm)
                    converted = voice.convert(
                        pcm, sample_rate=sample_rate, context=context, cancelled=attempt._cancelled.is_set
                    )
                    pcm, sample_rate = converted.pcm, converted.sample_rate
                    first_pcm_s = synthesis_s = time.monotonic() - started
                result = Result(
                    text=attempt.text,
                    settings=config,
                    pcm=pcm,
                    first_pcm_s=first_pcm_s,
                    sample_rate=sample_rate,
                    synthesis_s=synthesis_s,
                    setup_s=setup_s,
                    english_loaded=instance.english_loaded,
                    warnings=instance.warnings,
                    generation=attempt.generation,
                    source_pcm=b"".join(source) if source else None,
                    segments=tuple(segments),
                    normalized_text=normalized if config.normalize_text and not pipeline else None,
                    reading=reading,
                    segment_readings=tuple(segment_readings),
                )
            elif attempt.action == "unload":
                self._unload(attempt.settings)
            else:
                self._unload_all()
        except Exception as exc:
            if not attempt._cancelled.is_set():
                with self._lock:
                    self._error = self._safe_error(attempt, exc)
                with suppress(Exception):
                    self._logger.error("tts_operation_failed", action=attempt.action, kind=type(exc).__name__)
        finally:
            self._refresh_vram()
            with self._lock:
                if attempt._cancelled.is_set():
                    result = None
                    self._error = None
                    self._status = "Отменено"
                elif self._error:
                    self._status = "Ошибка"
                else:
                    if result is not None:
                        self._retain(result)
                    self._status = "Готово" if self._instances else "Не загружено"
                self._active = None
                self._running = False
                self._idle.notify_all()
        return result

    def _pipeline_blocks(
        self,
        model: _Pipeline,
        attempt: Attempt,
        voice: RVCVoice | None,
        context: RVCContext | None,
        segments: list[tuple[int, int]],
        source: list[bytes],
        readings: list[Reading | None],
    ) -> Generator[bytes]:
        with self._lock:
            self._check_cancelled(attempt)
            stream = self._stream = model.pipe.stream()
        model.voice, model.context, model.source = voice, context, source
        try:
            offset = len(attempt.text) - len(attempt.text.lstrip())
            stream.push_text(attempt.text.strip())
            stream.end_input()
            for clip in stream:
                segments.append((offset + clip.start, offset + clip.end))
                readings.append(clip.reading)
                yield clip.pcm
        finally:
            stream.cancel()
            stream.wait_drained()
            model.voice, model.context, model.source = None, None, []
            with self._lock:
                self._stream = None

    def cancel(self, attempt: Attempt) -> None:
        with self._lock:
            if self._active is attempt:
                attempt._cancelled.set()
                if self._stream is not None:
                    self._stream.cancel()
                self._status = "Отмена…" if self._running else "Отменено"
                if not self._running:
                    self._active = None

    def request_shutdown(self) -> None:
        """Stop accepting work and cancel the worker before the server drains connections."""
        with self._lock:
            self._shutdown = True
            if self._active is not None:
                self._active._cancelled.set()
                if self._stream is not None:
                    self._stream.cancel()
                if not self._running:
                    self._active = None
            self._status = "Завершение"

    def shutdown(self) -> None:
        self.request_shutdown()
        with self._lock:
            while self._running:
                self._idle.wait()
        self._unload_all()

    def snapshot(self) -> Snapshot:
        with self._lock:
            return Snapshot(
                self._status,
                self._active is not None,
                self._error,
                tuple(instance.settings for instance in self._instances.values()),
                self._vram,
                tuple(self._history),
                self._pins["A"],
                self._pins["B"],
            )

    def _normalize(self, text: str, enabled: bool) -> str | NormalizedText:
        if not enabled:
            return text
        with self._preparation_lock:
            if self._normalizer is None:
                try:
                    self._normalizer = RussianNormalizer()
                except ImportError:
                    raise _SetupError("Для нормализации установите дополнение [normalize].") from None
            return self._normalizer.prepare(text)

    def _accent_for(self, profile: RussianPronunciation, f5: bool) -> RussianAccent | None:
        if profile.stress != "ruaccent" and not (f5 and profile.stress == "auto"):
            return None
        with self._preparation_lock:
            if self._accent is None:
                try:
                    self._accent = RussianAccent(self._data / "model/ruaccent/570b67d7dd5f76feeccaee992aada4b3cd7aac3a")
                except FileNotFoundError:
                    raise _SetupError("Не найдены локальные веса RUAccent Small; проверьте каталог модели.") from None
                except ImportError:
                    raise _SetupError("Для ударений установите GUI-дополнение accent.") from None
            return self._accent

    def prepare(
        self,
        text: str,
        *,
        normalize: bool,
        pronunciation: RussianPronunciation,
        backend: Literal["silero", "f5", "qwen"] = "silero",
    ) -> tuple[str, Reading]:
        """Preview without TTS weights or reference audio."""
        prepared = self._normalize(text, normalize)
        stage = Pronunciation(backend, pronunciation, accent=self._accent_for(pronunciation, backend == "f5"))
        return prepared.normalized if isinstance(prepared, NormalizedText) else prepared, stage.prepare(prepared)

    def pin(self, slot: Slot, stem: str) -> None:
        if slot not in ("A", "B"):
            raise ValueError("Слот должен быть A или B")
        with self._lock:
            if self._pins[slot] == stem:
                self._pins[slot] = None
            elif self._pins["B" if slot == "A" else "A"] == stem:
                raise ValueError("Запись уже закреплена в другом слоте")
            elif any(result.stem == stem for result in self._history):
                self._pins[slot] = stem
            else:
                raise ValueError("Запись не найдена в истории")

    def remove(self, stem: str) -> None:
        with self._lock:
            self._history[:] = [item for item in self._history if item.stem != stem]
            for slot in ("A", "B"):
                if self._pins[slot] == stem:
                    self._pins[slot] = None

    def clear(self) -> None:
        with self._lock:
            self._history.clear()
            self._pins = {"A": None, "B": None}

    def _get_instance(self, settings: Config, attempt: Attempt) -> tuple[_Instance, float | None]:
        if isinstance(settings, (QwenSettings, F5Settings)):
            if not settings.reference.resolve().is_relative_to(settings.reference.parent.resolve()):
                raise _SetupError("Референс должен находиться в reference/.")
        if isinstance(settings, QwenSettings):
            if not settings.model_path.is_dir():
                raise _SetupError("Укажите существующий каталог весов Qwen.")
            if not all((settings.reference / name).is_file() for name in ("data.wav", "data.lab")):
                raise _SetupError("Проверьте data.wav и data.lab в каталоге выбранного референса.")
        elif isinstance(settings, F5Settings):
            if not all(
                (
                    settings.checkpoint.is_file(),
                    settings.vocab.is_file(),
                    (settings.vocos / "config.yaml").is_file(),
                    (settings.vocos / "pytorch_model.bin").is_file(),
                )
            ):
                raise _SetupError("Проверьте локальные веса F5, vocab.txt и vocoder Vocos.")
            if not all((settings.reference / name).is_file() for name in ("data.wav", "data.lab")):
                raise _SetupError("Проверьте data.wav и data.lab в каталоге выбранного референса F5.")
        settings = self._resolve_settings(settings)
        with self._lock:
            cached = self._instances.get(settings)
            if cached is not None:
                self._instances.move_to_end(settings)
                return cached, None
            self._status = "Загрузка и прогрев" if settings.warmup else "Загрузка"
        self._check_cancelled(attempt)
        english_loaded = False
        warnings: tuple[str, ...] = ()
        load = settings
        if isinstance(settings, (QwenSettings, F5Settings)):
            # Qwen and F5 are mutually exclusive VRAM residents.
            for previous in self.snapshot().loaded:
                if isinstance(previous, (QwenSettings, F5Settings)):
                    self._unload(previous)
        else:
            if settings.pipeline:
                # Unlike whole-clip Silero, each pipeline binds voices and owns a worker.
                for previous in self.snapshot().loaded:
                    if isinstance(previous, Settings) and previous.pipeline:
                        self._unload(previous)
            english_loaded = settings.english_path is not None and settings.english_path.is_file()
            if not english_loaded:
                load = replace(settings, english_path=None)
                warnings = ("Английские веса не найдены; английские фрагменты недоступны.",)
        key = (settings.backend, settings.device, english_loaded)
        estimate = self._estimates.get(key, 0)
        started = time.monotonic()
        while True:
            self._check_cancelled(attempt)
            free_before = self._available(settings.device)
            if free_before is not None and free_before < estimate and self._evict_oldest(settings.device):
                continue
            try:
                model = self._construct(load)
                break
            except Exception as exc:
                if not self._memory_pressure(exc):
                    raise
                if not self._evict_oldest(settings.device):
                    raise RuntimeError("Недостаточно памяти для загрузки модели") from None
                self._check_cancelled(attempt)
        setup_s = time.monotonic() - started
        free_after = self._available(settings.device)
        if free_before is not None and free_after is not None:
            self._estimates[key] = max(0, free_before - free_after)
        instance = _Instance(settings, model, english_loaded, warnings)
        with self._lock:
            cancelled = self._shutdown or attempt._cancelled.is_set()
            if not cancelled:
                self._instances[settings] = instance
        if cancelled:
            model.close()
            raise RuntimeError("Операция отменена")
        return instance, setup_s

    @staticmethod
    def _resolve_settings(settings: Config) -> Config:
        # Pipeline voices are fixed at construction; RVC profiles are request-local.
        device = settings.device
        if device == "cuda":
            import torch

            if not torch.cuda.is_available():
                raise _SetupError("CUDA недоступна. Проверьте драйвер NVIDIA или выберите Silero на CPU.")
            device = f"cuda:{torch.cuda.current_device()}"
        if isinstance(settings, (QwenSettings, F5Settings)):
            return replace(settings, device=device, normalize_text=False)
        return replace(
            settings,
            device=device,
            ru_voice=settings.ru_voice if settings.pipeline else "xenia",
            en_voice=settings.en_voice if settings.pipeline else "en_0",
            normalize_text=settings.pipeline,
            rvc_voice=None,
            rvc_pitch=0,
            rvc_index_rate=0.0,
            rvc_protect=0.5,
            rvc_rms_mix_rate=1.0,
            rvc_context=True,
            rvc_precision=Precision.AMP_FP16,
        )

    def _construct(self, settings: Config) -> SileroTTS | QwenTTS | F5TTS | _Pipeline:
        if isinstance(settings, QwenSettings):
            return QwenTTS(
                settings.model_path,
                reference_audio=settings.reference / "data.wav",
                reference_text=settings.reference / "data.lab",
                warmup=settings.warmup,
                max_chars=settings.max_chars,
                chunk_size=settings.chunk_size,
                non_streaming_mode=settings.non_streaming_mode,
                pronunciation=settings.pronunciation,
                logger=self._logger,
            )
        if isinstance(settings, F5Settings):
            return F5TTS(
                settings.checkpoint,
                settings.vocab,
                settings.vocos,
                device=settings.device,
                pronunciation=settings.pronunciation,
                accent=self._accent_for(settings.pronunciation, True),
                logger=self._logger,
            )
        if settings.backend != "Silero":
            raise ValueError(f"Неизвестный движок: {settings.backend}")
        accent = self._accent_for(settings.pronunciation, False)
        if settings.pipeline:
            return _Pipeline(settings, accent)
        return SileroTTS(
            settings.ru_path,
            english_path=settings.english_path,
            device=settings.device,
            warmup=settings.warmup,
            max_chars=settings.max_chars,
            pronunciation=settings.pronunciation,
            accent=accent,
            logger=self._logger,
        )

    def _available(self, device: str) -> int | None:
        if device == "cpu":
            with suppress(OSError):
                with Path("/proc/meminfo").open() as info:
                    for line in info:
                        if line.startswith("MemAvailable:"):
                            return int(line.split()[1]) * 1024
            return None
        memory = self._gpu_memory(device)
        return memory[0] if memory else None

    def _unload(self, settings: Config) -> None:
        settings = self._resolve_settings(settings)
        with self._lock:
            instance = self._instances.pop(settings, None)
        if instance is not None:
            instance.model.close()

    def _unload_all(self) -> None:
        if self._rvc_engine is not None:
            self._rvc_engine.close()
            self._rvc_engine = self._rvc_voice = None
        with self._preparation_lock:
            self._accent = None
            self._normalizer = None
        with self._lock:
            instances = tuple(self._instances.values())
            self._instances.clear()
        for instance in instances:
            instance.model.close()

    def _load_voice(
        self, instance: _Instance, attempt: Attempt
    ) -> tuple[RVCVoice | None, RVCContext | None, float | None]:
        config = attempt.settings
        if not isinstance(config, Settings) or config.rvc_voice is None:
            return None, None, None
        key = (config.rvc_voice, config.rvc_pitch, config.rvc_index_rate, config.rvc_protect, config.rvc_rms_mix_rate)
        started = time.monotonic()
        voice = self._rvc_voice
        loaded = voice is None or self._voice_key != key
        if loaded:
            voice = self._create_voice(config, attempt)
            self._voice_key = key
        assert voice is not None
        if not loaded and voice.precision is not config.rvc_precision:
            voice.precision = config.rvc_precision
        if config.rvc_context and instance.context_voice != config.ru_voice:
            self._check_cancelled(attempt)
            model = instance.model
            assert isinstance(model, (_Pipeline, SileroTTS))
            pcm = model.context_pcm() if isinstance(model, _Pipeline) else model._context_pcm(config.ru_voice)
            instance.context = voice.prepare_context(pcm, sample_rate=model.sample_rate)
            instance.context_voice = config.ru_voice
            loaded = True
        return voice, instance.context if config.rvc_context else None, time.monotonic() - started if loaded else None

    def _create_voice(self, config: Settings, attempt: Attempt) -> RVCVoice:
        assert config.rvc_voice is not None
        self._check_cancelled(attempt)
        if self._rvc_engine is None:
            self._rvc_engine = RVC(self._data / "model/rvc", logger=self._logger)
        if self._rvc_voice is not None:
            self._rvc_voice.close()
            self._rvc_voice = None
        self._check_cancelled(attempt)
        self._rvc_voice = self._rvc_engine.create(
            config.rvc_voice,
            pitch=config.rvc_pitch,
            index_rate=config.rvc_index_rate,
            protect=config.rvc_protect,
            rms_mix_rate=config.rvc_rms_mix_rate,
            precision=config.rvc_precision,
        )
        return self._rvc_voice

    def _evict_oldest(self, device: str) -> bool:
        with self._lock:
            oldest = next((s for s in self._instances if s.device == device), None)
            if oldest is None:
                return False
            instance = self._instances.pop(oldest)
        instance.model.close()
        with suppress(Exception):
            self._logger.warning("tts_model_evicted", device=device)
        return True

    @staticmethod
    def _memory_pressure(exc: Exception) -> bool:
        message = str(exc).casefold()
        return isinstance(exc, MemoryError) or "out of memory" in message or "не хватает памяти" in message

    @staticmethod
    def _check_cancelled(attempt: Attempt) -> None:
        if attempt._cancelled.is_set():
            raise RuntimeError("Операция отменена")

    def _retain(self, result: Result) -> None:
        self._history.insert(0, result)
        if len(self._history) > _HISTORY_LIMIT:
            # At most two of twelve entries are pinned.
            oldest = next(item for item in reversed(self._history) if item.stem not in self._pins.values())
            self._history.remove(oldest)

    @staticmethod
    def _gpu_memory(device: str) -> tuple[int, int] | None:
        if device == "cpu":
            return None
        try:
            import torch

            if not torch.cuda.is_available():
                return None
            free, total = torch.cuda.mem_get_info(torch.device(device))
            return int(free), int(total)
        except Exception:
            return None

    def _refresh_vram(self) -> None:
        with self._lock:
            devices = tuple(instance.settings.device for instance in self._instances.values())
        device = next((item for item in devices if item.startswith("cuda")), "cuda")
        memory = self._gpu_memory(device)
        value = (
            "Недоступна" if memory is None else f"{(memory[1] - memory[0]) / 2**30:.1f} / {memory[1] / 2**30:.1f} ГиБ"
        )
        with self._lock:
            self._vram = f"VRAM · {device} · {value}"

    @classmethod
    def _safe_error(cls, attempt: Attempt, exc: Exception) -> str:
        if cls._memory_pressure(exc):
            return "Недостаточно памяти для загрузки модели"
        if isinstance(exc, _SetupError):
            return str(exc)
        if isinstance(attempt.settings, Settings) and attempt.settings.rvc_voice is not None:
            if isinstance(exc, ImportError):
                return "Для RVC проверьте установку CUDA-зависимостей и локальные файлы модели."
            if isinstance(exc, FileNotFoundError):
                if exc.args and Path(str(exc.args[0])).name == "model.index":
                    return "У этого голоса нет model.index. Установите влияние индекса в 0."
                return "Проверьте локальные файлы RVC в model/rvc/."
        if isinstance(attempt.settings, F5Settings):
            if isinstance(exc, ImportError):
                return "Для F5 установите дополнение [f5]."
            if isinstance(exc, ValueError) and "30 seconds" in str(exc):
                return "Сократите текст или увеличьте скорость F5: лимит 30 с вместе с референсом."
            if isinstance(exc, (OSError, ValueError)) or "SoundFile" in type(exc).__name__:
                return "Проверьте веса F5, Vocos, моно data.wav до 12 с и непустой data.lab (UTF-8)."
        if isinstance(attempt.settings, QwenSettings):
            if isinstance(exc, ImportError):
                return "Не удалось импортировать зависимости Qwen. Проверьте установку дополнения [qwen] и SoX."
            if "duration limit" in str(exc) or "generation context" in str(exc):
                return "Сократите текст или референс: превышен контекст Qwen или лимит 60 с."
            if isinstance(exc, (OSError, ValueError)) or "SoundFile" in type(exc).__name__:
                return "Проверьте веса Qwen, моно data.wav до 30 с и data.lab (UTF-8, 1–600 знаков)."
        if isinstance(exc, FileNotFoundError):
            return "Файл модели не найден. Проверьте путь к весам."
        if "SHA-256" in str(exc):
            return "Контрольная сумма SHA-256 весов не совпадает."
        if "cuda" in str(exc).casefold():
            return "Проверьте доступность CUDA и номер устройства."
        if isinstance(exc, ValueError):
            return "Проверьте текст и параметры модели"
        if isinstance(exc, RuntimeError) and attempt._cancelled.is_set():
            return "Операция отменена"
        return {
            "load": "Не удалось загрузить модель",
            "generate": "Не удалось синтезировать текст",
            "unload": "Не удалось выгрузить модель",
            "all": "Не удалось выгрузить модели",
        }[attempt.action]
