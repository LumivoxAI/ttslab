"""Immutable synthesis snapshots and export/comparison helpers for the GUI."""

from __future__ import annotations

import re
import time
import uuid
import tempfile
from typing import Any
from pathlib import Path
from dataclasses import field, asdict, dataclass
from importlib.metadata import version

import tomli_w

from lumivox_ttslab import (
    Reading,
    NormalizationResult,
    RussianPronunciation,
    write_wav,
    measure_loudness,
    normalize_loudness,
)
from lumivox_ttslab.f5 import F5Generation
from lumivox_ttslab.rvc import Precision
from lumivox_ttslab.fish import MAX_TOKENS, FishGeneration
from lumivox_ttslab.qwen import QwenGeneration
from lumivox_ttslab.silero import EN_VOICES, RU_VOICES

_VERSION = version("lumivox-ttslab")

DEFAULT_F5_MODEL = "SFT-256K"
F5_MODELS = {
    DEFAULT_F5_MODEL: "model/f5/sft_256k/espeech_tts_256k.pt",
    "RL-V2": "model/f5/rl_v2/espeech_tts_podcaster.pt",
}


@dataclass(frozen=True, slots=True)
class Settings:
    """Validated, immutable configuration captured for one synthesis request."""

    ru_path: Path
    english_path: Path | None = None
    device: str = "cpu"
    warmup: bool = True
    max_chars: int = 600
    backend: str = "Silero"
    ru_voice: str = "xenia"
    en_voice: str = "en_0"
    normalize_text: bool = False
    rvc_voice: str | None = None
    rvc_pitch: int = 0
    rvc_index_rate: float = 0.0
    rvc_protect: float = 0.5
    rvc_precision: Precision = Precision.AMP_FP16
    pronunciation: RussianPronunciation = field(default_factory=RussianPronunciation.silero)

    def __post_init__(self) -> None:
        if self.ru_voice not in RU_VOICES or self.en_voice not in EN_VOICES:
            raise ValueError("Выберите голос из списка для каждого языка")
        if not isinstance(self.ru_path, Path):
            raise TypeError("ru_path must be a Path")
        if self.english_path is not None and not isinstance(self.english_path, Path):
            raise TypeError("english_path must be a Path or None")
        if not re.fullmatch(r"cpu|cuda(?::[0-9]+)?", self.device):
            raise ValueError("Устройство (device): cpu, cuda или cuda:N")
        if not isinstance(self.warmup, bool):
            raise TypeError("warmup must be a bool")
        if not isinstance(self.normalize_text, bool):
            raise TypeError("text preparation switches must be bools")
        if not isinstance(self.pronunciation, RussianPronunciation):
            raise TypeError("pronunciation must be RussianPronunciation")
        if not isinstance(self.rvc_precision, Precision):
            raise ValueError("Выберите точность вычислений RVC")
        if self.rvc_voice is not None and (not isinstance(self.rvc_voice, str) or not self.rvc_voice.strip()):
            raise ValueError("rvc_voice must be a non-empty voice id or None")
        if self.rvc_voice is not None and (self.device == "cpu" or self.ru_voice != "xenia"):
            raise ValueError("RVC требует CUDA и русский голос Xenia")
        if type(self.rvc_pitch) is not int or not -24 <= self.rvc_pitch <= 24:
            raise ValueError("Сдвиг тона должен быть целым числом от −24 до 24")
        for name, value, maximum in (
            ("Влияние индекса", self.rvc_index_rate, 1),
            ("Защита согласных", self.rvc_protect, 0.5),
        ):
            if type(value) not in (int, float) or not 0 <= value <= maximum:
                raise ValueError(f"{name}: укажите число от 0 до {maximum}")
        if isinstance(self.max_chars, bool) or not isinstance(self.max_chars, int) or self.max_chars < 1:
            raise ValueError("max_chars must be a positive integer")
        if not isinstance(self.backend, str) or not self.backend.strip():
            raise ValueError("backend must be a non-empty string")


@dataclass(frozen=True, slots=True)
class QwenSettings:
    model_path: Path
    reference: Path
    chunk_size: int = 4
    non_streaming_mode: bool | None = None
    warmup: bool = True
    max_chars: int = 600
    device: str = "cuda"
    normalize_text: bool = False
    pronunciation: RussianPronunciation = field(default_factory=RussianPronunciation.qwen)
    backend = "Qwen"

    def __post_init__(self) -> None:
        if self.chunk_size not in (2, 4, 8):
            raise ValueError("Выберите блок из 2, 4 или 8 кадров")
        if not 1 <= self.max_chars <= 600:
            raise ValueError("Лимит Qwen — от 1 до 600 знаков")
        if not isinstance(self.normalize_text, bool):
            raise TypeError("normalize_text must be a bool")
        if self.pronunciation != RussianPronunciation.qwen():
            raise ValueError("Qwen uses automatic pronunciation without external rules")

    @property
    def conditioning(self) -> str:
        return "full-text" if self.non_streaming_mode else "stepwise"


@dataclass(frozen=True, slots=True)
class QwenVoiceDesignSettings:
    model_path: Path
    instruct: str
    device: str = "cuda"
    max_chars: int = 600
    normalize_text: bool = False
    backend = "qwen-voice-design"

    def __post_init__(self) -> None:
        if not isinstance(self.model_path, Path):
            raise TypeError("model_path must be a Path")
        if not isinstance(self.instruct, str) or not self.instruct.strip():
            raise ValueError("Добавьте инструкцию для голоса")
        if not re.fullmatch(r"cuda(?::[0-9]+)?", self.device):
            raise ValueError("Устройство VoiceDesign: cuda или cuda:N")
        if isinstance(self.max_chars, bool) or not isinstance(self.max_chars, int) or not 1 <= self.max_chars <= 600:
            raise ValueError("Лимит VoiceDesign — от 1 до 600 знаков")
        if not isinstance(self.normalize_text, bool):
            raise TypeError("normalize_text must be a bool")


@dataclass(frozen=True, slots=True)
class F5Settings:
    checkpoint: Path
    vocab: Path
    vocos: Path
    reference: Path
    device: str = "cuda"
    warmup: bool = False
    max_chars: int = 600
    normalize_text: bool = True
    model: str = DEFAULT_F5_MODEL
    pronunciation: RussianPronunciation = field(default_factory=RussianPronunciation.f5)
    backend = "F5"

    def __post_init__(self) -> None:
        if any(not isinstance(path, Path) for path in (self.checkpoint, self.vocab, self.vocos, self.reference)):
            raise TypeError("F5 paths must be Path instances")
        if not re.fullmatch(r"cuda(?::[0-9]+)?", self.device):
            raise ValueError("Устройство F5: cuda или cuda:N")
        if self.model not in F5_MODELS:
            raise ValueError("Выберите модель F5")
        if not isinstance(self.warmup, bool) or not isinstance(self.normalize_text, bool):
            raise TypeError("F5 switches must be bools")
        if not isinstance(self.pronunciation, RussianPronunciation):
            raise TypeError("pronunciation must be RussianPronunciation")
        if isinstance(self.max_chars, bool) or not isinstance(self.max_chars, int) or not 1 <= self.max_chars <= 600:
            raise ValueError("Лимит F5 — от 1 до 600 символов")


@dataclass(frozen=True, slots=True)
class FishSettings:
    model_path: Path
    device: str = "cuda"
    max_chars: int = 600
    normalize_text = False
    backend = "fish"

    def __post_init__(self) -> None:
        if not re.fullmatch(r"cuda(?::[0-9]+)?", self.device):
            raise ValueError("Устройство Fish Speech: cuda или cuda:N")
        if type(self.max_chars) is not int or not 1 <= self.max_chars <= 600:
            raise ValueError("Лимит Fish Speech — от 1 до 600 знаков")


type Config = Settings | QwenSettings | QwenVoiceDesignSettings | F5Settings | FishSettings
type Generation = QwenGeneration | F5Generation | FishGeneration


@dataclass(frozen=True, slots=True)
class Result:
    """An independent immutable record of a successful synthesis run."""

    text: str
    settings: Config
    pcm: bytes
    sample_rate: int
    synthesis_s: float
    first_pcm_s: float
    setup_s: float | None
    english_loaded: bool
    warnings: tuple[str, ...] = ()
    stem: str = field(default_factory=lambda: f"tts-{time.time_ns()}-{uuid.uuid4().hex[:8]}")
    generation: Generation | None = None
    normalized_text: str | None = None
    reading: Reading | None = field(default=None, repr=False)
    segment_readings: tuple[Reading | None, ...] = field(default=(), repr=False)
    segments: tuple[tuple[int, int], ...] = ()

    lufs: float | None = field(init=False)

    def __post_init__(self) -> None:
        if not self.pcm:
            raise ValueError("Empty recording")
        object.__setattr__(self, "lufs", measure_loudness(self.pcm, sample_rate=self.sample_rate))

    @property
    def duration_s(self) -> float:
        return len(self.pcm) / 2 / self.sample_rate

    @property
    def rtf(self) -> float:
        return self.synthesis_s / self.duration_s


def wav(result: Result, pcm: bytes | None = None) -> bytes:
    """Return mono S16LE WAV bytes using the public library writer."""
    if pcm is not None and not isinstance(pcm, bytes):
        raise TypeError("pcm must be bytes or None")
    # write_wav requires a path; use a named temporary file so all validation
    # and WAV framing remain owned by the public writer.
    with tempfile.NamedTemporaryFile() as named:
        write_wav(named.name, result.pcm if pcm is None else pcm, sample_rate=result.sample_rate)
        named.seek(0)
        return named.read()


def _reading_fields(reading: Reading | None) -> dict[str, object]:
    if reading is None:
        return {}
    return {"prepared": reading.text, "corrections": [list(pair) for pair in reading.corrections]}


def metadata(result: Result) -> bytes:
    """Serialize the exact immutable run snapshot as readable UTF-8 TOML."""
    level = result.lufs
    config = result.settings
    preparation = (
        {"normalize": False, "external_preparation": False}
        if isinstance(config, (QwenVoiceDesignSettings, FishSettings))
        else {
            "normalize": config.normalize_text,
            "stress": config.pronunciation.stress,
            "rules": config.pronunciation.rules,
            "domain_rules": len(config.pronunciation.domain),
            "user_rules": len(config.pronunciation.user),
            **({"normalized": result.normalized_text} if result.normalized_text is not None else {}),
            **_reading_fields(result.reading),
        }
    )
    document: dict[str, Any] = {
        "stem": result.stem,
        "text": result.text,
        "backend": result.settings.backend,
        "text_preparation": preparation,
        "ttslab_version": _VERSION,
        "first_pcm_s": result.first_pcm_s,
        "sample_rate": result.sample_rate,
        "channels": 1,
        "sample_format": "S16LE",
        "duration_s": result.duration_s,
        "synthesis_s": result.synthesis_s,
        "rtf": result.rtf,
        "settings": {
            "device": result.settings.device,
            "warmup": getattr(result.settings, "warmup", False),
            "max_chars": result.settings.max_chars,
        },
    }
    if isinstance(config, FishSettings):
        document["model"] = {"name": "Fish Speech 1.5", "model_path": str(config.model_path), "reference_free": True}
        document["settings"]["max_new_tokens"] = MAX_TOKENS
        if isinstance(result.generation, FishGeneration):
            document["generation"] = asdict(result.generation)
    elif isinstance(config, QwenVoiceDesignSettings):
        document["model"] = {"model_path": str(config.model_path), "language": "Russian"}
        document["settings"].update(model_path=str(config.model_path), instruct=config.instruct)
        if isinstance(result.generation, QwenGeneration):
            document["generation"] = {
                "seed": result.generation.seed,
                "temperature": result.generation.temperature,
                "top_k": result.generation.top_k,
                "top_p": result.generation.top_p,
                "do_sample": result.generation.do_sample,
                "repetition_penalty": result.generation.repetition_penalty,
            }
    elif isinstance(config, QwenSettings):
        document["model"] = {"reference": config.reference.name, "language": "Russian"}
        if isinstance(result.generation, QwenGeneration):
            document["generation"] = {
                "seed": result.generation.seed,
                "temperature": result.generation.temperature,
                "top_k": result.generation.top_k,
                "top_p": result.generation.top_p,
                "do_sample": result.generation.do_sample,
                "repetition_penalty": result.generation.repetition_penalty,
            }
        document["settings"].update(
            model_path=str(config.model_path), chunk_size=config.chunk_size, conditioning=config.conditioning
        )
    elif isinstance(config, F5Settings):
        document["model"] = {
            "name": config.model,
            "checkpoint": str(config.checkpoint),
            "vocab": str(config.vocab),
            "vocos": str(config.vocos),
            "reference": config.reference.name,
        }
        if isinstance(result.generation, F5Generation):
            document["generation"] = {
                "seed": result.generation.seed,
                "speed": result.generation.speed,
                "steps": result.generation.steps,
            }
    else:
        document["english_loaded"] = result.english_loaded
        if result.segments:
            document["segments"] = [
                {
                    "start": start,
                    "end": end,
                    **_reading_fields(result.segment_readings[i] if result.segment_readings else None),
                }
                for i, (start, end) in enumerate(result.segments)
            ]
        if config.rvc_voice:
            document["settings"].update(
                rvc_voice=config.rvc_voice,
                rvc_pitch=config.rvc_pitch,
                rvc_index_rate=config.rvc_index_rate,
                rvc_protect=config.rvc_protect,
                rvc_precision=config.rvc_precision.value,
            )
        document["settings"]["ru_path"] = str(config.ru_path)
        if config.english_path is not None:
            document["settings"]["english_path"] = str(config.english_path)
        document["model"] = {
            "ru": "v5_6_ru.pt",
            "ru_voice": config.ru_voice,
            "native_ru_stress_yo_homographs": config.pronunciation.stress == "auto",
        }
        if result.english_loaded:
            document["model"].update(en="v3_en.pt", en_voice=config.en_voice)
        else:
            document["settings"]["requested_en_voice"] = config.en_voice
    if not isinstance(config, (QwenVoiceDesignSettings, FishSettings)):
        document["settings"]["pronunciation"] = {
            "stress": config.pronunciation.stress,
            "rules": config.pronunciation.rules,
            "domain": [
                {"pattern": rule.pattern, "replacement": rule.replacement, "regex": rule.regex}
                for rule in config.pronunciation.domain
            ],
            "user": [
                {"pattern": rule.pattern, "replacement": rule.replacement, "regex": rule.regex}
                for rule in config.pronunciation.user
            ],
        }
    if level is not None:
        document["lufs"] = level
    if result.setup_s is not None:
        document["setup_s"] = result.setup_s
    if result.warnings:
        document["warnings"] = list(result.warnings)
    return tomli_w.dumps(document).encode("utf-8")


def match(results: tuple[Result, ...]) -> dict[str, NormalizationResult]:
    """Attenuate measurable clips to the quietest measured original level."""
    if not isinstance(results, tuple) or any(not isinstance(item, Result) for item in results):
        raise TypeError("results must be a tuple of Result instances")
    stems = [item.stem for item in results]
    if len(set(stems)) != len(stems):
        raise ValueError("result stems must be unique")
    target = min((item.lufs for item in results if item.lufs is not None), default=0.0)
    matched = {
        item.stem: normalize_loudness(item.pcm, sample_rate=item.sample_rate, target_lufs=target)
        if item.lufs is not None
        else NormalizationResult(item.pcm, None, None, 0.0)
        for item in results
    }
    # Only a binding sample ceiling warrants a second pass, not LUFS histogram rounding.
    lower = min(
        (
            r.output_lufs
            for r in matched.values()
            if r.output_lufs is not None and r.input_lufs is not None and r.gain_db < target - r.input_lufs
        ),
        default=target,
    )
    if lower < target:
        for item in results:
            output = matched[item.stem].output_lufs
            if output is not None and output > lower:
                matched[item.stem] = normalize_loudness(item.pcm, sample_rate=item.sample_rate, target_lufs=lower)
    return matched
