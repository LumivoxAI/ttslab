import math
import tomllib
from pathlib import Path

from lumivox_ttslab import PronunciationRule, RussianPronunciation
from lumivox_ttslab.rvc import Precision
from lumivox_ttslab.pronunciation import Stress

from .results import F5_MODELS, DEFAULT_F5_MODEL, Settings, F5Settings, QwenSettings, QwenVoiceDesignSettings


def pronunciation_rules(value: str) -> tuple[PronunciationRule, ...]:
    rules = []
    for number, line in enumerate(value.splitlines(), 1):
        if not line.strip():
            continue
        if "=>" not in line:
            raise ValueError(f"Правило {number}: формат шаблон=>замена")
        pattern, replacement = (part.strip() for part in line.split("=>", 1))
        regex = pattern.startswith("re:")
        if regex:
            pattern = pattern[3:]
        if not pattern or not replacement:
            raise ValueError(f"Правило {number}: шаблон и замена не должны быть пустыми")
        rules.append(PronunciationRule(pattern, replacement, regex))
    return tuple(rules)


DEFAULT_REFERENCE = "yuliya_gorokhova_v2_short"
QWEN_MODEL = "model/qwen3-tts/qwen3-tts-12hz-1.7b-ru-stress-cf/c16b3af3db3095120efc1ebb73f6522442bcb3b1"
F5_VOCOS = "model/vocos/vocos-mel-24khz"
QWEN_VOICE_DESIGN_MODEL = "model/qwen3-tts/Qwen3-TTS-12Hz-1.7B-VoiceDesign/5ecdb67327fd37bb2e042aab12ff7391903235d3"


def qwen_settings(
    root: Path,
    model: str,
    reference: str,
    frames: int,
    full: bool,
    warmup: bool,
    limit: float | None,
    *,
    normalize_text: bool = False,
) -> QwenSettings:
    if not model.strip():
        raise ValueError("Укажите каталог весов Qwen")
    if not reference or Path(reference).name != reference or reference == "..":
        raise ValueError("Выберите каталог референса в reference/")
    if limit is None or not 1 <= limit <= 600 or int(limit) != limit:
        raise ValueError("Лимит Qwen — целое число от 1 до 600")
    return QwenSettings(
        root / model.strip(),
        root / "reference" / reference,
        frames,
        True if full else None,
        warmup,
        int(limit),
        normalize_text=normalize_text,
    )


def qwen_voice_design_settings(root: Path, instruct: str, device: str, max_chars: int) -> QwenVoiceDesignSettings:
    return QwenVoiceDesignSettings(root / QWEN_VOICE_DESIGN_MODEL, instruct, device=device, max_chars=max_chars)


def f5_settings(
    root: Path,
    reference: str,
    device: str,
    seed: float | None,
    speed: float | None,
    steps: float | None,
    limit: float | None,
    *,
    normalize_text: bool = True,
    stress: Stress = "ruaccent",
    rules: bool = True,
    domain: tuple[PronunciationRule, ...] = (),
    user: tuple[PronunciationRule, ...] = (),
    model: str = DEFAULT_F5_MODEL,
) -> F5Settings:
    if not reference or Path(reference).name != reference or reference == "..":
        raise ValueError("Выберите каталог референса в reference/")
    if model not in F5_MODELS:
        raise ValueError("Выберите модель F5")
    if seed is None or speed is None or steps is None or limit is None:
        raise ValueError("Заполните числовые параметры F5")
    if not all(math.isfinite(value) for value in (seed, speed, steps, limit)):
        raise ValueError("Укажите конечные числовые параметры F5")
    if int(seed) != seed or not 0 <= seed <= 2_147_483_647:
        raise ValueError("Seed F5 — целое число от 0 до 2147483647")
    if not 0.3 <= speed <= 2:
        raise ValueError("Скорость F5 — от 0.3 до 2")
    if int(steps) != steps or not 4 <= steps <= 64:
        raise ValueError("Шаги F5 — целое число от 4 до 64")
    if int(limit) != limit or not 1 <= limit <= 600:
        raise ValueError("Лимит F5 — целое число от 1 до 600")
    checkpoint = root / F5_MODELS[model]
    return F5Settings(
        checkpoint,
        checkpoint.with_name("vocab.txt"),
        root / F5_VOCOS,
        root / "reference" / reference,
        device,
        False,
        int(limit),
        normalize_text,
        pronunciation=RussianPronunciation.f5().set(stress=stress, rules=rules, domain=domain, user=user),
        model=model,
    )


def load_phrases(path: Path = Path(__file__).with_name("phrases.toml")) -> dict[str, str]:
    with path.open("rb") as file:
        doc = tomllib.load(file)
    rows = doc.get("phrases")
    if set(doc) != {"phrases"} or not isinstance(rows, list) or not rows:
        raise ValueError("Ожидается список [[phrases]]")
    phrases: dict[str, str] = {}
    for i, row in enumerate(rows, 1):
        if (
            not isinstance(row, dict)
            or set(row) != {"name", "text"}
            or not all(isinstance(s, str) and s.strip() for s in row.values())
            or row["name"].strip() in phrases
        ):
            raise ValueError(f"Фраза {i}: нужны уникальное имя и непустой текст")
        phrases[row["name"].strip()] = row["text"]
    return phrases


def settings(
    root: Path,
    ru: str,
    en: str,
    device: str,
    warmup: bool,
    limit: float | None,
    *,
    ru_voice: str = "xenia",
    en_voice: str = "en_0",
    normalize_text: bool = False,
    rvc_voice: str | None = None,
    rvc_pitch: float | None = 0,
    rvc_index_rate: float | None = 0.0,
    rvc_protect: float | None = 0.5,
    rvc_precision: Precision = Precision.AMP_FP16,
    stress: Stress = "auto",
    rules: bool = True,
    domain: tuple[PronunciationRule, ...] = (),
    user: tuple[PronunciationRule, ...] = (),
) -> Settings:
    if not all(isinstance(s, str) for s in (ru, en, device)) or not isinstance(warmup, bool):
        raise ValueError("Проверьте параметры загрузки")
    if not ru.strip():
        raise ValueError("Укажите путь к русской модели")
    if type(limit) not in (int, float) or limit is None or not 1 <= limit <= 10000 or limit != int(limit):
        raise ValueError("Лимит должен быть целым числом от 1 до 10 000")
    if not rvc_voice:
        rvc_pitch, rvc_index_rate, rvc_protect = 0, 0.0, 0.5
    if rvc_pitch is None or isinstance(rvc_pitch, bool) or not -24 <= rvc_pitch <= 24 or int(rvc_pitch) != rvc_pitch:
        raise ValueError("Сдвиг тона должен быть целым числом от −24 до 24")
    if rvc_index_rate is None or rvc_protect is None:
        raise ValueError("Заполните все параметры RVC")
    return Settings(
        root / ru.strip(),
        root / en.strip() if en.strip() else None,
        device.strip(),
        warmup,
        int(limit),
        ru_voice=ru_voice,
        en_voice=en_voice,
        normalize_text=normalize_text,
        pronunciation=RussianPronunciation.silero().set(
            stress=stress,
            rules=rules,
            domain=domain,
            user=user,
        ),
        rvc_voice=rvc_voice,
        rvc_pitch=int(rvc_pitch),
        rvc_index_rate=rvc_index_rate,
        rvc_protect=rvc_protect,
        rvc_precision=rvc_precision,
    )
