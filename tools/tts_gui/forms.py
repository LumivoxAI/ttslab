import tomllib
from pathlib import Path

from .results import Settings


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
) -> Settings:
    if not all(isinstance(s, str) for s in (ru, en, device)) or not isinstance(warmup, bool):
        raise ValueError("Проверьте параметры загрузки")
    if not ru.strip():
        raise ValueError("Укажите путь к русской модели")
    if type(limit) not in (int, float) or limit is None or not 1 <= limit <= 10000 or limit != int(limit):
        raise ValueError("Лимит должен быть целым числом от 1 до 10 000")
    return Settings(
        root / ru.strip(),
        root / en.strip() if en.strip() else None,
        device.strip(),
        warmup,
        int(limit),
        ru_voice=ru_voice,
        en_voice=en_voice,
    )
