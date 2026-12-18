import os
from pathlib import Path

import pytest

from lumivox_ttslab.accent import RussianAccent
from lumivox_ttslab.normalization import RussianNormalizer

pytest.importorskip("normnorm")


@pytest.mark.parametrize(
    ("text", "reading"),
    [
        ("д+уше", "д+уше"),
        ("На двери висит зам+ок. Таймер на 2 мин.", "На двери висит зам+ок. Таймер на две минуты."),
        ("з+амок и зам+ок. +5 °C", "з+амок и зам+ок. плюс пять градусов Цельсия"),
        ("+5 °C", "плюс пять градусов Цельсия"),
        ("2 + 2", "два плюс два"),
        ("C++", "C++"),
        ("Таймер на 22 минуты.", "Таймер на двадцать две минуты."),
        ("-12…-9 °C", "минус двенадцать… минус девять градусов Цельсия"),
        ("-12...-9 °C", "минус двенадцать... минус девять градусов Цельсия"),
        ("  В д+уше 2 окна.\n", "  В д+уше два окна.\n"),
    ],
)
def test_reading_preserves_original(text: str, reading: str) -> None:
    prepared = RussianNormalizer().prepare(text)
    assert prepared.original == text
    assert prepared.normalized == reading


@pytest.mark.model
def test_normalize_then_accent() -> None:
    root = Path(os.environ.get("TTSLAB_DATA", Path(__file__).resolve().parents[2] / "data"))
    accent = RussianAccent(root / "model/ruaccent/570b67d7dd5f76feeccaee992aada4b3cd7aac3a")
    normalizer = RussianNormalizer()
    text = "Все готово, все гости пришли."
    result = normalizer.prepare(text)
    assert result.normalized == text
    assert accent.prepare(result).marked == "Вс+ё гот+ово, вс+е г+ости пришл+и."
    text = "В д+уше +5 °C, 2 + 2, C++."
    prepared = accent.prepare(normalizer.prepare(text))
    assert prepared.original == text
    assert prepared.marked == "В д+уше плюс пять гр+адусов Ц+ельсия, два плюс два, C++."
    assert accent.prepare(normalizer.prepare("В ду́ше 5 минут.")).marked == "В д+уше пять мин+ут."
    assert accent.prepare(normalizer.prepare("На двери висит зам+ок.")).marked == "На двер+и вис+ит зам+ок."
