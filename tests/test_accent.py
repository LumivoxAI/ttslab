import os
from array import array
from pathlib import Path

import pytest

from lumivox_ttslab.accent import RussianAccent
from lumivox_ttslab.silero import SileroTTS

MODELS = Path(os.environ.get("TTSLAB_DATA", Path(__file__).resolve().parents[2] / "data")) / "model"
WEIGHTS = MODELS / "ruaccent/570b67d7dd5f76feeccaee992aada4b3cd7aac3a"


def test_invalid_setup_is_local(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="threads"):
        RussianAccent(tmp_path, threads=0)
    with pytest.raises(FileNotFoundError):
        RussianAccent(tmp_path)


@pytest.mark.model
def test_context_and_manual_overrides() -> None:
    accent = RussianAccent(WEIGHTS)
    assert "д+уше" in accent.prepare("Пока я в душе, выключи чайник.").marked
    assert "душ+е" in accent.prepare("У меня в душе спокойно.").marked
    text = "  Все готово!\nНа двери  висит «за́мок»… з+амок!  "
    prepared = accent.prepare(text)
    assert prepared.original == text
    assert prepared.marked == "  Вс+ё гот+ово!\nНа двер+и  вис+ит «з+амок»… з+амок!  "
    assert accent.prepare(" \n").marked == " \n"


@pytest.mark.model
def test_prepared_silero_contrast() -> None:
    accent = RussianAccent(WEIGHTS)
    with SileroTTS(MODELS / "silero-tts/v5_6_ru.pt", warmup=False) as tts:
        castle = accent.prepare("Вот з+амок.")
        lock = accent.prepare("Вот зам+ок.")
        assert castle.marked != lock.marked
        a = next(tts.synthesize(castle))
        b = next(tts.synthesize(lock))
        assert max(array("h", a)) > 500 and max(array("h", b)) > 500
        assert a != b
