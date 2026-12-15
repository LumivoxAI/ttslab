import sys
import subprocess
from pathlib import Path

import pytest

from tools.tts_gui.forms import settings, load_phrases


def test_help_without_site_packages() -> None:
    process = subprocess.run(
        [sys.executable, "-S", "-m", "tools.tts_gui", "--help"], capture_output=True, text=True, check=True
    )
    assert "--data" in process.stdout and "--port" in process.stdout


def test_examples_keep_original_text(tmp_path: Path) -> None:
    assert "00742" in load_phrases().values()
    path = tmp_path / "phrases.toml"
    row = '[[phrases]]\nname="Один"\ntext="  Вопрос?\\nYes! "\n'
    path.write_text(row)
    assert load_phrases(path) == {"Один": "  Вопрос?\nYes! "}
    for invalid in (row + row, "phrases=[]", row.replace('"Один"', "1"), row + "extra=true"):
        path.write_text(invalid)
        with pytest.raises(ValueError):
            load_phrases(path)


def test_draft_limits_and_paths(tmp_path: Path) -> None:
    config = settings(tmp_path, "ru.pt", "", "cuda:1", False, 600.0)
    assert config.ru_path == tmp_path / "ru.pt" and config.english_path is None
    for limit in (None, 0, 1.9, float("nan"), float("inf"), True, 10001):
        with pytest.raises(ValueError):
            settings(tmp_path, "ru.pt", "", "cpu", True, limit)
    with pytest.raises(ValueError):
        settings(tmp_path, "ru.pt", "", "cuda:-1", False, 1)
