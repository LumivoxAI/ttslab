import sys
import subprocess
from pathlib import Path

import pytest

from tools.tts_gui.forms import (
    QWEN_VOICE_DESIGN_MODEL,
    settings,
    f5_settings,
    load_phrases,
    pronunciation_rules,
    qwen_voice_design_settings,
)


def test_help_without_site_packages() -> None:
    process = subprocess.run(
        [sys.executable, "-S", "-m", "tools.tts_gui", "--help"], capture_output=True, text=True, check=True
    )
    assert "--data" in process.stdout and "--port" in process.stdout


def test_f5_settings_defaults_and_limits(tmp_path: Path) -> None:
    config = f5_settings(tmp_path, "voice", "cuda:0", 42, 1.0, 16, 600)
    assert config.checkpoint == tmp_path / "model/f5/sft_256k/espeech_tts_256k.pt"
    assert config.vocab == tmp_path / "model/f5/sft_256k/vocab.txt"
    assert config.model == "SFT-256K"
    rl = f5_settings(tmp_path, "voice", "cuda:0", 42, 1.0, 16, 600, model="RL-V2")
    assert (rl.checkpoint, rl.vocab, rl.model) == (
        tmp_path / "model/f5/rl_v2/espeech_tts_podcaster.pt",
        tmp_path / "model/f5/rl_v2/vocab.txt",
        "RL-V2",
    )
    assert config.normalize_text
    assert config.pronunciation.stress == "ruaccent" and config.pronunciation.rules
    for values in (
        (-1, 1.0, 16, 600),
        (2_147_483_648, 1.0, 16, 600),
        (42, 0.2, 32, 600),
        (42, 1.0, 3, 600),
        (42, 1.0, 65, 600),
        (42, 1.0, 32, 601),
        (float("nan"), 1.0, 32, 600),
        (42, float("inf"), 32, 600),
    ):
        with pytest.raises(ValueError):
            f5_settings(tmp_path, "voice", "cuda", *values)
    with pytest.raises(ValueError):
        f5_settings(tmp_path, "../voice", "cuda", 42, 1.0, 32, 600)


def test_voice_design_form_is_reference_free_and_validates_instruction(tmp_path: Path) -> None:
    config = qwen_voice_design_settings(tmp_path, "A warm woman speaking clearly.", "cuda:0", 300)
    assert config.model_path == tmp_path / QWEN_VOICE_DESIGN_MODEL
    assert config.instruct == "A warm woman speaking clearly."
    assert config.max_chars == 300 and config.device == "cuda:0"
    assert not hasattr(config, "reference")
    for instruction, device, limit in (
        ("", "cuda", 600),
        ("voice", "cuda:-1", 600),
        ("voice", "cpu", 600),
        ("voice", "cuda", True),
        ("voice", "cuda", 601),
    ):
        with pytest.raises((TypeError, ValueError)):
            qwen_voice_design_settings(tmp_path, instruction, device, limit)


def test_pronunciation_rules_form_preserves_literal_and_regex_rules() -> None:
    rules = pronunciation_rules("слово => сл+ово\nre:(два) слова => \\g<1> слова")
    assert [(rule.pattern, rule.replacement, rule.regex) for rule in rules] == [
        ("слово", "сл+ово", False),
        ("(два) слова", "\\g<1> слова", True),
    ]
    for value in ("сломано", " => замена", "слово => "):
        with pytest.raises(ValueError):
            pronunciation_rules(value)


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
    assert config.pronunciation.stress == "auto" and config.pronunciation.rules
    for limit in (None, 0, 1.9, float("nan"), float("inf"), True, 10001):
        with pytest.raises(ValueError):
            settings(tmp_path, "ru.pt", "", "cpu", True, limit)
    with pytest.raises(ValueError):
        settings(tmp_path, "ru.pt", "", "cuda:-1", False, 1)
