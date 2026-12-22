from typing import Any
from pathlib import Path
from itertools import batched
from unittest.mock import Mock

import numpy as np
import pytest

from lumivox_ttslab import qwen


@pytest.fixture
def engine(monkeypatch: pytest.MonkeyPatch) -> Mock:
    model = Mock()
    model.model.config.talker_config.max_position_embeddings = 32768
    model.processor.tokenizer.encode.side_effect = lambda text: list(text)
    monkeypatch.setattr(qwen, "_load_design", lambda path: model)
    monkeypatch.setattr(qwen, "_cuda_rng", Mock())
    return model


def test_order_broadcast_and_partial_batch(engine: Mock, tmp_path: Path) -> None:
    def render(*, text: list[str], instruct: list[str], **kwargs: Any) -> tuple[list[Any], int]:
        return [np.array([int(t + i) / 32768]) for t, i in zip(text, instruct, strict=True)], 24000

    engine.generate_voice_design.side_effect = render
    with qwen.QwenVoiceDesignTTS(tmp_path) as tts:
        assert list(tts.synthesize("1", instruct="2")) == [b"\x0c\x00"]
        assert tts.synthesize_batch("1", instruct=["2", "1"]) == [b"\x0c\x00", b"\x0b\x00"]
        assert tts.synthesize_batch(["2", "1"], instruct="1") == [b"\x15\x00", b"\x0b\x00"]
        output = []
        for pairs in batched([("2", "1"), ("1", "2"), ("2", "1")], 2):
            texts, instructions = zip(*pairs, strict=True)
            output.extend(tts.synthesize_batch(texts, instruct=instructions))
        assert output == [b"\x15\x00", b"\x0c\x00", b"\x15\x00"]
    with pytest.raises(RuntimeError, match="closed"):
        tts.synthesize_batch("1", instruct="1")


@pytest.mark.parametrize(
    ("text", "instruct"),
    [([], "a"), ("a", []), (["a"], ["x", "y"]), (["a", "b"], ["x"]), (["a", " "], "x"), ("a", " ")],
)
def test_invalid_pairs_never_start_inference(engine: Mock, tmp_path: Path, text: Any, instruct: Any) -> None:
    with qwen.QwenVoiceDesignTTS(tmp_path) as tts, pytest.raises(ValueError):
        tts.synthesize_batch(text, instruct=instruct)
    engine.generate_voice_design.assert_not_called()


@pytest.mark.parametrize("bad", [None, np.zeros(2), np.array([np.nan]), np.array([[0.5]]), np.ones(24000 * 61)])
def test_no_partial_output(engine: Mock, tmp_path: Path, bad: Any) -> None:
    waves = [np.array([0.5])]
    if bad is not None:
        waves.append(bad)
    engine.generate_voice_design.return_value = waves, 24000
    with qwen.QwenVoiceDesignTTS(tmp_path) as tts, pytest.raises(RuntimeError):
        tts.synthesize_batch(["один", "два"], instruct="fast")


def test_limit_includes_instruction_and_output(engine: Mock, tmp_path: Path) -> None:
    engine._build_assistant_text.side_effect = lambda t: f"<{t}>"
    engine._build_instruct_text.side_effect = lambda t: f"<{t}>"
    engine.generate_voice_design.return_value = [np.array([0.5])], 24000
    with qwen.QwenVoiceDesignTTS(tmp_path) as tts:
        prompt = "a" * (32768 - 752 - 2 - 4 - 1)
        assert tts.synthesize_batch("я", instruct=prompt) == [b"\x00\x40"]
        with pytest.raises(ValueError, match="context"):
            tts.synthesize_batch("я", instruct=prompt + "a")
        with pytest.raises(ValueError, match="32"):
            tts.synthesize_batch(["я"] * 33, instruct="fast")
    engine.generate_voice_design.assert_called_once()


def test_failed_batch_restores_rng(engine: Mock, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from random import Random

    rng = Random(23)
    cuda = Mock(get_state=rng.getstate, set_state=rng.setstate, manual_seed=rng.seed)
    monkeypatch.setattr(qwen, "_cuda_rng", lambda: cuda)
    before = rng.getstate()
    engine.generate_voice_design.side_effect = RuntimeError("failed")
    with qwen.QwenVoiceDesignTTS(tmp_path) as tts, pytest.raises(RuntimeError, match="failed"):
        tts.synthesize_batch("тест", instruct="fast")
    assert rng.getstate() == before
