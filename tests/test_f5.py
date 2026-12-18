from pathlib import Path

import pytest

from lumivox_ttslab.f5 import F5TTS, F5Generation


def test_local_setup(tmp_path: Path) -> None:
    checkpoint = tmp_path / "model.pt"
    vocab = tmp_path / "vocab.txt"
    with pytest.raises(ValueError, match="cuda"):
        F5TTS(checkpoint, vocab, tmp_path, device="cpu")
    for path in (checkpoint, vocab, tmp_path / "config.yaml", tmp_path / "pytorch_model.bin"):
        with pytest.raises(FileNotFoundError) as caught:
            F5TTS(checkpoint, vocab, tmp_path)
        assert caught.value.args == (path,)
        path.touch()
    with pytest.raises(ValueError, match="vocab"):
        F5TTS(checkpoint, vocab, tmp_path)


@pytest.mark.parametrize("speed", [float("nan"), 0.0, 2.1, True])
def test_invalid_speed(speed: float) -> None:
    with pytest.raises(ValueError, match="speed"):
        F5Generation(speed=speed)


def test_invalid_sampling() -> None:
    for steps in (3, 65):
        with pytest.raises(ValueError, match="steps"):
            F5Generation(steps=steps)
    for seed in (-1, 2**31, True):
        with pytest.raises(ValueError, match="seed"):
            F5Generation(seed=seed)
