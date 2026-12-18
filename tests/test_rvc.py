import os
from array import array
from pathlib import Path
from concurrent.futures import CancelledError

import pytest

from lumivox_ttslab import SpeechPipeline
from lumivox_ttslab.rvc import RVC, VoiceInfo, list_voices

DATA = Path(os.environ.get("TTSLAB_DATA", Path(__file__).resolve().parents[2] / "data"))


def test_catalog_uses_directory_id_without_opening_weights(tmp_path: Path) -> None:
    for name in ("second", "first", "partial"):
        folder = tmp_path / "voices" / name
        folder.mkdir(parents=True)
        if name != "partial":
            (folder / "model.pth").touch()
    (tmp_path / "voices/second/voice.toml").write_text('name = "Второй"', encoding="utf-8")
    assert list_voices(tmp_path) == (VoiceInfo("first", "first"), VoiceInfo("second", "Второй"))


@pytest.mark.model
def test_live_conversion_and_borrowed_voice() -> None:
    import torch

    with RVC(DATA / "model/rvc") as rvc:
        with pytest.raises(FileNotFoundError, match="model.index"):
            rvc.create("natalia", index_rate=0.5)
        with pytest.raises(ValueError):
            rvc.create("../masha")
        voice = rvc.create("natalia")
        text = "Сколько времени осталось?"
        with SpeechPipeline.silero(DATA / "model/silero/v5_6_ru.pt", device="cuda", voice_converter=voice) as pipe:
            stream = pipe.stream()
            stream.push_text(text)
            stream.end_input()
            (clip,) = stream
            assert (clip.start, clip.end, clip.sample_rate) == (0, len(text), 24000)
            assert max(array("h", clip.pcm)) > 500
        with pytest.raises(CancelledError):
            voice.convert(clip.pcm, sample_rate=24000, cancelled=lambda: True)
        with pytest.raises(ValueError):
            voice.convert(clip.pcm[:-1], sample_rate=24000)
        before = torch.cuda.get_rng_state()
        native = voice.convert(clip.pcm, sample_rate=24000)
        assert torch.equal(before, torch.cuda.get_rng_state())
        assert native.sample_rate == 48000
        assert abs(len(native.pcm) / 48000 - len(clip.pcm) / 24000) < 0.1
        for name in ("masha", "alexandra", "elena"):
            with rvc.create(name) as other:
                output = other.convert(clip.pcm, sample_rate=24000)
                assert output.sample_rate == 40000 and max(array("h", output.pcm)) > 500
            with pytest.raises(RuntimeError, match="closed"):
                other.convert(clip.pcm, sample_rate=24000)
        with rvc.create("masha", index_rate=0.5, pitch=2, protect=0.33, rms_mix_rate=0.5) as indexed:
            shifted = indexed.convert(clip.pcm, sample_rate=24000, output_sample_rate=24000)
            assert shifted.sample_rate == 24000 and max(array("h", shifted.pcm)) > 500
    with pytest.raises(RuntimeError, match="closed"):
        voice.convert(clip.pcm, sample_rate=24000)
