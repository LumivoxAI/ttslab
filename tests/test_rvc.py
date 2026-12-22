import os
from array import array
from pathlib import Path

import pytest

from lumivox_ttslab import SpeechPipeline, UnsupportedText
from lumivox_ttslab.rvc import RVC, Precision, VoiceInfo, list_voices, default_voice

DATA = Path(os.environ.get("TTSLAB_DATA", Path(__file__).resolve().parents[2] / "data"))


def test_catalog_uses_directory_id_without_opening_weights(tmp_path: Path) -> None:
    for name in ("second", "first", "partial"):
        folder = tmp_path / "voices" / name
        folder.mkdir(parents=True)
        if name != "partial":
            (folder / "model.pth").touch()
    (tmp_path / "voices/second/voice.toml").write_text('name = "Второй"', encoding="utf-8")
    assert list_voices(tmp_path) == (VoiceInfo("first", "first"), VoiceInfo("second", "Второй"))
    assert default_voice(tmp_path) == VoiceInfo("first", "first")
    (tmp_path / "config.toml").write_text('default_voice = "second"')
    assert default_voice(tmp_path) == VoiceInfo("second", "Второй")


@pytest.mark.parametrize("config", ["", "broken =", 'default_voice = "missing"', "default_voice = 42"])
def test_invalid_default_never_selects_another_voice(tmp_path: Path, config: str) -> None:
    folder = tmp_path / "voices/only"
    folder.mkdir(parents=True)
    with pytest.raises(ValueError, match="No installed"):
        default_voice(tmp_path)
    (folder / "model.pth").touch()
    (tmp_path / "config.toml").write_text(config)
    with pytest.raises(ValueError):
        default_voice(tmp_path)


def test_missing_bridge_never_loads_classic_teachers(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="model.safetensors"):
        RVC(tmp_path)


@pytest.mark.model
def test_bridge_without_teachers_and_unsupported_source_controls(tmp_path: Path) -> None:
    root = DATA / "model/rvc"
    path = DATA / "model/silero-tts/v5_6_ru.pt"
    for folder in ("bridge", "voices"):
        (tmp_path / folder).symlink_to((root / folder).resolve(), target_is_directory=True)
    with RVC(tmp_path) as rvc, rvc.create("masha") as voice:
        with pytest.raises(ValueError, match="same CUDA"):
            SpeechPipeline.silero(path, device="cpu", voice_converter=voice)
        with pytest.raises(ValueError, match="xenia"):
            SpeechPipeline.silero(path, device="cuda", ru_voice="aidar", voice_converter=voice)
        with pytest.raises(ValueError, match="english_path"):
            SpeechPipeline.silero(path, device="cuda", english_path=path, voice_converter=voice)
        with pytest.raises(ValueError, match="whole"):
            SpeechPipeline.silero(path, device="cuda", windowed=True, voice_converter=voice)
        with SpeechPipeline.silero(path, device="cuda", voice_converter=voice) as pipe:
            for unsupported in ("Hello!", "Привет, John!"):
                stream = pipe.stream()
                stream.push_text(unsupported)
                stream.end_input()
                with pytest.raises(UnsupportedText):
                    list(stream)
            text = "Ключи нашлись. Они лежали в кармане синей куртки."
            stream = pipe.stream(speculative=True)
            for char in text:
                stream.push_text(char)
            stream.end_input()
            first = next(stream)
            stream.commit()
            (last,) = stream
            assert first.start == 0 and first.end == last.start and last.end == len(text)
            assert last.reading and last.reading.text == "Они лежали в кармане синей куртки."
            for clip in (first, last):
                assert clip.sample_rate == 24000 and clip.is_final and max(array("h", clip.pcm)) > 500
            old = pipe.stream(speculative=True)
            old.push_text(text)
            old.end_input()
            next(old)
            old.cancel()
            replacement = pipe.stream()
            replacement.push_text("Да.")
            replacement.end_input()
            old.wait_drained()
            (short,) = replacement
            assert short.end == 3 and short.pcm
        voice.precision = Precision.FP32
        with rvc.create("masha", index_rate=0.5, protect=0.33, pitch=2, precision=Precision.FP32) as indexed:
            with SpeechPipeline.silero(path, device="cuda", voice_converter=indexed) as pipe:
                stream = pipe.stream()
                stream.push_text(text)
                stream.end_input()
                shifted, _ = stream
                assert len(shifted.pcm) == len(first.pcm) and shifted.pcm != first.pcm
                assert max(array("h", shifted.pcm)) > 500
