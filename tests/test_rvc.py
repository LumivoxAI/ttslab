import os
from array import array
from pathlib import Path
from concurrent.futures import CancelledError

import pytest

from lumivox_ttslab import SpeechPipeline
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


@pytest.mark.model
def test_live_conversion_and_borrowed_voice() -> None:
    import numpy as np
    import torch

    with RVC(DATA / "model/rvc") as rvc:
        with pytest.raises(FileNotFoundError, match="model.index"):
            rvc.create("natalia", index_rate=0.5)
        with pytest.raises(ValueError):
            rvc.create("../masha")
        with pytest.raises(TypeError, match="Precision"):
            rvc.create("masha", precision="fp32")  # type: ignore[arg-type]
        voice = rvc.create("natalia")
        for size in (8 * 24000 * 2 - 2, 8 * 24000 * 2 + 1):
            with pytest.raises(ValueError, match="8 seconds"):
                voice.prepare_context(bytes(size), sample_rate=24000)
        with pytest.raises(ValueError, match="sample rate"):
            voice.prepare_context(b"", sample_rate=0)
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
        with rvc.create("masha", precision=Precision.FP32) as full:
            with pytest.raises(TypeError, match="Precision"):
                full.precision = "amp_fp16"  # type: ignore[assignment]
            assert full.precision is Precision.FP32
            with torch.autocast("cuda", dtype=torch.float16):
                reference = full.convert(clip.pcm, sample_rate=24000)
            with rvc.create("masha") as switched:
                switched.precision = Precision.FP32
                actual = switched.convert(clip.pcm, sample_rate=24000)
                assert actual.sample_rate == reference.sample_rate
                delta = np.frombuffer(actual.pcm, "<i2").astype(float) - np.frombuffer(reference.pcm, "<i2")
                assert np.mean(delta**2) ** 0.5 < 2
                switched.precision = Precision.AMP_FP16
                assert max(array("h", switched.convert(clip.pcm, sample_rate=24000).pcm)) > 500
        with pytest.raises(RuntimeError, match="closed"):
            full.precision = Precision.AMP_FP16
        with rvc.create("masha", index_rate=0.5, pitch=2, protect=0.33, rms_mix_rate=0.5) as indexed:
            shifted = indexed.convert(clip.pcm, sample_rate=24000, output_sample_rate=24000)
            assert shifted.sample_rate == 24000 and max(array("h", shifted.pcm)) > 500
    with pytest.raises(RuntimeError, match="closed"):
        voice.convert(clip.pcm, sample_rate=24000)


@pytest.mark.model
def test_windowed_rvc_has_one_tail_and_no_cumulative_frame_loss() -> None:
    path = DATA / "model/silero/v5_6_ru.pt"
    first = (
        "Открой настройки приложения на телефоне и выбери раздел управления домашними устройствами "
        "в нижней части главного экрана"
    )
    text = first + " и проверь подключение всех беспроводных датчиков движения на втором этаже загородного дома."
    with RVC(DATA / "model/rvc") as rvc, rvc.create("masha") as voice:
        with SpeechPipeline.silero(path, voice_converter=voice) as control:
            stream = control.stream()
            stream.push_text(text)
            stream.end_input()
            a, b = stream
            assert a.end == b.start == len(first)
        with SpeechPipeline.silero(path, voice_converter=voice, windowed=True, max_pending_audio=1) as pipe:
            stream = pipe.stream(speculative=True)
            for char in text:
                stream.push_text(char)
            stream.end_input()
            for ref in (a, b):
                blocks = []
                while True:
                    block = next(stream)
                    assert (block.start, block.end, block.sample_rate) == (ref.start, ref.end, 24000)
                    blocks.append(block.pcm)
                    if block.is_final:
                        break
                assert len(blocks) > 1 and sum(map(len, blocks)) == len(ref.pcm)
                assert max(array("h", blocks[0])) > 500
                stream.commit()
            assert not list(stream)
            old = pipe.stream()
            old.push_text(text)
            old.end_input()
            assert not next(old).is_final
            old.cancel()
            new = pipe.stream()
            new.push_text("Да.")
            new.end_input()
            old.wait_drained()
            with pytest.raises(CancelledError):
                next(old)
            (short,) = new
            assert short.is_final and short.end == 3 and short.pcm


@pytest.mark.model
def test_context_does_not_change_borrowed_voice_or_publish_setup_audio() -> None:
    import numpy as np

    from lumivox_ttslab.silero import SileroTTS

    def rms_error(actual: bytes, reference: bytes) -> float:
        # Separate CUDA executions can differ by a few PCM16 counts after rounding.
        difference = np.frombuffer(actual, "<i2").astype(float) - np.frombuffer(reference, "<i2")
        return float(np.mean(difference**2) ** 0.5)

    path = DATA / "model/silero/v5_6_ru.pt"
    text = "Спасибо."
    with SileroTTS(path) as tts:
        source = b"".join(tts.synthesize(text))
        speech = tts._context_pcm("xenia")
    with RVC(DATA / "model/rvc") as rvc:
        with rvc.create("masha") as voice:
            context = voice.prepare_context(speech, sample_rate=24000)
            expected = voice.convert(source, sample_rate=24000, output_sample_rate=24000, context=context)
            plain_next = voice.convert(source, sample_rate=24000, output_sample_rate=24000)
        with rvc.create("masha") as voice:
            with SpeechPipeline.silero(path, voice_converter=voice) as pipe:
                stream = pipe.stream()
                stream.push_text(text)
                stream.end_input()
                (clip,) = stream
                assert (clip.start, clip.end) == (0, len(text))
                assert rms_error(clip.pcm, expected.pcm) < 2
            following = voice.convert(source, sample_rate=24000, output_sample_rate=24000)
            assert rms_error(following.pcm, plain_next.pcm) < 2
        with (
            rvc.create("masha") as voice,
            SpeechPipeline.silero(path, voice_converter=voice, rvc_context=False) as pipe,
        ):
            stream = pipe.stream()
            stream.push_text(text)
            stream.end_input()
            (plain,) = stream
            assert rms_error(plain.pcm, expected.pcm) > 20
            with rvc.create("masha") as standalone:
                direct = standalone.convert(source, sample_rate=24000, output_sample_rate=24000)
                assert rms_error(plain.pcm, direct.pcm) < 2
