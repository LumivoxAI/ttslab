import re
from pathlib import Path
from threading import Event
from dataclasses import FrozenInstanceError
from unittest.mock import Mock

import pytest

from lumivox_ttslab import SpeechPipeline, PronunciationRule, RussianPronunciation
from lumivox_ttslab.accent import AccentedText, RussianAccent
from lumivox_ttslab.silero import SileroTTS
from lumivox_ttslab._segments import prepare_segment
from lumivox_ttslab.normalization import NormalizedText
from lumivox_ttslab.pronunciation import Stress, Pronunciation
from lumivox_ttslab._silero_renderer import SileroRenderer


@pytest.mark.parametrize(
    "source, expected",
    [
        ("Столько, сколько и все", "Столько, сколько и вс+е"),
        ("СКОЛЬКО И ВСЕ?!", "СКОЛЬКО И ВС+Е?!"),
        ("сколько и все — и я", "сколько и вс+е — и я"),
        ("сколько и все остальные", "сколько и все остальные"),
        ("несколько и все.", "несколько и все."),
        ("сколько и всё?", "сколько и всё?"),
        ("Всё  равно, hello!", "Всё  равн+о, hello!"),
        ("всё ра́вно, зам+ок и за́мок", "всё р+авно, зам+ок и з+амок"),
        ("Все равно до Перми.", "Все равно до Перми."),
        ("всё равно-то", "всё равно-то"),
    ],
)
def test_defaults_and_idempotence(source: str, expected: str) -> None:
    stage = Pronunciation("silero", RussianPronunciation.silero())
    reading = stage.prepare(NormalizedText("written", source))
    assert reading.original == "written" and reading.text == expected
    assert stage.prepare(reading.text).text == expected
    assert stage.prepare(reading) is reading
    assert source not in repr(reading)


def test_tier_order_case_and_single_pass() -> None:
    base = RussianPronunciation.silero()
    config = base.set(
        user=(
            PronunciationRule("замок", "зам+ок"),
            PronunciationRule("замок", "з+амок"),
            PronunciationRule(r"(замок\s+)дома", r"з+амок д+ома", regex=True),
            PronunciationRule("все", "всё"),
        ),
        domain=(PronunciationRule("замок", "з+амок"), PronunciationRule("равно", "р+авно")),
    )
    stage = Pronunciation("silero", config)
    result = stage.prepare("Замок дома, ЗАМОК, всё равно, сколько и все. з+амок.")
    assert result.text == "З+амок д+ома, ЗАМ+ОК, всё р+авно, сколько и всё. з+амок."
    assert result.corrections[0] == ("Замок дома", "З+амок д+ома")
    assert base.rules and not base.user and not base.set(rules=False).rules
    with pytest.raises(FrozenInstanceError):
        setattr(base, "rules", False)
    stage = Pronunciation("silero", base.set(user=(PronunciationRule("все", "всё"),)))
    assert stage.prepare("все равно").text == "всё равно"
    assert Pronunciation("silero", base.set(rules=False)).prepare("всё равно").text == "всё равно"


def test_setup_rejects_unusable_options(tmp_path: Path) -> None:
    for config in (RussianPronunciation(), RussianPronunciation.qwen().set(stress="none"), RussianPronunciation.f5()):
        with pytest.raises(ValueError, match="Qwen"):
            Pronunciation("qwen", config)
    with pytest.raises(ValueError, match="accent_path"):
        Pronunciation("f5", RussianPronunciation.f5())
    with pytest.raises(ValueError, match="accent_path"):
        Pronunciation("silero", RussianPronunciation.silero(), tmp_path)
    with pytest.raises(FileNotFoundError):
        Pronunciation("f5", RussianPronunciation(), tmp_path)
    with pytest.raises(re.error):
        Pronunciation("silero", RussianPronunciation(user=(PronunciationRule("(а)", r"\2", regex=True),)))
    with pytest.raises(ValueError, match="stress"):
        Pronunciation("silero", RussianPronunciation(user=(PronunciationRule("дом", "сад"),)))


def test_shared_cpu_independent_close_and_no_double_prediction() -> None:
    shared = Mock(spec=RussianAccent)
    shared.prepare.side_effect = lambda text: AccentedText(text, text)
    first = Pronunciation("silero", RussianPronunciation(stress="ruaccent"), accent=shared)
    second = Pronunciation("f5", RussianPronunciation.f5(), accent=shared)
    value = first.prepare("всё равно")
    assert first.prepare(value).text == "всё равн+о"
    shared.prepare.assert_called_once_with("всё равн+о")
    first.close()
    with pytest.raises(RuntimeError, match="closed"):
        first.prepare("тест")
    with pytest.raises(ValueError, match="another"):
        second.prepare(value)
    assert second.prepare("сколько и все").text == "сколько и вс+е"
    assert shared.prepare.call_count == 2


@pytest.mark.parametrize("mode", ["auto", "none", "ruaccent"])
def test_model_input_and_prediction_flags(monkeypatch: pytest.MonkeyPatch, mode: Stress) -> None:
    torch = pytest.importorskip("torch")
    model = Mock()
    model.apply_tts.return_value = torch.zeros(1)
    monkeypatch.setattr("lumivox_ttslab.silero._load", lambda *_: model)
    accent = Mock(spec=RussianAccent) if mode == "ruaccent" else None
    if accent is not None:
        accent.prepare.return_value = AccentedText("всё равн+о дома", "всё равн+о д+ома")
    with SileroTTS("ru", pronunciation=RussianPronunciation().set(stress=mode), accent=accent, warmup=False) as tts:
        next(tts.synthesize(tts.prepare("всё равно дома")))
    args = model.apply_tts.call_args.kwargs
    assert args["text"] == ("всё равн+о д+ома" if accent else "всё равн+о дома")
    for flag in ("put_accent", "put_yo", "put_stress_homo", "put_yo_homo"):
        assert args.get(flag, True) is (mode == "auto")


def test_forced_cut_does_not_invent_eof(monkeypatch: pytest.MonkeyPatch) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("normnorm")
    model = Mock()
    model.apply_tts.return_value = torch.zeros(1)
    monkeypatch.setattr("lumivox_ttslab.silero._load", lambda *_: model)
    renderer = SileroRenderer("ru", english_path=None, ru_voice="xenia", en_voice="en_0", device="cpu")
    prefix = "а" * 48 + " сколько и все"
    with SpeechPipeline(renderer, max_pending_chars=64) as pipe:
        stream = pipe.stream()
        stream.push_text(prefix + " остальные.")
        stream.end_input()
        first, second = stream
        assert first.end == second.start == len(prefix)
        assert first.reading and first.reading.text == prefix
        assert model.apply_tts.call_args_list[-2].kwargs["text"] == prefix
        renderer._model._max_chars = len("сколько и все")
        end, reading = prepare_segment(renderer, "сколько и все", Event(), final=True)
        assert end < len("сколько и все") and reading.text == "сколько и"
