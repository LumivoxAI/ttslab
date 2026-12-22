from __future__ import annotations

import tomllib
import threading
from typing import cast
from pathlib import Path
from dataclasses import replace
from unittest.mock import Mock
from collections.abc import Iterator

import pytest
from lumivox_core.logger import Logger

from tools.tts_gui import controller
from lumivox_ttslab import Reading, RussianPronunciation
from lumivox_ttslab.f5 import F5Generation
from lumivox_ttslab.rvc import Precision
from lumivox_ttslab.qwen import QwenGeneration
from lumivox_ttslab.silero import SileroTTS
from tools.tts_gui.results import Config, Result, Settings, F5Settings, QwenSettings, QwenVoiceDesignSettings, metadata


class FakeF5:
    sample_rate = 24_000
    instances: list[FakeF5] = []

    def __init__(self, *args: object, **kwargs: object) -> None:
        self.closed = False
        self.calls: list[tuple[str | Reading, str | Reading, F5Generation]] = []
        self.instances.append(self)

    def prepare(self, text: str | object) -> Reading:
        source = text.normalized if hasattr(text, "normalized") else text
        original = text.original if hasattr(text, "original") else str(source)
        return Reading(original, str(source), (), self)

    def synthesize(
        self,
        text: str | Reading,
        *,
        reference_audio: Path,
        reference_text: str | Reading,
        generation: F5Generation,
        cancel: threading.Event | None = None,
    ) -> bytes:
        assert reference_audio.is_file() and reference_text
        if cancel is not None and cancel.is_set():
            raise RuntimeError("cancelled")
        self.calls.append((text, reference_text, generation))
        return b"\x10\x00" * 32

    def close(self) -> None:
        self.closed = True


class FakeVoiceDesign:
    sample_rate = 24_000
    instances: list[FakeVoiceDesign] = []

    def __init__(self, *args: object, **kwargs: object) -> None:
        del args, kwargs
        self.calls: list[tuple[str, str, QwenGeneration]] = []
        self.closed = False
        self.instances.append(self)

    def synthesize(self, text: str, *, instruct: str, generation: QwenGeneration) -> Iterator[bytes]:
        self.calls.append((text, instruct, generation))
        yield b"\x01\x00" * 240

    def close(self) -> None:
        self.closed = True


class FakeSilero:
    sample_rate = 24_000
    instances: list[FakeSilero] = []
    failures_remaining: dict[str, int] = {}
    failure_message: str | None = None
    entered: threading.Event | None = None
    release: threading.Event | None = None

    @classmethod
    def reset(cls) -> None:
        cls.instances = []
        cls.failures_remaining = {}
        cls.failure_message = None
        cls.entered = None
        cls.release = None

    def __init__(self, path: str | Path, **kwargs: object) -> None:
        del kwargs
        self.backend = str(path)
        remaining = self.failures_remaining.get(self.backend, 0)
        if remaining:
            self.failures_remaining[self.backend] = remaining - 1
            raise RuntimeError("CUDA out of memory")
        self.closed = False
        self.calls: list[Reading] = []
        self.instances.append(self)

    def prepare(self, text: str | object) -> Reading:
        source = text.normalized if hasattr(text, "normalized") else text
        original = text.original if hasattr(text, "original") else str(source)
        return Reading(original, str(source), (), self)

    def synthesize(self, text: Reading, *, ru_voice: str, en_voice: str) -> Iterator[bytes]:
        self.calls.append(text)
        if self.failure_message is not None:
            raise RuntimeError(self.failure_message)
        if self.entered is not None:
            self.entered.set()
            assert self.release is not None and self.release.wait(5)
        yield f"{ru_voice}:{en_voice}".encode().ljust(32, b"\0")

    def close(self) -> None:
        self.closed = True


@pytest.fixture(autouse=True)
def no_hardware(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(controller.Controller, "_gpu_memory", lambda self, device: None)
    monkeypatch.setattr(controller.Controller, "_available", lambda self, device: None)


@pytest.fixture
def fake_silero(monkeypatch: pytest.MonkeyPatch) -> type[FakeSilero]:
    FakeSilero.reset()
    monkeypatch.setattr(controller, "SileroTTS", FakeSilero)
    return FakeSilero


@pytest.fixture
def settings() -> Settings:
    return Settings(Path("ru.pt"), warmup=False)


@pytest.fixture
def ctl() -> controller.Controller:
    return controller.Controller(Mock(spec=Logger))


def run(
    ctl: controller.Controller,
    action: controller.Action,
    settings: Config,
    text: str = "",
) -> tuple[controller.Attempt, Result | None]:
    attempt = ctl.claim("test", action, settings, text)
    return attempt, ctl.execute(attempt)


@pytest.mark.model
def test_preview_and_synthesis_share_preparation_without_loading_tts(
    fake_silero: type[FakeSilero], ctl: controller.Controller, settings: Settings
) -> None:
    text = "Таймер на 22 минуты."
    configured = replace(settings, normalize_text=True, pronunciation=RussianPronunciation(stress="ruaccent"))
    normalized, marked = ctl.prepare(text, normalize=True, pronunciation=configured.pronunciation)
    assert marked and marked.original == text and "две" in normalized and "+" in marked.text
    assert fake_silero.instances == []
    _, result = run(ctl, "generate", configured, text)
    assert result and result.text == text
    assert len(fake_silero.instances[0].calls) == 1
    assert isinstance(fake_silero.instances[0].calls[0], Reading)
    assert fake_silero.instances[0].calls[0].text == normalized
    preparation = tomllib.loads(metadata(result).decode())["text_preparation"]
    assert preparation["normalize"] is True
    assert preparation["stress"] == "ruaccent"
    assert preparation["rules"] is True
    assert preparation["normalized"] == normalized
    assert preparation["prepared"] == normalized
    _, raw = run(ctl, "generate", settings, text)
    assert raw and fake_silero.instances[-1].calls[-1].text == text


def test_voice_design_missing_weights_reports_actionable_error(tmp_path: Path, ctl: controller.Controller) -> None:
    config = QwenVoiceDesignSettings(tmp_path / "missing", "A quiet woman speaking clearly.", device="cuda:0")
    attempt = ctl.claim("test", "generate", config, "Привет")
    assert ctl.execute(attempt) is None
    assert ctl.snapshot().error == "Укажите существующий каталог весов Qwen."
    ctl.shutdown()


def test_voice_design_keeps_raw_russian_text_instruction_and_seed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ctl: controller.Controller
) -> None:
    FakeVoiceDesign.instances = []
    monkeypatch.setattr(controller, "QwenVoiceDesignTTS", FakeVoiceDesign)
    model = tmp_path / "voice-design"
    model.mkdir()
    config = QwenVoiceDesignSettings(
        model, "A warm elderly woman speaking slowly.", device="cuda:0", normalize_text=True
    )
    generation = QwenGeneration(seed=913, temperature=0.8)
    attempt = ctl.claim("test", "generate", config, "  Привет, 2027!  ", generation)
    result = ctl.execute(attempt)
    assert result is not None and result.text == "  Привет, 2027!  "
    assert result.reading is None and result.normalized_text is None
    assert FakeVoiceDesign.instances[0].calls == [
        ("  Привет, 2027!  ", "A warm elderly woman speaking slowly.", generation)
    ]
    document = tomllib.loads(metadata(result).decode())
    assert document["settings"]["instruct"] == "A warm elderly woman speaking slowly."
    assert "reference" not in document["model"]
    assert document["generation"]["seed"] == 913
    changed = replace(config, instruct="A bright young man speaking quickly.")
    replay = ctl.claim("test", "generate", changed, "Снова текст", QwenGeneration(seed=914))
    second = ctl.execute(replay)
    assert second is not None and isinstance(second.settings, QwenVoiceDesignSettings)
    assert second.settings.instruct == changed.instruct
    assert len(FakeVoiceDesign.instances) == 1
    assert FakeVoiceDesign.instances[0].calls[1] == ("Снова текст", changed.instruct, QwenGeneration(seed=914))


@pytest.mark.model
def test_f5_generation_preserves_prepared_string_and_replay_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    FakeF5.instances = []
    monkeypatch.setattr(controller, "F5TTS", FakeF5)
    ctl = controller.Controller(Mock(spec=Logger))
    config = F5Settings(
        tmp_path / "f5.pt",
        tmp_path / "vocab.txt",
        tmp_path / "vocos",
        tmp_path / "reference/voice",
        "cuda:0",
    )
    for path in (
        config.checkpoint,
        config.vocab,
        config.vocos / "config.yaml",
        config.vocos / "pytorch_model.bin",
        config.reference / "data.wav",
        config.reference / "data.lab",
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"ref")
    generation = F5Generation(seed=17, speed=1.2, steps=24)
    (config.reference / "data.lab").write_text("Таймер на 2 минуты.")
    attempt = ctl.claim("gui", "generate", config, "На двери висит зам+ок.", generation)
    result = ctl.execute(attempt)
    assert result is not None and result.generation == generation
    assert isinstance(FakeF5.instances[0].calls[0][0], Reading)
    assert FakeF5.instances[0].calls[0][0].text == "На двери висит зам+ок."
    assert isinstance(FakeF5.instances[0].calls[0][1], Reading)
    assert FakeF5.instances[0].calls[0][1].text == "Таймер на две минуты."
    assert "минут" not in metadata(result).decode() and str(config.reference) not in metadata(result).decode()
    assert tomllib.loads(metadata(result).decode())["generation"] == {"seed": 17, "speed": 1.2, "steps": 24}
    ctl.shutdown()


@pytest.mark.parametrize("model", ["SFT-256K", "RL-V2"])
def test_f5_claim_uses_shared_default(model: str) -> None:
    ctl = controller.Controller(Mock(spec=Logger))
    config = F5Settings(Path("f5.pt"), Path("vocab.txt"), Path("vocos"), Path("reference/voice"), model=model)
    attempt = ctl.claim("gui", "generate", config, "текст")
    assert attempt.generation == F5Generation(steps=16)
    ctl.cancel(attempt)


def test_qwen_and_f5_are_mutually_evicted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    FakeF5.instances = []
    monkeypatch.setattr(controller, "F5TTS", FakeF5)
    qwen_model = tmp_path / "qwen"
    qwen_model.mkdir()
    reference = tmp_path / "reference/voice"
    reference.mkdir(parents=True)
    (reference / "data.wav").write_bytes(b"ref")
    (reference / "data.lab").write_text("Привет", encoding="utf-8")
    ctl = controller.Controller(Mock(spec=Logger), tmp_path)
    monkeypatch.setattr(
        ctl, "_construct", lambda config: FakeF5() if isinstance(config, F5Settings) else FakeSilero(config.model_path)
    )
    qwen = QwenSettings(qwen_model, reference, device="cuda:0", warmup=False)
    f5 = F5Settings(
        tmp_path / "f5.pt", tmp_path / "vocab.txt", tmp_path / "vocos", reference, "cuda:0", normalize_text=False
    )
    for path in (f5.checkpoint, f5.vocab, f5.vocos / "config.yaml", f5.vocos / "pytorch_model.bin"):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"ref")
    run(ctl, "load", qwen)
    qwen_instance = FakeSilero.instances[-1]
    run(ctl, "load", f5)
    assert ctl.snapshot().loaded == (f5,)
    assert qwen_instance.closed
    run(ctl, "load", qwen)
    assert ctl.snapshot().loaded == (qwen,) and FakeF5.instances[0].closed
    ctl.shutdown()


def test_f5_missing_local_artifact_is_reported_without_loading(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    FakeF5.instances = []
    monkeypatch.setattr(controller, "F5TTS", FakeF5)
    ctl = controller.Controller(Mock(spec=Logger), tmp_path)
    config = F5Settings(
        tmp_path / "missing.pt",
        tmp_path / "missing.txt",
        tmp_path / "missing-vocos",
        tmp_path / "reference/voice",
        "cuda:0",
        False,
    )
    _, result = run(ctl, "load", config)
    assert result is None and not FakeF5.instances
    assert "локальные веса F5" in (ctl.snapshot().error or "")
    ctl.shutdown()


def test_preview_reports_missing_accent_weights(tmp_path: Path) -> None:
    ctl = controller.Controller(Mock(spec=Logger), tmp_path)
    with pytest.raises(RuntimeError, match="локальные веса RUAccent Small"):
        ctl.prepare("Исходный", normalize=False, pronunciation=RussianPronunciation(stress="ruaccent"))


@pytest.mark.parametrize(
    ("device", "ru_voice"),
    [("cpu", "xenia"), ("cuda:0", "eugene")],
)
def test_rvc_settings_require_cuda_xenia(device: str, ru_voice: str) -> None:
    with pytest.raises(ValueError, match="RVC требует CUDA"):
        Settings(Path("ru.pt"), device=device, ru_voice=ru_voice, rvc_voice="masha")


def test_model_reused_for_preload_and_generation(
    fake_silero: type[FakeSilero], ctl: controller.Controller, settings: Settings
) -> None:
    _, loaded = run(ctl, "load", settings)
    assert loaded is None
    _, result = run(ctl, "generate", replace(settings, rvc_precision=Precision.FP32), "Привет")
    assert result is not None
    assert len(fake_silero.instances) == 1
    assert isinstance(fake_silero.instances[0].calls[0], Reading)
    assert fake_silero.instances[0].calls[0].text == "Привет"
    assert ctl.snapshot().loaded == (settings,)

    run(ctl, "unload", settings)
    assert fake_silero.instances[0].closed
    assert ctl.snapshot().loaded == ()


def test_voice_switch_reuses_weights_and_preserves_original(
    fake_silero: type[FakeSilero], ctl: controller.Controller, settings: Settings
) -> None:
    _, first = run(ctl, "generate", settings, "Тест")
    changed = replace(settings, ru_voice="aidar", en_voice="en_117")
    _, second = run(ctl, "generate", changed, "Тест")
    assert first and second and second.setup_s is None
    assert len(fake_silero.instances) == 1
    assert first.pcm.startswith(b"xenia:en_0") and second.pcm.startswith(b"aidar:en_117")
    assert tomllib.loads(metadata(second).decode())["model"]["ru_voice"] == "aidar"
    assert first.settings == settings and second.settings == changed
    run(ctl, "unload", changed)
    assert fake_silero.instances[0].closed


def test_generation_failure_is_reported_in_snapshot(
    fake_silero: type[FakeSilero], ctl: controller.Controller, settings: Settings
) -> None:
    fake_silero.failure_message = "ошибка синтеза"
    _, result = run(ctl, "generate", settings, "Текст")
    assert result is None
    snapshot = ctl.snapshot()
    assert not snapshot.busy
    assert snapshot.status == "Ошибка"
    assert snapshot.error == "Не удалось синтезировать текст"
    assert snapshot.history == ()


def test_settings_switch_reuses_each_cached_backend(
    fake_silero: type[FakeSilero], ctl: controller.Controller, settings: Settings
) -> None:
    alternate = Settings(Path("other.pt"), warmup=False)
    for config in (settings, alternate, settings):
        _, result = run(ctl, "generate", config, "Привет")
        assert result is not None
    assert len(fake_silero.instances) == 2
    assert not any(instance.closed for instance in fake_silero.instances)
    assert ctl.snapshot().loaded == (alternate, settings)


def test_switching_fake_backend_adapters_keeps_independent_warm_instances(
    fake_silero: type[FakeSilero],
    monkeypatch: pytest.MonkeyPatch,
    ctl: controller.Controller,
) -> None:
    monkeypatch.setattr(
        controller.Controller,
        "_construct",
        lambda self, config: cast(SileroTTS, fake_silero(config.backend)),
    )
    first = Settings(Path("ru.pt"), warmup=False, backend="fake-a")
    second = Settings(Path("ru.pt"), warmup=False, backend="fake-b")
    for config in (first, second, first):
        _, result = run(ctl, "generate", config, "Привет")
        assert result is not None
    assert [item.backend for item in fake_silero.instances] == ["fake-a", "fake-b"]
    assert ctl.snapshot().loaded == (second, first)
    assert not any(item.closed for item in fake_silero.instances)


def test_oom_evicts_oldest_idle_model_then_retries(
    fake_silero: type[FakeSilero], ctl: controller.Controller, settings: Settings
) -> None:
    _, loaded = run(ctl, "load", settings)
    assert loaded is None
    second = Settings(Path("second.pt"), warmup=False)
    fake_silero.failures_remaining["second.pt"] = 1
    _, result = run(ctl, "load", second)
    assert result is None
    assert [item.backend for item in fake_silero.instances] == ["ru.pt", "second.pt"]
    assert fake_silero.instances[0].closed
    assert ctl.snapshot().loaded == (second,)


def test_pressure_preserves_recent_model_and_other_device(
    fake_silero: type[FakeSilero], ctl: controller.Controller, monkeypatch: pytest.MonkeyPatch
) -> None:
    cpu = Settings(Path("cpu.pt"))
    run(ctl, "load", cpu)
    free = iter([100, 70, 70, 40, 20, 60, 30])
    monkeypatch.setattr(ctl, "_available", lambda device: next(free))
    a, b, c = (Settings(Path(name), device="cuda:0") for name in ("a", "b", "c"))
    for config in (a, b, a, c):
        run(ctl, "load", config)
    assert ctl.snapshot().loaded == (cpu, a, c)
    assert fake_silero.instances[2].closed
    ctl.shutdown()
    assert all(model.closed for model in fake_silero.instances)


def test_late_cancel_cannot_stop_next_owner(
    fake_silero: type[FakeSilero], ctl: controller.Controller, settings: Settings
) -> None:
    old = ctl.claim("first", "load", settings)
    ctl.cancel(old)
    new = ctl.claim("second", "generate", settings, "  Привет  ")
    ctl.cancel(old)
    assert ctl.execute(old) is None
    assert ctl.execute(new) is not None
    assert ctl.snapshot().history[0].text == "  Привет  "


def test_cancellation_does_not_retain_late_completion(
    fake_silero: type[FakeSilero], ctl: controller.Controller, settings: Settings
) -> None:
    entered = threading.Event()
    release = threading.Event()
    fake_silero.entered = entered
    fake_silero.release = release
    attempt = ctl.claim("owner", "generate", settings, "Привет")
    result_box: list[Result | None] = []
    worker = threading.Thread(target=lambda: result_box.append(ctl.execute(attempt)))
    worker.start()
    assert entered.wait(5)
    ctl.cancel(attempt)
    release.set()
    worker.join(5)
    assert not worker.is_alive()
    assert result_box == [None]
    assert ctl.snapshot().status == "Отменено"
    assert ctl.snapshot().error is None
    assert ctl.snapshot().history == ()


def test_english_availability_is_snapshotted_with_model(
    fake_silero: type[FakeSilero], ctl: controller.Controller, tmp_path: Path
) -> None:
    english = tmp_path / "missing-en.pt"
    config = Settings(Path("ru.pt"), english_path=english, warmup=False)
    _, result = run(ctl, "generate", config, "Hello")
    assert result is not None
    assert result.english_loaded is False
    assert result.warnings == ("Английские веса не найдены; английские фрагменты недоступны.",)

    ctl.execute(ctl.claim("test", "unload", config))
    english.write_bytes(b"trusted-test-placeholder")
    _, second = run(ctl, "generate", config, "Hello")
    assert second is not None
    assert second.english_loaded is True
    assert second.warnings == ()


def test_history_is_bounded_with_toggleable_pins(
    fake_silero: type[FakeSilero], ctl: controller.Controller, settings: Settings
) -> None:
    _, first = run(ctl, "generate", settings, "первый")
    assert first is not None
    ctl.pin("A", first.stem)
    with pytest.raises(ValueError, match="другом слоте"):
        ctl.pin("B", first.stem)
    for index in range(13):
        _, result = run(ctl, "generate", settings, f"фраза {index}")
        assert result is not None
    snapshot = ctl.snapshot()
    assert len(snapshot.history) == 12
    assert snapshot.a == first.stem
    assert first in snapshot.history
    ctl.pin("A", first.stem)
    assert ctl.snapshot().a is None
    ctl.remove(first.stem)
    assert ctl.snapshot().a is None

    ctl.clear()
    snapshot = ctl.snapshot()
    assert snapshot.history == ()
    assert snapshot.a is None
    assert snapshot.b is None


def test_claim_rejects_duplicate_and_shutdown() -> None:
    ctl = controller.Controller(Mock(spec=Logger))
    settings = Settings(Path("ru.pt"), warmup=False)
    attempt = ctl.claim("one", "load", settings)
    with pytest.raises(RuntimeError, match="уже выполняется"):
        ctl.claim("two", "load", settings)
    ctl.cancel(attempt)
    ctl.execute(attempt)
    ctl.shutdown()
    ctl.shutdown()
    with pytest.raises(RuntimeError, match="завершил работу"):
        ctl.claim("one", "load", settings)


def test_generate_validation_is_not_truncated(ctl: controller.Controller, settings: Settings) -> None:
    with pytest.raises(ValueError, match="Введите текст"):
        ctl.claim("owner", "generate", settings, "  ")
    with pytest.raises(ValueError, match="превышает лимит"):
        ctl.claim("owner", "generate", settings, "я" * (settings.max_chars + 1))


def test_qwen_stream_lifecycle(ctl: controller.Controller, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config = QwenSettings(tmp_path, tmp_path / "voice", device="cuda:0")
    run(ctl, "load", config)
    assert "data.lab" in (ctl.snapshot().error or "")
    config.reference.mkdir()
    (config.reference / "data.wav").write_bytes(b"private audio")
    (config.reference / "data.lab").write_text("private transcript")
    events: list[str] = []
    cancel: controller.Attempt | None = None

    class Streaming:
        sample_rate = 24000

        def __init__(self, path: Path, **options: object) -> None:
            events.append(f"load {options['chunk_size']}")

        def prepare(self, text: str | object) -> Reading:
            source = text.normalized if hasattr(text, "normalized") else text
            original = text.original if hasattr(text, "original") else str(source)
            return Reading(original, str(source), (), self)

        def synthesize(self, text: str | Reading, *, generation: QwenGeneration | None = None) -> Iterator[bytes]:
            if generation is not None:
                events.append(f"synthesize {generation.seed}")
            try:
                yield b""
                if cancel:
                    ctl.cancel(cancel)
                yield b"ab"
                events.append("continued")
                yield b"cd"
            finally:
                events.append("end")

        def close(self) -> None:
            events.append("close")

    monkeypatch.setattr(controller, "QwenTTS", Streaming)
    cancel = ctl.claim("owner", "generate", config, "Стоп")
    assert ctl.execute(cancel) is None
    assert events == ["load 4", "end"] and not ctl.snapshot().history
    cancel = None
    generation = QwenGeneration(seed=123, temperature=0.7, top_k=20, top_p=0.8, do_sample=True, repetition_penalty=1.1)
    attempt = ctl.claim("owner", "generate", config, "Привет", generation=generation)
    clip = ctl.execute(attempt)
    assert clip and clip.setup_s is None and clip.pcm == b"abcd"
    assert clip.generation == generation and events[-3:] == ["synthesize 123", "continued", "end"]
    changed = QwenGeneration(seed=456)
    repeated = ctl.execute(ctl.claim("owner", "generate", config, "Привет", generation=changed))
    assert repeated and repeated.setup_s is None and repeated.generation == changed
    replay = ctl.execute(ctl.claim("owner", "generate", config, "Привет", generation=clip.generation))
    assert replay and replay.setup_s is None and replay.generation == clip.generation
    assert events.count("load 4") == 1
    ctl.pin("A", clip.stem)
    run(ctl, "load", replace(config, chunk_size=8, non_streaming_mode=True))
    assert events[-2:] == ["close", "load 8"]
    assert ctl.snapshot().a == clip.stem
    payload = metadata(clip).decode()
    info = tomllib.loads(payload)
    assert info["model"]["reference"] == "voice" and "private" not in payload
    assert info["settings"]["conditioning"] == "stepwise" and info["settings"]["chunk_size"] == 4
    assert info["generation"]["seed"] == 123 and info["generation"]["top_p"] == 0.8
    assert 0 <= info["first_pcm_s"] <= info["synthesis_s"]
