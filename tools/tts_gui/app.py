import re
import json
import signal
import asyncio
import secrets
from typing import Literal
from pathlib import Path
from functools import partial

from fastapi import Response, HTTPException
from nicegui import ui, app, run
from lumivox_core.logger import LoggingConfig, get_logger, shutdown_logging, configure_logging

from lumivox_ttslab.f5 import F5Generation
from lumivox_ttslab.rvc import VoiceInfo, list_voices
from lumivox_ttslab.qwen import QwenGeneration
from lumivox_ttslab.silero import EN_VOICES, RU_VOICES

from .forms import (
    QWEN_MODEL,
    DEFAULT_REFERENCE,
    settings,
    f5_settings,
    load_phrases,
    qwen_settings,
    pronunciation_rules,
)
from .results import (
    F5_MODELS,
    DEFAULT_F5_MODEL,
    Config,
    Result,
    Settings,
    F5Settings,
    QwenSettings,
    wav,
    match,
    metadata,
)
from .controller import Attempt, Controller


def routes(controller: Controller) -> None:
    # Sync endpoints run in FastAPI's worker pool, never on the display loop.
    @app.get("/clips/{stem}.{ext}")
    def download(stem: str, ext: str, source: bool = False) -> Response:
        clip = next((r for r in controller.snapshot().history if r.stem == stem), None)
        if clip is None or ext not in ("wav", "toml") or (source and ext != "wav"):
            raise HTTPException(404)
        return Response(
            wav(clip, source=True) if source else wav(clip) if ext == "wav" else metadata(clip),
            media_type="audio/wav" if ext == "wav" else "application/toml",
            headers={"Content-Disposition": f'attachment; filename="{stem}.{ext}"', "Cache-Control": "no-store"},
        )

    @app.get("/listen/{stem}")
    def listen(stem: str, peer: str | None = None, source: bool = False) -> Response:
        clips = {r.stem: r for r in controller.snapshot().history}
        if stem not in clips or peer == stem or (peer and peer not in clips):
            raise HTTPException(404)
        if source and peer:
            raise HTTPException(400)
        clip = clips[stem]
        headers = {"Cache-Control": "no-store"}
        if source:
            return Response(wav(clip, source=True), media_type="audio/wav", headers=headers)
        pcm = clip.pcm
        if peer:
            adjusted = match((clip, clips[peer]))[stem]
            pcm = adjusted.pcm
            level = adjusted.output_lufs
            headers["X-Match"] = f"{adjusted.gain_db:+.2f} dB / {level:.2f} LUFS" if level is not None else "LUFS n/a"
        return Response(wav(clip, pcm), media_type="audio/wav", headers=headers)


def build_ui(
    controller: Controller,
    data: Path,
    phrases: dict[str, str],
    devices: dict[str, str],
    rvc_voices: tuple[VoiceInfo, ...] = (),
) -> None:
    client = ui.context.client
    active: Attempt | None = None
    defaults = Settings(data / "model/silero/v5_6_ru.pt", data / "model/silero/v3_en.pt")
    actions: list[ui.button] = []
    preview_revision = 0
    ui.add_css("""
        .nicegui-content {max-width:1100px;margin:auto;padding:16px;gap:12px}
        body {background:#f4f6fa;color:#192f45}
        .q-card {border:1px solid #dce5ee;box-shadow:none;border-radius:14px;gap:8px}
        .q-btn {text-transform:none;border-radius:8px}
        .nicegui-content .nicegui-column > div, .playback-info {overflow-wrap:anywhere;max-width:100%}
        .clip > div, .clip .font-mono {white-space:pre-wrap;overflow-wrap:anywhere}
        @media (max-width:520px) {audio {flex:0 0 100% !important}}
        .nicegui-row {gap:8px;align-items:center;max-width:100%}
        .q-field {max-width:100%;min-width:0}
        .clip {border-top:1px solid #dae2eb;padding-top:12px}
        .q-expansion-item {max-width:100%;min-width:0}
    """)

    profile = QwenGeneration()

    def set_generation(generation: QwenGeneration | F5Generation) -> None:
        if isinstance(generation, F5Generation):
            f5_seed.set_value(generation.seed)
            f5_speed.set_value(generation.speed)
            f5_steps.set_value(generation.steps)
            return
        auto_seed.set_value(False)
        seed.set_value(generation.seed)
        temperature.set_value(generation.temperature)
        top_k.set_value(generation.top_k)
        top_p.set_value(generation.top_p)
        do_sample.set_value(generation.do_sample)
        repetition_penalty.set_value(generation.repetition_penalty)

    def fill(name: str) -> None:
        if name in phrases:
            editor.set_value(phrases[name])

    def restore(
        config: Config, text: str | None = None, generation: QwenGeneration | F5Generation | None = None
    ) -> None:
        backend.set_value(config.backend)
        if isinstance(config, Settings):
            pipeline.set_value(config.pipeline)
            rvc_enabled.set_value(config.rvc_voice is not None)
            rvc_voice.set_value(config.rvc_voice)
            rvc_pitch.set_value(config.rvc_pitch)
            rvc_index_rate.set_value(config.rvc_index_rate)
            rvc_protect.set_value(config.rvc_protect)
            rvc_rms_mix_rate.set_value(config.rvc_rms_mix_rate)
            rvc_context.set_value(config.rvc_context)
        normalize_text.set_value(True if isinstance(config, Settings) and config.pipeline else config.normalize_text)
        stress_mode.set_value(config.pronunciation.stress)
        pronunciation_enabled.set_value(config.pronunciation.rules)
        domain_rules.set_value(
            "\n".join(
                ("re:" if rule.regex else "") + rule.pattern + " => " + rule.replacement
                for rule in config.pronunciation.domain
            )
        )
        user_rules.set_value(
            "\n".join(
                ("re:" if rule.regex else "") + rule.pattern + " => " + rule.replacement
                for rule in config.pronunciation.user
            )
        )
        if isinstance(config, F5Settings):
            f5_model.set_value(config.model)
            f5_reference.set_value(config.reference.name)
            f5_device.set_value(config.device)
            f5_limit.set_value(config.max_chars)
            if isinstance(generation, F5Generation):
                set_generation(generation)
        if isinstance(config, QwenSettings):
            model.set_value(str(config.model_path))
            reference.set_value(config.reference.name)
            frames.set_value(config.chunk_size)
            full.set_value(bool(config.non_streaming_mode))
            q_warm.set_value(config.warmup)
            q_limit.set_value(config.max_chars)
            if generation is not None:
                set_generation(generation)
        elif isinstance(config, Settings):
            ru.set_value(str(config.ru_path))
            en.set_value(str(config.english_path or ""))
            device.set_value(config.device)
            ru_voice.set_value(config.ru_voice)
            en_voice.set_value(config.en_voice)
            warm.set_value(config.warmup)
            limit.set_value(config.max_chars)
        if text is not None:
            editor.set_value(text)
        count()

    def count() -> None:
        n = len(editor.value.strip())
        maximum = q_limit.value if backend.value == "Qwen" else f5_limit.value if backend.value == "F5" else limit.value
        audio_limit = "до 30 с вместе с референсом" if backend.value == "F5" else "до 60 с аудио"
        counter.set_text(f"{n} / {maximum or '—'} знаков без крайних пробелов · {audio_limit}")
        counter.classes(replace="text-negative" if not n or n > (maximum or 0) else "text-slate-600")

    def play(stem: str | None = None, sequential: bool = False, source: bool = False) -> None:
        snap = controller.snapshot()
        other = snap.b if stem == snap.a else snap.a if stem == snap.b else None
        args = [stem, other if equal.value and not source else None, other if sequential else None, source]
        ui.run_javascript(f"window.listen(...{json.dumps(args)})", timeout=3)

    def selected() -> Config:
        if backend.value == "Silero" and rvc_enabled.value and not rvc_voice.value:
            raise ValueError("Выберите голос RVC")
        if backend.value == "Qwen":
            return qwen_settings(
                data,
                model.value,
                reference.value,
                frames.value,
                full.value,
                q_warm.value,
                q_limit.value,
                normalize_text=normalize_text.value,
            )
        if backend.value == "F5":
            return f5_settings(
                data,
                f5_reference.value,
                f5_device.value,
                f5_seed.value,
                f5_speed.value,
                f5_steps.value,
                f5_limit.value,
                normalize_text=normalize_text.value,
                stress=stress_mode.value,
                rules=pronunciation_enabled.value,
                domain=pronunciation_rules(domain_rules.value),
                user=pronunciation_rules(user_rules.value),
                model=f5_model.value,
            )
        return settings(
            data,
            ru.value,
            en.value,
            device.value,
            True if pipeline.value else warm.value,
            limit.value,
            ru_voice=ru_voice.value,
            en_voice=en_voice.value,
            normalize_text=True if pipeline.value else normalize_text.value,
            stress=stress_mode.value,
            rules=pronunciation_enabled.value,
            domain=pronunciation_rules(domain_rules.value),
            user=pronunciation_rules(user_rules.value),
            rvc_voice=rvc_voice.value if rvc_enabled.value else None,
            pipeline=pipeline.value,
            rvc_pitch=int(rvc_pitch.value or 0),
            rvc_index_rate=rvc_index_rate.value,
            rvc_protect=rvc_protect.value,
            rvc_rms_mix_rate=rvc_rms_mix_rate.value,
            rvc_context=rvc_context.value,
        )

    def reset_preview() -> None:
        nonlocal preview_revision
        preview_revision += 1
        preview_fields["Исходный"].set_text(editor.value)
        preview_fields["Нормализованный"].set_text("—")
        preview_fields["Эффективное чтение"].set_text("—")
        preview_fields["Правки правил"].set_text("—")
        preview_error.set_text("")

    async def preview() -> None:
        reset_preview()
        revision = preview_revision
        try:
            result = await run.io_bound(
                controller.prepare,
                editor.value,
                normalize=normalize_text.value,
                pronunciation=selected().pronunciation,
                backend=backend.value.lower(),
            )
        except (ValueError, RuntimeError, OSError, ImportError, re.error, IndexError) as error:
            if revision == preview_revision:
                preview_error.set_text(str(error) or "Не удалось подготовить текст")
            return
        if revision != preview_revision or result is None:
            return
        normalized, reading = result
        preview_fields["Нормализованный"].set_text(normalized)
        preview_fields["Эффективное чтение"].set_text(reading.text)
        preview_fields["Правки правил"].set_text(
            ", ".join(f"{before} → {after}" for before, after in reading.corrections) or "—"
        )

    def selected_generation() -> QwenGeneration | F5Generation:
        if backend.value == "F5":
            try:
                return F5Generation(seed=int(f5_seed.value), speed=f5_speed.value, steps=int(f5_steps.value))
            except (TypeError, ValueError, OverflowError) as error:
                raise ValueError(f"Проверьте параметры генерации F5: {error}") from None
        try:
            value = seed.value
            if auto_seed.value:
                actual_seed = secrets.randbelow(2**32)
            elif value is None or isinstance(value, bool) or int(value) != value:
                raise ValueError("Начальное число должно быть целым от 0 до 4294967295")
            else:
                actual_seed = int(value)
            k = top_k.value
            if isinstance(k, bool) or k is None or int(k) != k:
                raise ValueError("Top-k должно быть целым числом")
            return QwenGeneration(
                seed=actual_seed,
                temperature=temperature.value,
                top_k=int(k),
                top_p=top_p.value,
                do_sample=do_sample.value,
                repetition_penalty=repetition_penalty.value,
            )
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError(f"Проверьте параметры генерации Qwen: {error}") from None

    async def submit(
        action: Literal["generate", "load", "unload", "all"],
        *,
        text: str | None = None,
        autoplay: bool = False,
        loaded: Config | None = None,
        generation: QwenGeneration | F5Generation | None = None,
    ) -> None:
        nonlocal active
        try:
            config = loaded or selected()
            if action == "generate" and isinstance(config, (QwenSettings, F5Settings)) and loaded is None:
                generation = selected_generation()
            token = controller.claim(
                client.id, action, config, text if text is not None else editor.value, generation=generation
            )
        except (ValueError, RuntimeError) as error:
            ui.notify(str(error), type="negative")
            return
        active = token
        try:
            result = await run.io_bound(controller.execute, token)
            if result is None:
                controller.cancel(token)
            elif autoplay and active is token and client.has_socket_connection:
                play(result.stem)
        except asyncio.CancelledError:
            controller.cancel(token)
            raise
        finally:
            if active is token:
                active = None

    def cancel() -> None:
        nonlocal active
        if active is not None:
            controller.cancel(active)
            active = None

    def switch() -> None:
        cancel()
        count()

    client.on_disconnect(cancel)
    with ui.row().classes("w-full justify-between"):
        ui.label("TTSlab · Сравнение речи").classes("text-2xl font-semibold")
        status = ui.label().classes("font-medium")
    with ui.card().classes("w-full"):
        ui.select(list(phrases), label="Вставить пример", on_change=lambda e: fill(e.value)).classes("w-full").props(
            "dense clearable"
        )
        editor = ui.textarea("Текст", value=next(iter(phrases.values()))).props("outlined rows=3").classes("w-full")
        counter = ui.label()
    backend = ui.toggle(["Silero", "Qwen", "F5"], value="Silero")
    with ui.card().classes("w-full"):
        with ui.row():
            normalize_text = ui.checkbox("Нормализовать текст", value=False)
            stress_mode = ui.select(
                {"auto": "Автоматически", "none": "Без автоматических ударений", "ruaccent": "RUAccent Small"},
                label="Ударения",
                value="auto",
            ).classes("w-56")
            pronunciation_enabled = ui.checkbox("Правила произношения", value=True)
        with ui.expansion("Словари произношения", icon="menu_book").classes("w-full"):
            ui.label("Одна запись на строку: слово/фраза => замена; для regex добавьте re: перед шаблоном.")
            domain_rules = ui.textarea("Доменные правила", value="").props("rows=2").classes("w-full")
            user_rules = ui.textarea("Пользовательские правила", value="").props("rows=2").classes("w-full")
        ui.label("Предпросмотр подготовки")
        preview_fields: dict[str, ui.label] = {}
        for name in ("Исходный", "Нормализованный", "Эффективное чтение", "Правки правил"):
            with ui.column().classes("w-full gap-0"):
                ui.label(name).classes("font-medium")
                preview_fields[name] = ui.label().classes("font-mono text-sm whitespace-pre-wrap")
        preview_error = ui.label().classes("text-negative")
        ui.button("Обновить предпросмотр", on_click=preview).props("outline")

    with ui.card().classes("w-full").bind_visibility_from(backend, "value", value="Silero"):
        with ui.row().classes("w-full"):
            ru_voice = (
                ui.select(list(RU_VOICES), label="Русский голос", value=defaults.ru_voice)
                .props("outlined")
                .classes("grow basis-48")
            )
            en_voice = (
                ui.select(list(EN_VOICES), label="Английский голос", value=defaults.en_voice, with_input=True)
                .props("outlined input-debounce=0")
                .classes("grow basis-48")
            )
            ui.button("Сбросить", on_click=lambda: restore(defaults)).props("flat")
        ui.label("Без нормализации числа могут пропасть. Без автоматических ударений их расставляет Silero.").classes(
            "text-slate-600"
        )
        with ui.expansion("Технические настройки", icon="tune").classes("w-full"):
            with ui.row().classes("w-full"):
                device = ui.select(devices, label="Устройство", value=defaults.device).classes("grow basis-48")
                limit = ui.number("Лимит знаков", value=defaults.max_chars)
                warm = ui.checkbox("Прогрев", value=defaults.warmup)
            ui.label("Моно S16LE, 24 кГц · без внешней обработки текста")
            ui.label(f"Пути на сервере, относительно {data}")
            ru = ui.input("Русский · v5_6_ru", value=str(defaults.ru_path)).classes("w-full")
            en = ui.input("Английский · v3_en (необязательно)", value=str(defaults.english_path)).classes("w-full")
    refs = {DEFAULT_REFERENCE}
    refs.update(p.name for p in (data / "reference").glob("*") if p.is_dir() and not p.name.startswith("_"))
    with ui.card().classes("w-full").bind_visibility_from(backend, "value", value="F5"):
        with ui.row().classes("w-full"):
            f5_default = F5Generation()
            f5_model = ui.select(list(F5_MODELS), label="Модель F5", value=DEFAULT_F5_MODEL).classes("grow basis-48")
            f5_reference = ui.select(sorted(refs), label="Референс F5", value=DEFAULT_REFERENCE).classes(
                "grow basis-64"
            )
            gpu_devices = {key: value for key, value in devices.items() if key != "cpu"}
            f5_device = ui.select(
                gpu_devices or {"cuda": "CUDA"}, label="Устройство F5", value=next(iter(gpu_devices), "cuda")
            ).classes("grow basis-48")
            if not gpu_devices:
                f5_device.disable()
            f5_seed = ui.number("Seed F5", value=f5_default.seed, min=0, max=2_147_483_647).classes("w-36")
            f5_speed = ui.number("Скорость F5", value=f5_default.speed, min=0.3, max=2, step=0.1).classes("w-32")
            f5_steps = ui.number("Шаги F5", value=f5_default.steps, min=4, max=64, step=1).classes("w-32")
        with ui.row():
            f5_limit = ui.number("Лимит знаков F5", value=600, min=1, max=600)
        ui.label("Референс: reference/<имя>/data.wav (моно, до 12 с) и data.lab (UTF-8). F5 · 24 кГц · CUDA.")

    with ui.card().classes("w-full").bind_visibility_from(backend, "value", value="Qwen"):
        with ui.row().classes("w-full"):
            reference = ui.select(sorted(refs), label="Референс", value=DEFAULT_REFERENCE).classes("grow basis-64")
            seed = ui.number("Seed", value=profile.seed, min=0, max=4294967295).classes("w-36")
            auto_seed = ui.checkbox("Авто", value=False).tooltip("Новый seed для каждой реплики")
            seed.bind_enabled_from(auto_seed, "value", backward=lambda auto: not auto)
            ui.button("Случайное число", on_click=lambda: seed.set_value(secrets.randbits(32))).props(
                "flat"
            ).bind_enabled_from(seed, "enabled")
        with ui.row().classes("w-full"):
            temperature = ui.number("Температура", value=profile.temperature).classes("w-32")
            top_k = ui.number("Top-k (0 — выкл.)", value=profile.top_k, min=0).classes("w-36")
            top_p = ui.number("Top-p", value=profile.top_p, min=0, max=1).classes("w-24")
            repetition_penalty = ui.number("Штраф повторов", value=profile.repetition_penalty).classes("w-36")
            do_sample = ui.checkbox("Сэмплирование", value=profile.do_sample)
            ui.button("Сбросить параметры", on_click=lambda: set_generation(profile)).props("flat")
        with ui.row().classes("w-full"):
            ui.label("Кадров в блоке")
            frames = ui.toggle([2, 4, 8], value=4)
            full = ui.switch("Весь текст сразу")
        ui.label("CUDA · русский · 24 кГц. Подача текста по шагам или целиком; оба режима возвращают блоки PCM.")
        ui.label("Референс: reference/<имя>/data.wav (моно, до 30 с) и data.lab (UTF-8, до 600 знаков).")
        with ui.expansion("Технические настройки Qwen", icon="tune").classes("w-full"):
            model = ui.input(f"Каталог весов относительно {data}", value=QWEN_MODEL).classes("w-full")
            with ui.row():
                q_limit = ui.number("Лимит знаков Qwen", value=600, min=1, max=600)
                q_warm = ui.checkbox("Прогрев Qwen", value=True)
    with ui.card().classes("w-full").bind_visibility_from(backend, "value", value="Silero"):
        pipeline = ui.checkbox("SpeechPipeline · обработка сегментами", value=False)
        pipeline.tooltip("Сравнивает обработку целого текста с сегментной SpeechPipeline")
        ui.label("RVC · обработка после синтеза, CUDA")
        rvc_enabled = ui.checkbox("Включить RVC", value=False)
        rvc_voice = (
            ui.select(
                {voice.id: voice.name for voice in rvc_voices},
                label="Голос RVC",
                value=rvc_voices[0].id if rvc_voices else None,
            )
            .props("outlined clearable")
            .classes("w-full")
        )
        rvc_voice.bind_enabled_from(rvc_enabled, "value")
        with ui.row().classes("w-full"):
            rvc_context = ui.checkbox("Контекст ContentVec", value=True).tooltip(
                "Подготавливает общий русский контекст RVC при запуске Silero; доступно в обоих режимах"
            )
            rvc_context.bind_enabled_from(rvc_enabled, "value")
            rvc_pitch = ui.number("Тон, полутоны", value=0, min=-24, max=24, step=1).classes("w-36")
            rvc_index_rate = ui.number("Индекс", value=0.0, min=0, max=1, step=0.05).classes("w-28")
            rvc_protect = ui.number("Защита", value=0.5, min=0, max=0.5, step=0.05).classes("w-28")
            rvc_rms_mix_rate = ui.number("RMS mix", value=1.0, min=0, max=1, step=0.05).classes("w-28")
        ui.label(
            "Индекс > 0 требует model.index. Защита действует только с индексом: 0 — максимум, 0,5 — выключена. "
            "RMS mix: 0 — динамика Silero, 1 — динамика RVC."
        ).bind_visibility_from(rvc_enabled, "value")
        for number in (rvc_pitch, rvc_index_rate, rvc_protect, rvc_rms_mix_rate):
            number.bind_enabled_from(rvc_enabled, "value")
        if not rvc_voices or len(devices) == 1:
            rvc_enabled.disable()
            ui.label("Для RVC нужны CUDA и голоса в model/rvc/voices/.").classes("text-slate-600")

    with ui.card().classes("w-full"):
        with ui.row():
            actions.append(ui.button("Загрузить", on_click=partial(submit, "load")).props("flat"))
            memory = ui.label().classes("text-slate-600")
            models = ui.row()
        editor.on_value_change(count)
        for source in (editor, backend, normalize_text, stress_mode, pronunciation_enabled, domain_rules, user_rules):
            source.on_value_change(reset_preview)
        controls = (
            normalize_text,
            stress_mode,
            pronunciation_enabled,
            domain_rules,
            user_rules,
            reference,
            f5_model,
            f5_reference,
            f5_device,
            f5_seed,
            f5_speed,
            f5_steps,
            f5_limit,
            frames,
            full,
            q_limit,
            q_warm,
            model,
            ru_voice,
            en_voice,
            device,
            warm,
            ru,
            en,
        )
        for control in (
            *controls,
            limit,
            rvc_enabled,
            rvc_voice,
            rvc_pitch,
            rvc_index_rate,
            rvc_protect,
            rvc_rms_mix_rate,
            rvc_context,
        ):
            control.on_value_change(switch)

        def pipeline_changed() -> None:
            active_pipeline = backend.value == "Silero" and pipeline.value
            if active_pipeline:
                normalize_text.set_value(True)
                warm.set_value(True)
            normalize_text.set_enabled(not active_pipeline)
            stress_mode.set_enabled(backend.value != "Qwen")
            pronunciation_enabled.set_enabled(backend.value != "Qwen")
            domain_rules.set_enabled(backend.value != "Qwen")
            user_rules.set_enabled(backend.value != "Qwen")
            warm.set_enabled(not active_pipeline)
            switch()

        whole_preparation = (defaults.normalize_text, defaults.warmup)

        def mode_changed() -> None:
            nonlocal whole_preparation
            if pipeline.value:
                whole_preparation = normalize_text.value, warm.value
            else:
                normalize_text.set_value(whole_preparation[0])
                warm.set_value(whole_preparation[1])
            pipeline_changed()

        pipeline.on_value_change(mode_changed)
        pipeline_changed()

        preparation = {
            "Silero": (False, "auto", True, "", ""),
            "Qwen": (False, "auto", False, "", ""),
            "F5": (True, "ruaccent", True, "", ""),
        }
        previous_backend = backend.value

        def backend_changed() -> None:
            nonlocal previous_backend
            preparation[previous_backend] = (
                normalize_text.value,
                stress_mode.value,
                pronunciation_enabled.value,
                domain_rules.value,
                user_rules.value,
            )
            previous_backend = backend.value
            normalize, stress, rules, domain, user = preparation[backend.value]
            pronunciation_enabled.set_value(rules)
            domain_rules.set_value(domain)
            user_rules.set_value(user)
            normalize_text.set_value(normalize)
            stress_mode.set_value(stress)
            pipeline_changed()

        backend.on_value_change(backend_changed)
        count()
        with ui.row():
            actions.append(
                ui.button("Создать и слушать", icon="play_arrow", on_click=partial(submit, "generate", autoplay=True))
            )
            actions.append(ui.button("Создать", on_click=partial(submit, "generate")).props("outline"))
            stop = ui.button("Отменить", on_click=cancel, color="negative").props("flat")
        error_label = ui.label().classes("text-negative")

    def pin(slot: Literal["A", "B"], stem: str) -> None:
        try:
            controller.pin(slot, stem)
        except ValueError as exc:
            ui.notify(str(exc), type="warning")

    def render_clip(clip: Result, a: str | None, b: str | None) -> None:
        stem = clip.stem
        config, text = clip.settings, clip.text
        with ui.column().classes("clip w-full gap-1"):
            ui.label(clip.text).classes("text-base font-medium")
            level = "LUFS недоступны" if clip.lufs is None else f"{clip.lufs:.2f} LUFS"
            setup = "повторное использование" if clip.setup_s is None else f"подготовка {clip.setup_s:.2f} с"
            if isinstance(config, QwenSettings):
                mode = "весь текст" if config.non_streaming_mode else "по шагам"
                voice = f"{config.reference.name} · блок {config.chunk_size} · {mode}"
                if isinstance(clip.generation, QwenGeneration):
                    g = clip.generation
                    voice += (
                        f" · seed {g.seed} · T {g.temperature:g} · top-k {g.top_k} · "
                        f"top-p {g.top_p:g} · sample {g.do_sample} · повтор {g.repetition_penalty:g}"
                    )
            elif isinstance(config, F5Settings):
                voice = f"{config.model} · {config.reference.name}"
                if isinstance(clip.generation, F5Generation):
                    profile_f5 = clip.generation
                    voice += f" · seed {profile_f5.seed} · speed {profile_f5.speed:g} · steps {profile_f5.steps}"
            else:
                voice = f"{config.ru_voice} / {config.en_voice if clip.english_loaded else 'без EN'}"
                if config.pipeline:
                    voice += " · SpeechPipeline"
                if config.rvc_voice:
                    voice += (
                        f" · RVC {config.rvc_voice} · тон {config.rvc_pitch} · индекс {config.rvc_index_rate:g} · "
                        f"защита {config.rvc_protect:g} · RMS mix {config.rvc_rms_mix_rate:g} · "
                        f"ContentVec-контекст {'вкл.' if config.rvc_context else 'выкл.'}"
                    )
            stress = config.pronunciation.stress
            predictor = {"none": "отключены", "ruaccent": "RUAccent Small", "auto": config.backend}[stress]
            if isinstance(config, F5Settings) and stress == "auto":
                predictor = "RUAccent Small"
            voice += f" · ударения: {predictor} · правила: {'вкл.' if config.pronunciation.rules else 'выкл.'}"
            ui.label(
                f"{config.backend} · {voice} · первый PCM {clip.first_pcm_s:.3f} с · "
                f"{config.device} · {clip.duration_s:.2f} с · {clip.sample_rate} Гц · "
                f"{level} · синтез {clip.synthesis_s:.3f} с · RTF {clip.rtf:.3f} · {setup}"
            ).classes("text-slate-600")
            for warning in clip.warnings:
                ui.label(warning).classes("text-orange-900")
            if clip.normalized_text is not None or clip.reading is not None or clip.segment_readings:
                with ui.expansion("Эффективное чтение и правки"):
                    if clip.normalized_text is not None:
                        ui.label("Нормализованный").classes("font-medium")
                        ui.label(clip.normalized_text).classes("font-mono whitespace-pre-wrap")
                    if clip.reading is not None:
                        ui.label("Передано движку").classes("font-medium")
                        ui.label(clip.reading.text).classes("font-mono whitespace-pre-wrap")
                        ui.label("Селективные правки").classes("font-medium")
                        ui.label(
                            ", ".join(f"{before} → {after}" for before, after in clip.reading.corrections) or "Нет"
                        ).classes("font-mono whitespace-pre-wrap")
                    for i, reading in enumerate(clip.segment_readings):
                        if reading is None:
                            continue
                        with ui.column().classes("w-full gap-0"):
                            ui.label(f"Сегмент {i + 1} · подготовленное чтение").classes("font-medium")
                            ui.label(reading.text).classes("font-mono whitespace-pre-wrap")
                            if reading.corrections:
                                ui.label(
                                    "Правки: "
                                    + ", ".join(f"{before} → {after}" for before, after in reading.corrections)
                                ).classes("font-mono whitespace-pre-wrap")
            if clip.segments:
                with ui.expansion("Сегменты SpeechPipeline"):
                    for start, end in clip.segments:
                        ui.label(f"[{start}:{end}] {clip.text[start:end]}").classes("font-mono whitespace-pre-wrap")
            with ui.row():
                ui.button("Слушать", icon="play_arrow", on_click=lambda: play(stem))
                if clip.source_pcm is not None:
                    ui.button("Источник", icon="play_arrow", on_click=lambda: play(stem, source=True)).props("outline")
                    ui.link("Исходный WAV", f"/clips/{stem}.wav?source=true").props("download").classes(
                        "p-2 font-medium"
                    )
                ui.button("A", on_click=lambda: pin("A", stem)).props("unelevated" if a == stem else "outline")
                ui.button("B", on_click=lambda: pin("B", stem)).props("unelevated" if b == stem else "outline")
                for ext in ("wav", "toml"):
                    ui.link(ext.upper(), f"/clips/{stem}.{ext}").props("download").classes("p-2 font-medium")
                ui.button("Восстановить настройки", on_click=lambda: restore(config, text, clip.generation)).props(
                    "flat"
                )
                ui.button(
                    "Повторить",
                    on_click=lambda: submit(
                        "generate",
                        text=text,
                        loaded=config,
                        generation=clip.generation,
                    ),
                ).props("flat")
                ui.button("Удалить", on_click=lambda: controller.remove(stem), color="negative").props("flat")
            with ui.expansion("Параметры · " + stem).classes("w-full"):
                ui.label(metadata(clip).decode()).classes("font-mono text-xs")

    with ui.card().classes("w-full"):
        with ui.row().classes("w-full justify-between"):
            title = ui.label().classes("text-xl font-semibold")
            ui.button("Очистить всё", on_click=controller.clear).props("flat")
        ui.label(
            "Закрепите A и B в записях. Клавиши A и B работают вне полей ввода. "
            "При заполнении удаляется старейшая незакреплённая запись."
        )
        with ui.row():
            first = ui.button("Слушать A", on_click=lambda: play(controller.snapshot().a)).classes("listen-A")
            second = ui.button("Слушать B", on_click=lambda: play(controller.snapshot().b)).classes("listen-B")
            both = ui.button("A → B", on_click=lambda: play(controller.snapshot().a, True))
            equal = ui.switch("Выровнять A/B при запуске")
        with ui.row().classes("w-full"):
            ui.element("audio").props("controls").classes("w-full flex-1 min-w-0")
            ui.button("Стоп", icon="stop", on_click=lambda: play()).props("outline")
        ui.label("Оригиналы · без изменения громкости").classes("playback-info text-slate-600")
        history = ui.column().classes("w-full")

    last_history: tuple[tuple[str, ...], str | None, str | None] | None = None
    last_models: tuple[Config, ...] | None = None

    def refresh() -> None:
        nonlocal last_history, last_models
        snap = controller.snapshot()
        status.set_text(snap.status)
        error_label.set_text(snap.error or "")
        error_label.set_visibility(bool(snap.error))
        memory.set_text(snap.vram)
        for button in actions:
            button.set_enabled(not snap.busy)
        stop.set_visibility(active is not None and snap.busy)
        if snap.loaded != last_models:
            last_models = snap.loaded
            models.clear()
            with models:
                for config in snap.loaded:
                    suffix = ""
                    if isinstance(config, Settings):
                        suffix = " · SpeechPipeline" if config.pipeline else " · целиком"
                    ui.button(
                        f"Выгрузить {config.backend} · {config.device} · {config.max_chars}{suffix}",
                        on_click=partial(submit, "unload", loaded=config),
                    ).props("outline").tooltip(str(config))
                if snap.loaded:
                    ui.button("Выгрузить все", on_click=partial(submit, "all", loaded=defaults)).props("flat")
        key = (tuple(r.stem for r in snap.history), snap.a, snap.b)
        if key == last_history:
            return
        last_history = key
        title.set_text(f"История · {len(snap.history)} / 12")
        first.set_enabled(bool(snap.a))
        second.set_enabled(bool(snap.b))
        both.set_enabled(bool(snap.a and snap.b))
        equal.set_enabled(bool(snap.a and snap.b))
        history.clear()
        with history:
            for clip in snap.history:
                render_clip(clip, snap.a, snap.b)

    refresh()
    reset_preview()
    ui.timer(0.2, refresh)


def run_app(data: Path, port: int) -> None:
    import torch

    devices = {"cpu": "CPU"}
    if torch.cuda.is_available():
        for gpu in range(torch.cuda.device_count()):
            devices[f"cuda:{gpu}"] = f"GPU {gpu} · {torch.cuda.get_device_name(gpu)}"
    phrases = load_phrases()
    root = data / "model/rvc"
    rvc_voices = list_voices(root) if (root / "voices").is_dir() else ()
    script = Path(__file__).with_name("player.js").read_text(encoding="utf-8")
    configure_logging(LoggingConfig(application="ttslab-gui"))
    controller = Controller(logger=get_logger(tool="tts_gui"), data=data)

    def stop() -> None:
        controller.request_shutdown()
        app.shutdown()

    def handle_interrupts() -> None:
        # Register after Uvicorn installs its handlers so repeated Ctrl+C cannot skip cleanup.
        asyncio.get_running_loop().add_signal_handler(signal.SIGINT, stop)

    try:
        app.on_startup(handle_interrupts)
        app.on_shutdown(controller.shutdown)
        routes(controller)

        @ui.page("/")
        def index() -> None:
            ui.add_body_html(f"<script>{script}</script>")
            build_ui(controller, data, phrases, devices, rvc_voices)

        ui.run(host="127.0.0.1", port=port, title="TTSlab · Сравнение речи", language="ru", reload=False, show=False)
    finally:
        controller.shutdown()
        shutdown_logging()
