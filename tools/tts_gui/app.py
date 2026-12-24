from __future__ import annotations

import re
import socket
import asyncio
import ipaddress
from typing import Any, cast
from pathlib import Path
from contextlib import asynccontextmanager
from dataclasses import asdict
from urllib.parse import urlsplit
from collections.abc import AsyncIterator

import uvicorn
from fastapi import FastAPI, Request, WebSocket, HTTPException, WebSocketDisconnect
from fastapi.responses import Response
from fastapi.staticfiles import StaticFiles
from lumivox_core.logger import LoggingConfig, get_logger, shutdown_logging, configure_logging

from lumivox_ttslab import Reading
from lumivox_ttslab.f5 import F5Generation
from lumivox_ttslab.rvc import Precision, VoiceInfo, list_voices, default_voice
from lumivox_ttslab.fish import FishGeneration
from lumivox_ttslab.qwen import QwenGeneration
from lumivox_ttslab.silero import EN_VOICES, RU_VOICES
from lumivox_ttslab.pronunciation import Stress

from .forms import (
    QWEN_MODEL,
    DEFAULT_REFERENCE,
    QWEN_VOICE_DESIGN_MODEL,
    settings,
    f5_settings,
    load_phrases,
    qwen_settings,
    pronunciation_rules,
    qwen_voice_design_settings,
)
from .results import (
    F5_MODELS,
    Config,
    Result,
    Settings,
    F5Settings,
    Generation,
    FishSettings,
    QwenSettings,
    QwenVoiceDesignSettings,
    wav,
    match,
    metadata,
)
from .controller import Controller


def _reading(reading: Reading | None) -> dict[str, Any] | None:
    if reading is None:
        return None
    return {"text": reading.text, "corrections": reading.corrections}


def _profile(config: Settings | F5Settings | QwenSettings) -> dict[str, Any]:
    pronunciation = config.pronunciation
    return {
        "stress": pronunciation.stress,
        "rules": pronunciation.rules,
        "domain": "\n".join(
            ("re:" if rule.regex else "") + rule.pattern + " => " + rule.replacement for rule in pronunciation.domain
        ),
        "user": "\n".join(
            ("re:" if rule.regex else "") + rule.pattern + " => " + rule.replacement for rule in pronunciation.user
        ),
    }


def _config(config: Config) -> dict[str, Any]:
    if isinstance(config, Settings):
        return {
            "backend": "silero",
            "ru_path": str(config.ru_path),
            "english_path": str(config.english_path or ""),
            "device": config.device,
            "warmup": config.warmup,
            "max_chars": config.max_chars,
            "ru_voice": config.ru_voice,
            "en_voice": config.en_voice,
            "normalize_text": config.normalize_text,
            "rvc_voice": config.rvc_voice,
            "rvc_pitch": config.rvc_pitch,
            "rvc_index_rate": config.rvc_index_rate,
            "rvc_protect": config.rvc_protect,
            "rvc_precision": config.rvc_precision.value,
            "pronunciation": _profile(config),
        }
    if isinstance(config, F5Settings):
        return {
            "backend": "f5",
            "model": config.model,
            "reference": config.reference.name,
            "device": config.device,
            "max_chars": config.max_chars,
            "normalize_text": config.normalize_text,
            "pronunciation": _profile(config),
        }
    if isinstance(config, FishSettings):
        return {"backend": config.backend, "device": config.device, "max_chars": config.max_chars}
    if isinstance(config, QwenVoiceDesignSettings):
        return {
            "backend": "qwen-voice-design",
            "model_path": str(config.model_path),
            "instruct": config.instruct,
            "device": config.device,
            "max_chars": config.max_chars,
            "normalize_text": config.normalize_text,
        }
    assert isinstance(config, QwenSettings)
    return {
        "backend": "qwen",
        "model_path": str(config.model_path),
        "reference": config.reference.name,
        "frames": config.chunk_size,
        "non_streaming_mode": bool(config.non_streaming_mode),
        "warmup": config.warmup,
        "device": config.device,
        "max_chars": config.max_chars,
        "normalize_text": config.normalize_text,
        "pronunciation": _profile(config),
    }


def _result(result: Result, pins: tuple[str | None, str | None]) -> dict[str, Any]:
    return {
        "stem": result.stem,
        "text": result.text,
        "settings": _config(result.settings),
        "generation": asdict(result.generation) if result.generation else None,
        "sample_rate": result.sample_rate,
        "duration_s": result.duration_s,
        "first_pcm_s": result.first_pcm_s,
        "synthesis_s": result.synthesis_s,
        "setup_s": result.setup_s,
        "warnings": list(result.warnings),
        "normalized_text": result.normalized_text,
        "reading": _reading(result.reading),
        "segment_readings": [_reading(reading) for reading in result.segment_readings],
        "segments": [list(segment) for segment in result.segments],
        "pinned": result.stem in pins,
        "listen_url": f"/listen/{result.stem}",
        "wav_url": f"/clips/{result.stem}.wav",
        "metadata_url": f"/clips/{result.stem}.toml",
        "lufs": result.lufs,
        "rtf": result.rtf,
    }


def _string_setting(raw: dict[str, Any], key: str, default: str) -> str:
    value = raw.get(key, default)
    if not isinstance(value, str):
        raise ValueError(f"Параметр {key} должен быть строкой")
    return value


def _make_config(root: Path, raw: Any) -> Config:
    if not isinstance(raw, dict):
        raise ValueError("Не заданы параметры синтеза")
    backend = raw.get("backend", "silero")
    if not isinstance(backend, str):
        raise ValueError("Неизвестный движок синтеза")
    if backend == "fish":
        return FishSettings(
            root / "model/fish-speech/fish-speech-1.5",
            device=_string_setting(raw, "device", "cuda"),
            max_chars=raw.get("max_chars", 600),
        )
    if backend == "qwen-voice-design":
        max_chars = raw.get("max_chars", 600)
        if isinstance(max_chars, bool) or not isinstance(max_chars, int):
            raise ValueError("Параметр VoiceDesign max_chars должен быть целым числом")
        return qwen_voice_design_settings(
            root,
            _string_setting(raw, "instruct", ""),
            _string_setting(raw, "device", "cuda"),
            max_chars,
        )
    pronunciation = raw.get("pronunciation", {})
    if not isinstance(pronunciation, dict):
        raise ValueError("Проверьте параметры произношения")
    domain_text = pronunciation.get("domain", "")
    user_text = pronunciation.get("user", "")
    if not isinstance(domain_text, str) or not isinstance(user_text, str):
        raise ValueError("Проверьте правила произношения")
    domain = pronunciation_rules(domain_text)
    user = pronunciation_rules(user_text)
    stress = pronunciation.get("stress", "auto")
    rules = pronunciation.get("rules", True)
    if stress not in ("auto", "none", "ruaccent") or not isinstance(rules, bool):
        raise ValueError("Проверьте параметры произношения")
    stress = cast(Stress, stress)
    if backend == "silero":
        rvc_voice = raw.get("rvc_voice")
        if rvc_voice is not None and not isinstance(rvc_voice, str):
            raise ValueError("Голос RVC должен быть идентификатором или null")
        if rvc_voice is not None and not _bridge_ready(root):
            raise ValueError("Для RVC нужен проверенный Silero bridge (model.safetensors + model.sha256)")
        boolean_fields = ("warmup", "normalize_text")
        if any(key in raw and not isinstance(raw[key], bool) for key in boolean_fields):
            raise ValueError("Проверьте переключатели Silero и RVC")
        precision_value = _string_setting(raw, "rvc_precision", Precision.AMP_FP16.value)
        try:
            rvc_precision = Precision(precision_value)
        except ValueError:
            raise ValueError("Выберите точность вычислений RVC") from None
        return settings(
            root,
            _string_setting(raw, "ru_path", "model/silero-tts/v5_6_ru.pt"),
            _string_setting(raw, "english_path", "model/silero-tts/v3_en.pt"),
            _string_setting(raw, "device", "cuda"),
            raw.get("warmup", True),
            raw.get("max_chars", 600),
            ru_voice=_string_setting(raw, "ru_voice", "xenia"),
            en_voice=_string_setting(raw, "en_voice", "en_0"),
            normalize_text=raw.get("normalize_text", False),
            rvc_voice=rvc_voice,
            rvc_pitch=raw.get("rvc_pitch", 0),
            rvc_index_rate=raw.get("rvc_index_rate", 0.0),
            rvc_protect=raw.get("rvc_protect", 0.5),
            rvc_precision=rvc_precision,
            stress=stress,
            rules=rules,
            domain=domain,
            user=user,
        )
    if backend == "f5":
        for key in ("seed", "speed", "steps", "max_chars"):
            value = raw.get(key, {"seed": 42, "speed": 1.0, "steps": 16, "max_chars": 600}[key])
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"Параметр F5 {key} должен быть числом")
        for key in ("normalize_text",):
            if key in raw and not isinstance(raw[key], bool):
                raise ValueError("Проверьте переключатель нормализации F5")
        return f5_settings(
            root,
            _string_setting(raw, "reference", DEFAULT_REFERENCE),
            _string_setting(raw, "device", "cuda"),
            raw.get("seed", 42),
            raw.get("speed", 1.0),
            raw.get("steps", 16),
            raw.get("max_chars", 600),
            normalize_text=raw.get("normalize_text", True),
            stress=stress,
            rules=rules,
            domain=domain,
            user=user,
            model=str(raw.get("model", "SFT-256K")),
        )
    if backend == "qwen":
        for key in ("warmup", "non_streaming_mode", "normalize_text"):
            if key in raw and not isinstance(raw[key], bool):
                raise ValueError("Проверьте переключатели Qwen")
        return qwen_settings(
            root,
            _string_setting(raw, "model_path", QWEN_MODEL),
            _string_setting(raw, "reference", DEFAULT_REFERENCE),
            raw.get("frames", 4),
            raw.get("non_streaming_mode", False),
            raw.get("warmup", True),
            raw.get("max_chars", 600),
            normalize_text=raw.get("normalize_text", False),
        )
    raise ValueError("Неизвестный движок синтеза")


def _local_origin(origin: str | None, host_header: str | None, client_host: str | None) -> bool:
    if not host_header or not client_host:
        return False
    try:
        if not ipaddress.ip_address(client_host).is_loopback:
            return False
        host = urlsplit(f"//{host_header}").hostname
        if host is None or host.lower() not in {"127.0.0.1", "localhost", "::1"}:
            return False
        if origin is None:
            return True
        parsed = urlsplit(origin)
        return parsed.scheme == "http" and parsed.netloc.lower() == host_header.lower()
    except ValueError:
        return False


def _bridge_ready(root: Path) -> bool:
    model = root / "model/rvc/bridge/model.safetensors"
    checksum = model.with_suffix(".sha256")
    try:
        expected = checksum.read_text(encoding="ascii").strip()
        if re.fullmatch(r"[0-9a-fA-F]{64}", expected) is None:
            return False
        return model.is_file()
    except (OSError, UnicodeError):
        return False


def _valid_owner(owner: Any) -> bool:
    return isinstance(owner, str) and re.fullmatch(r"[A-Za-z0-9_-]{8,128}", owner) is not None


def create_app(data: Path) -> FastAPI:
    root = data.resolve()
    rvc_root = root / "model/rvc"
    voices: tuple[VoiceInfo, ...] = ()
    default_rvc: VoiceInfo | None = None
    default_rvc_error: str | None = None
    try:
        voices = list_voices(rvc_root)
        default_rvc = default_voice(rvc_root)
    except (ValueError, OSError) as exc:
        default_rvc_error = str(exc)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        configure_logging(LoggingConfig(application="ttslab-gui"))
        instance: Controller | None = None
        try:
            instance = Controller(logger=get_logger(tool="tts_gui"), data=root)
            api.state.controller = instance
            yield
        finally:
            if instance is not None:
                instance.request_shutdown()
                await asyncio.to_thread(instance.shutdown)
            api.state.controller = None
            shutdown_logging()

    api = FastAPI(title="TTSlab", lifespan=lifespan)
    api.state.controller = None
    api.state.attempts = {}
    api.state.sessions = {}
    phrases = load_phrases()
    devices = _devices()
    rvc_available = _bridge_ready(root) and any(item["id"] != "cpu" for item in devices) and default_rvc is not None

    def controller() -> Controller:
        item = cast(Controller | None, api.state.controller)
        if item is None:
            raise HTTPException(503, "Сервер запускается")
        return item

    def require_local_mutation(request: Request) -> None:
        client_host = request.client.host if request.client else None
        if not _local_origin(request.headers.get("origin"), request.headers.get("host"), client_host):
            raise HTTPException(403, "Запрос должен исходить из этого локального окна")

    async def body(request: Request) -> dict[str, Any]:
        try:
            value = await request.json()
        except ValueError as exc:
            raise HTTPException(422, "Ожидается JSON") from exc
        if not isinstance(value, dict):
            raise HTTPException(422, "Ожидается объект JSON")
        return value

    @api.websocket("/api/session/{owner}")
    async def session(websocket: WebSocket, owner: str) -> None:
        client_host = websocket.client.host if websocket.client else None
        headers = dict(websocket.headers)
        if not _valid_owner(owner) or not _local_origin(headers.get("origin"), headers.get("host"), client_host):
            await websocket.close(code=1008, reason="Invalid local session")
            return
        sessions: dict[str, WebSocket] = api.state.sessions
        previous = sessions.get(owner)
        await websocket.accept()
        sessions[owner] = websocket
        if previous is not None and previous is not websocket:
            try:
                await previous.close(code=4001, reason="Session replaced")
            except RuntimeError:
                pass
        try:
            await websocket.send_json({"type": "ready", "owner": owner})
            while True:
                message = await websocket.receive_json()
                if isinstance(message, dict) and message.get("type") == "ping":
                    await websocket.send_json({"type": "pong"})
        except (WebSocketDisconnect, RuntimeError, ValueError):
            pass
        finally:
            if sessions.get(owner) is websocket:
                sessions.pop(owner, None)
                attempt = api.state.attempts.get(owner)
                if attempt is not None:
                    controller().cancel(attempt)

    @api.get("/api/state")
    def state(initial: bool = True) -> dict[str, Any]:
        snap = controller().snapshot()
        pins = (snap.a, snap.b)
        current = {
            "status": snap.status,
            "busy": snap.busy,
            "error": snap.error,
            "loaded": [_config(item) for item in snap.loaded],
            "vram": snap.vram,
            "history": [_result(item, pins) for item in snap.history],
            "a": snap.a,
            "b": snap.b,
        }
        if not initial:
            return current
        defaults = _config(
            Settings(
                root / "model/silero-tts/v5_6_ru.pt",
                root / "model/silero-tts/v3_en.pt",
                device=next((item["id"] for item in devices if item["id"] != "cpu"), "cpu") if rvc_available else "cpu",
                rvc_voice=default_rvc.id if rvc_available and default_rvc is not None else None,
            )
        )
        return {
            **current,
            "defaults": {
                **defaults,
                "rvc_enabled": rvc_available,
                "qwen": {
                    "model_path": QWEN_MODEL,
                    "reference": DEFAULT_REFERENCE,
                    "frames": 4,
                    "device": "cuda",
                    "max_chars": 600,
                },
                "qwen_generation": asdict(QwenGeneration()),
                "fish": {"device": "cuda", "max_chars": 600, **asdict(FishGeneration())},
                "voice_design": {
                    "model_path": QWEN_VOICE_DESIGN_MODEL,
                    "max_chars": 600,
                },
                "f5": {
                    "model": "SFT-256K",
                    "reference": DEFAULT_REFERENCE,
                    "device": "cuda",
                    "seed": 42,
                    "speed": 1.0,
                    "steps": 16,
                    "max_chars": 600,
                },
            },
            "options": {
                "voices": [{"id": voice.id, "name": voice.name} for voice in voices],
                "rvc_error": default_rvc_error,
                "rvc_available": rvc_available,
                "ru_voices": list(RU_VOICES),
                "en_voices": list(EN_VOICES),
                "f5_models": list(F5_MODELS),
                "references": _references(root),
                "phrases": phrases,
                "devices": devices,
            },
        }

    @api.post("/api/preview")
    async def preview(request: Request) -> dict[str, Any]:
        require_local_mutation(request)
        raw = await body(request)
        text = raw.get("text", "")
        if not isinstance(text, str):
            raise HTTPException(422, "Текст должен быть строкой")
        try:
            config = _make_config(root, raw.get("settings"))
            if isinstance(config, (QwenVoiceDesignSettings, FishSettings)):
                return {"text": text, "normalized": None, "prepared": text, "corrections": []}
            prepared, reading = await asyncio.to_thread(
                controller().prepare,
                text,
                normalize=config.normalize_text,
                pronunciation=config.pronunciation,
                backend="f5"
                if isinstance(config, F5Settings)
                else "qwen"
                if isinstance(config, QwenSettings)
                else "silero",
            )
            return {
                "text": text,
                "normalized": prepared,
                "prepared": reading.text,
                "corrections": [list(pair) for pair in reading.corrections],
            }
        except (ValueError, TypeError, RuntimeError) as exc:
            raise HTTPException(422, str(exc)) from exc

    @api.post("/api/operations")
    async def operation(request: Request) -> dict[str, Any]:
        require_local_mutation(request)
        raw = await body(request)
        owner_value, action = raw.get("owner"), raw.get("action")
        if not _valid_owner(owner_value) or action not in ("generate", "load", "unload", "all"):
            raise HTTPException(422, "Проверьте владельца и действие")
        owner = cast(str, owner_value)
        if api.state.sessions.get(owner) is None:
            raise HTTPException(409, "Нет активного локального сеанса")
        text = raw.get("text", "")
        if not isinstance(text, str):
            raise HTTPException(422, "Текст должен быть строкой")
        try:
            config = _make_config(root, raw.get("settings"))
            generation = _generation(raw.get("generation"), config)
            attempt = controller().claim(owner, action, config, text, generation)
        except (ValueError, TypeError, RuntimeError) as exc:
            raise HTTPException(409 if isinstance(exc, RuntimeError) else 422, str(exc)) from exc
        api.state.attempts[owner] = attempt
        try:
            result = await asyncio.to_thread(controller().execute, attempt)
            return {"accepted": True, "stem": result.stem if result is not None else None}
        finally:
            if api.state.attempts.get(owner) is attempt:
                api.state.attempts.pop(owner, None)

    @api.post("/api/cancel")
    async def cancel(request: Request) -> dict[str, bool]:
        require_local_mutation(request)
        raw = await body(request)
        owner = raw.get("owner")
        if not _valid_owner(owner):
            raise HTTPException(422, "Проверьте владельца")
        attempt = api.state.attempts.get(owner)
        if attempt is not None:
            controller().cancel(attempt)
        return {"cancelled": attempt is not None}

    @api.post("/api/pins")
    async def pin(request: Request) -> dict[str, bool]:
        require_local_mutation(request)
        raw = await body(request)
        slot, stem = raw.get("slot"), raw.get("stem")
        if slot not in ("A", "B") or (stem is not None and not isinstance(stem, str)):
            raise HTTPException(422, "Проверьте слот и запись")
        try:
            current = controller().snapshot()
            pinned = current.a if slot == "A" else current.b
            if stem is not None:
                controller().pin(slot, stem)
            elif pinned is not None:
                controller().pin(slot, pinned)
        except ValueError as exc:
            raise HTTPException(404, str(exc)) from exc
        return {"updated": True}

    @api.post("/api/history/remove")
    async def remove(request: Request) -> dict[str, bool]:
        require_local_mutation(request)
        raw = await body(request)
        stem = raw.get("stem")
        if not isinstance(stem, str):
            raise HTTPException(422, "Не указана запись")
        controller().remove(stem)
        return {"removed": True}

    @api.delete("/api/history")
    def clear(request: Request) -> dict[str, bool]:
        require_local_mutation(request)
        controller().clear()
        return {"cleared": True}

    @api.get("/clips/{stem}.{ext}")
    def download(stem: str, ext: str) -> Response:
        clip = next((item for item in controller().snapshot().history if item.stem == stem), None)
        if clip is None or ext not in ("wav", "toml"):
            raise HTTPException(404)
        return Response(
            wav(clip) if ext == "wav" else metadata(clip),
            media_type="audio/wav" if ext == "wav" else "application/toml",
            headers={"Content-Disposition": f'attachment; filename="{stem}.{ext}"', "Cache-Control": "no-store"},
        )

    @api.get("/listen/{stem}")
    def listen(stem: str, peer: str | None = None) -> Response:
        snap = controller().snapshot()
        clips = {item.stem: item for item in snap.history}
        if stem not in clips or peer == stem or (peer and {peer, stem} != {snap.a, snap.b}):
            raise HTTPException(404)
        clip = clips[stem]
        headers = {"Cache-Control": "no-store"}
        pcm = clip.pcm
        if peer:
            adjusted = match((clip, clips[peer]))[stem]
            pcm = adjusted.pcm
            level = adjusted.output_lufs
            headers["X-Match"] = f"{adjusted.gain_db:+.2f} dB / {level:.2f} LUFS" if level is not None else "LUFS n/a"
        return Response(wav(clip, pcm), media_type="audio/wav", headers=headers)

    class LocalAssets(StaticFiles):
        async def get_response(self, path: str, scope: Any) -> Response:
            if path not in {".", "index.html", "style.css", "app.js", "player.js"}:
                raise HTTPException(404)
            return await super().get_response(path, scope)

    static = Path(__file__).parent
    api.mount("/", LocalAssets(directory=static, html=True), name="ui")
    return api


def _generation(raw: Any, config: Config) -> Generation | None:
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ValueError("Проверьте параметры генерации")
    if isinstance(config, FishSettings):
        return FishGeneration(**raw)
    if isinstance(config, F5Settings):
        return F5Generation(**raw)
    if isinstance(config, (QwenSettings, QwenVoiceDesignSettings)):
        return QwenGeneration(**raw)
    return None


def _references(root: Path) -> list[str]:
    path = root / "reference"
    if not path.is_dir():
        return []
    return sorted(
        item.name
        for item in path.iterdir()
        if item.is_dir() and (item / "data.wav").is_file() and (item / "data.lab").is_file()
    )


def _devices() -> list[dict[str, str]]:
    result = [{"id": "cpu", "name": "CPU"}]
    try:
        import torch

        if torch.cuda.is_available():
            result.extend(
                {"id": f"cuda:{idx}", "name": f"GPU {idx} · {torch.cuda.get_device_name(idx)}"}
                for idx in range(torch.cuda.device_count())
            )
    except ImportError:
        pass
    return result


def run_app(data: Path, port: int) -> None:
    api = create_app(data)
    config = uvicorn.Config(
        api,
        host="127.0.0.1",
        port=port,
        log_level="warning",
        lifespan="on",
        ws_ping_interval=15,
        ws_ping_timeout=15,
    )

    class LocalServer(uvicorn.Server):
        async def startup(self, sockets: list[socket.socket] | None = None) -> None:
            await super().startup(sockets=sockets)
            if self.started:
                print(f"Open in your browser: http://{self.config.host}:{self.config.port}", flush=True)

        def handle_exit(self, sig: int, frame: Any) -> None:
            ctl = getattr(api.state, "controller", None)
            if ctl is not None:
                ctl.request_shutdown()
            super().handle_exit(sig, frame)

    LocalServer(config).run()
