from __future__ import annotations

import hashlib
import tomllib
import threading
from typing import Any
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from tools.tts_gui import app as gui_app
from tools.tts_gui.forms import QWEN_VOICE_DESIGN_MODEL
from tools.tts_gui.results import Result, Settings, QwenVoiceDesignSettings, metadata
from tools.tts_gui.controller import Attempt, Controller


def client_for(tmp_path: Path) -> TestClient:
    return TestClient(
        gui_app.create_app(tmp_path),
        base_url="http://127.0.0.1",
        client=("127.0.0.1", 49152),
    )


def test_root_serves_dashboard_but_not_python_sources(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(gui_app, "_devices", lambda: [{"id": "cpu", "name": "CPU"}])
    with client_for(tmp_path) as client:
        page = client.get("/")
        assert page.status_code == 200 and page.headers["content-type"].startswith("text/html")
        assert client.get("/app.py").status_code == 404
        state = client.get("/api/state").json()
        assert not state["defaults"]["rvc_enabled"] and state["options"]["rvc_error"]
        assert not state["options"]["rvc_available"]
        assert state["defaults"]["voice_design"]["model_path"] == QWEN_VOICE_DESIGN_MODEL


def test_fish_replay_preserves_seed_and_raw_text_without_reference(tmp_path: Path) -> None:
    config = gui_app._make_config(tmp_path, {"backend": "fish", "model_path": "/untrusted", "max_chars": 50})
    values = {"seed": 2**32 - 1, "temperature": 0.55, "top_p": 1, "repetition_penalty": 1.15}
    generation = gui_app._generation(values, config)
    result = Result("Сирена, 5 минут!", config, bytes(44100), 44100, 1, 1, None, False, generation=generation)
    entry = gui_app._result(result, (None, None))
    assert gui_app._make_config(tmp_path, entry["settings"]) == config
    assert entry["generation"] == values
    export = tomllib.loads(metadata(result).decode())
    assert export["model"]["model_path"] == str(tmp_path / "model/fish-speech/fish-speech-1.5")
    assert export["generation"] == values and export["text"] == result.text
    assert not export["text_preparation"]["external_preparation"] and "reference" not in export["model"]


@pytest.mark.parametrize(
    "field,value",
    [
        ("seed", True),
        ("seed", 2**32),
        ("temperature", 0),
        ("top_p", 1.1),
        ("repetition_penalty", 2),
        ("temperature", float("nan")),
    ],
)
def test_fish_rejects_invalid_sampling_before_loading(tmp_path: Path, field: str, value: float) -> None:
    config = gui_app._make_config(tmp_path, {"backend": "fish"})
    with pytest.raises(ValueError, match=field):
        gui_app._generation({field: value}, config)


def test_voice_design_config_has_no_reference_and_accepts_raw_instruction(tmp_path: Path) -> None:
    config = gui_app._make_config(
        tmp_path,
        {
            "backend": "qwen-voice-design",
            "model_path": "model/qwen-design",
            "instruct": "A quiet, elderly woman speaking clearly.",
            "device": "cuda:0",
            "max_chars": 420,
            "pronunciation": {"domain": "invalid rule", "user": "also invalid"},
        },
    )
    assert isinstance(config, QwenVoiceDesignSettings)
    assert config.instruct == "A quiet, elderly woman speaking clearly."
    assert config.model_path == tmp_path / QWEN_VOICE_DESIGN_MODEL
    assert config.max_chars == 420


def test_voice_design_api_rejects_empty_instruction(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="инструкцию"):
        gui_app._make_config(tmp_path, {"backend": "qwen-voice-design", "instruct": "  "})


def test_rvc_is_default_only_with_local_artifact_and_cuda(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    bridge = tmp_path / "model/rvc/bridge/model.safetensors"
    bridge.parent.mkdir(parents=True)
    bridge.write_bytes(b"bridge")
    bridge.with_suffix(".sha256").write_text(hashlib.sha256(b"bridge").hexdigest(), encoding="ascii")
    voice = tmp_path / "model/rvc/voices/xenia/model.pth"
    voice.parent.mkdir(parents=True)
    voice.write_bytes(b"voice")
    (tmp_path / "model/rvc/config.toml").write_text('default_voice = "xenia"\n', encoding="utf-8")
    monkeypatch.setattr(gui_app, "_devices", lambda: [{"id": "cpu", "name": "CPU"}, {"id": "cuda:0", "name": "GPU"}])
    with client_for(tmp_path) as client:
        state = client.get("/api/state").json()
    defaults = state["defaults"]
    assert state["options"]["rvc_available"]
    assert defaults["rvc_enabled"] and defaults["rvc_voice"] == "xenia"
    assert defaults["device"] == "cuda:0" and defaults["ru_voice"] == "xenia"


def test_history_has_no_source_export_route(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(gui_app, "_devices", lambda: [{"id": "cpu", "name": "CPU"}])
    api = gui_app.create_app(tmp_path)
    with TestClient(api) as client:
        ctl: Controller = api.state.controller
        config = Settings(tmp_path / "ru.pt", device="cuda:0", rvc_voice="xenia")
        ctl._retain(Result("Привет", config, bytes(4800), 24000, 0.1, 0.1, None, False))
        record = client.get("/api/state").json()["history"][0]
        assert record["settings"]["rvc_voice"] == "xenia"
        assert "source_url" not in record


def test_history_serializes_readings_without_model_owner(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(gui_app, "_devices", lambda: [{"id": "cpu", "name": "CPU"}])
    api = gui_app.create_app(tmp_path)
    with TestClient(api) as client:
        ctl: Controller = api.state.controller
        config = Settings(tmp_path / "ru.pt")
        text = "Привет!"
        _, reading = ctl.prepare(text, normalize=False, pronunciation=config.pronunciation)
        ctl._retain(Result(text, config, bytes(4800), 24000, 0.1, 0.1, None, False, reading=reading))
        record = client.get("/api/state").json()["history"][0]
        assert record["reading"] == {"text": text, "corrections": []}


def test_mutations_reject_cross_origin_requests(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(gui_app, "_devices", lambda: [{"id": "cpu", "name": "CPU"}])
    with client_for(tmp_path) as client:
        response = client.post(
            "/api/history/remove", json={"stem": "record"}, headers={"origin": "http://attacker.invalid"}
        )

    assert response.status_code == 403


def test_operations_require_session_and_finish_before_reply(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(gui_app, "_devices", lambda: [{"id": "cpu", "name": "CPU"}])
    with client_for(tmp_path) as client:
        body = {"owner": "test-owner-1", "action": "all", "settings": {"backend": "silero"}}
        response = client.post("/api/operations", json=body, headers={"origin": "http://127.0.0.1"})
        assert response.status_code == 409

        with client.websocket_connect(
            "ws://127.0.0.1/api/session/test-owner-1", headers={"origin": "http://127.0.0.1"}
        ) as socket:
            assert socket.receive_json() == {"type": "ready", "owner": "test-owner-1"}
            socket.send_json({"type": "ping"})
            assert socket.receive_json() == {"type": "pong"}
            for invalid in ("fp16", "FP32", 1, None):
                request = {**body, "settings": {"backend": "silero", "rvc_precision": invalid}}
                assert (
                    client.post("/api/operations", json=request, headers={"origin": "http://127.0.0.1"}).status_code
                    == 422
                )
            response = client.post("/api/operations", json=body, headers={"origin": "http://127.0.0.1"})
            assert response.status_code == 200
            assert response.json() == {"accepted": True, "stem": None}


def test_session_disconnect_cancels_active_operation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(gui_app, "_devices", lambda: [{"id": "cpu", "name": "CPU"}])
    entered = threading.Event()
    release = threading.Event()
    cancelled = threading.Event()
    responses: list[Any] = []
    original_cancel = Controller.cancel

    def execute(self: Controller, attempt: Attempt) -> None:
        entered.set()
        release.wait(timeout=5)

    def cancel(self: Controller, attempt: Attempt) -> None:
        original_cancel(self, attempt)
        cancelled.set()

    monkeypatch.setattr(Controller, "execute", execute)
    monkeypatch.setattr(Controller, "cancel", cancel)
    with client_for(tmp_path) as client:
        with client.websocket_connect(
            "ws://127.0.0.1/api/session/test-owner-2", headers={"origin": "http://127.0.0.1"}
        ) as socket:
            socket.receive_json()
            request = threading.Thread(
                target=lambda: responses.append(
                    client.post(
                        "/api/operations",
                        json={"owner": "test-owner-2", "action": "all", "settings": {"backend": "silero"}},
                        headers={"origin": "http://127.0.0.1"},
                    )
                ),
                daemon=True,
            )
            request.start()
            assert entered.wait(timeout=5)
            socket.close()
            assert cancelled.wait(timeout=5)
            release.set()
            request.join(timeout=5)

    assert not request.is_alive()
    assert responses[0].json() == {"accepted": True, "stem": None}
