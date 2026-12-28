import sys
import types
from datetime import datetime

import numpy as np
import pytest
from fastapi.testclient import TestClient

import shrewdy.voice.loop as voice_loop
from shrewdy.api import server
from shrewdy.cli import run_turn
from shrewdy.prompt import build_messages, build_system_prompt
from shrewdy.services import ShrewdyServices
from shrewdy.settings import SettingsStore
from shrewdy.storage import (
    DEFAULT_SETTINGS,
    Database,
    get_all_settings,
    get_setting,
    set_setting,
)
from shrewdy.voice.wakeword import WakeWordDetector


class FakeChatClient:
    def __init__(self):
        self.calls = []

    def complete(self, messages, *, tools=None, **kwargs):
        self.calls.append(messages)
        return {"role": "assistant", "content": "Hello."}


class FakeSettingsVoice:
    def __init__(self, active=False):
        self.active = active
        self.reloads = 0
        self.stops = 0
        self.starts = 0

    def status(self):
        return {
            "active": self.active,
            "status": "listening" if self.active else "stopped",
            "error": None,
        }

    def reload(self):
        self.reloads += 1
        return True

    def stop(self):
        self.stops += 1
        self.active = False

    def start(self):
        self.starts += 1
        self.active = True
        return True


class FakeActiveLoop:
    def __init__(self):
        self.starts = 0
        self.stops = 0

    def start_listener(self):
        self.starts += 1

    def stop_listener(self):
        self.stops += 1


def make_services(tmp_path):
    db = Database(tmp_path / "shrewdy.db")
    db.initialize()
    return db, ShrewdyServices.from_database(db)


def test_settings_table_seeds_defaults_and_persists_updates(tmp_path):
    db = Database(tmp_path / "shrewdy.db")
    db.initialize()

    assert db.get_all_settings() == DEFAULT_SETTINGS

    db.set_setting("assistant_name", "Friday")
    assert db.get_setting("assistant_name") == "Friday"
    assert db.get_setting("missing", "fallback") == "fallback"

    reopened = Database(tmp_path / "shrewdy.db")
    reopened.initialize()
    assert reopened.get_setting("assistant_name") == "Friday"

    with reopened.transaction() as connection:
        connection.execute("DELETE FROM settings WHERE key = 'wake_word_model'")
    reopened.initialize()
    assert reopened.get_setting("wake_word_model") == "hey_shrewdy"
    assert reopened.get_setting("assistant_name") == "Friday"


def test_module_setting_helpers_read_and_write_shrewdy_db(tmp_path, monkeypatch):
    path = tmp_path / "shrewdy.db"
    monkeypatch.setenv("SHREWDY_DB_PATH", str(path))

    assert get_setting("assistant_name") == "Shrewdy"
    set_setting("wake_word_threshold", "0.75")

    assert get_setting("wake_word_threshold") == "0.75"
    assert get_all_settings()["assistant_name"] == "Shrewdy"
    assert get_all_settings()["wake_word_threshold"] == "0.75"


def test_settings_store_reads_typed_values(tmp_path):
    db, services = make_services(tmp_path)
    store = services.settings
    assert isinstance(store, SettingsStore)

    assert store.assistant_name() == "Shrewdy"
    assert store.wake_word_model() == "hey_shrewdy"
    assert store.wake_word_threshold() == pytest.approx(0.5)

    store.set_setting("assistant_name", "  Friday  ")
    store.set_setting("wake_word_model", "hey_mycroft")
    store.set_setting("wake_word_threshold", "0.65")

    assert store.assistant_name() == "Friday"
    assert store.wake_word_model() == "hey_mycroft"
    assert store.wake_word_threshold() == pytest.approx(0.65)
    assert db.get_setting("assistant_name") == "  Friday  "


def test_settings_api_get_and_valid_post(tmp_path):
    db, services = make_services(tmp_path)
    voice = FakeSettingsVoice(active=True)
    app = server.create_app(client=object(), services=services, voice=voice)

    with TestClient(app) as client:
        initial = client.get("/api/settings")
        updated = client.post(
            "/api/settings",
            json={
                "assistant_name": "  Friday  ",
                "wake_word_model": "hey_mycroft",
                "wake_word_threshold": 0.65,
            },
        )
        reloaded = client.get("/api/settings")
        assert db.get_setting("assistant_name") == "Friday"
        assert db.get_setting("wake_word_threshold") == "0.65"
        # Wake-word edits reload an active listener; persona-only edits do not.
        assert voice.reloads == 1
        name_only = client.post(
            "/api/settings", json={"assistant_name": "Ada"}
        )

    assert initial.status_code == 200
    initial_json = initial.json()
    assert initial_json["assistant_name"] == "Shrewdy"
    assert initial_json["wake_word_model"] == "hey_shrewdy"
    assert initial_json["wake_word_threshold"] == 0.5
    assert initial_json["model_path"] == ""
    assert initial_json["llama_server_path"] == ""
    assert initial_json["setup_completed"] is False
    assert updated.status_code == 200
    updated_json = updated.json()
    assert updated_json["assistant_name"] == "Friday"
    assert updated_json["wake_word_model"] == "hey_mycroft"
    assert updated_json["wake_word_threshold"] == 0.65
    assert reloaded.json()["assistant_name"] == "Friday"
    assert reloaded.json()["wake_word_model"] == "hey_mycroft"
    assert name_only.json()["assistant_name"] == "Ada"
    assert voice.reloads == 1


def test_settings_api_skips_voice_reload_when_listener_is_inactive(tmp_path):
    _db, services = make_services(tmp_path)
    voice = FakeSettingsVoice(active=False)
    app = server.create_app(client=object(), services=services, voice=voice)

    with TestClient(app) as client:
        response = client.post(
            "/api/settings",
            json={"wake_word_model": "hey_mycroft", "wake_word_threshold": 0.4},
        )

    assert response.status_code == 200
    assert voice.reloads == 0


def test_settings_api_rejects_invalid_values_and_missing_onnx(tmp_path):
    _db, services = make_services(tmp_path)
    app = server.create_app(client=object(), services=services, voice=None)

    with TestClient(app) as client:
        empty_name = client.post("/api/settings", json={"assistant_name": "   "})
        low_threshold = client.post(
            "/api/settings", json={"wake_word_threshold": -0.1}
        )
        high_threshold = client.post(
            "/api/settings", json={"wake_word_threshold": 1.5}
        )
        missing_model = client.post(
            "/api/settings",
            json={"wake_word_model": str(tmp_path / "missing.onnx")},
        )
        still_defaults = client.get("/api/settings")

    assert empty_name.status_code == 422
    assert low_threshold.status_code == 422
    assert high_threshold.status_code == 422
    assert missing_model.status_code == 422
    defaults_json = still_defaults.json()
    assert defaults_json["assistant_name"] == "Shrewdy"
    assert defaults_json["wake_word_model"] == "hey_shrewdy"
    assert defaults_json["wake_word_threshold"] == 0.5
    assert defaults_json["model_path"] == ""
    assert defaults_json["llama_server_path"] == ""
    assert defaults_json["setup_completed"] is False


def test_settings_api_accepts_existing_custom_onnx_model_path(tmp_path):
    _db, services = make_services(tmp_path)
    model_path = tmp_path / "custom_wake.onnx"
    model_path.write_bytes(b"onnx-placeholder")
    app = server.create_app(client=object(), services=services, voice=None)

    with TestClient(app) as client:
        response = client.post(
            "/api/settings",
            json={
                "wake_word_model": str(model_path),
                "wake_word_threshold": 0.0,
            },
        )

    assert response.status_code == 200
    assert response.json()["wake_word_model"] == str(model_path)
    assert response.json()["wake_word_threshold"] == 0.0


def test_settings_api_reloads_active_voice_listener_and_survives_error(tmp_path):
    _db, services = make_services(tmp_path)
    loop = FakeActiveLoop()
    app = server.create_app(
        client=object(),
        services=services,
        voice_loop_factory=lambda: loop,
    )

    with TestClient(app) as client:
        assert client.post("/voice/toggle").json()["active"] is True
        updated = client.post(
            "/api/settings",
            json={"wake_word_model": "hey_mycroft", "wake_word_threshold": 0.7},
        )
        assert loop.starts == 2
        assert loop.stops == 1

    assert updated.status_code == 200
    # TestClient shutdown stops the active listener once more.
    assert loop.stops == 2

    failing_calls = []

    def failing_factory():
        failing_calls.append(1)
        if len(failing_calls) == 1:
            return loop
        raise RuntimeError("wake model unavailable")

    app = server.create_app(
        client=object(),
        services=services,
        voice_loop_factory=failing_factory,
    )
    with TestClient(app) as client:
        assert client.post("/voice/toggle").json()["active"] is True
        result = client.post(
            "/api/settings", json={"wake_word_model": "hey_shrewdy"}
        )
        status = client.get("/voice/status").json()

    assert result.status_code == 200
    assert result.json()["wake_word_model"] == "hey_shrewdy"
    assert status["active"] is False
    assert "wake model unavailable" in status["error"]


def test_system_prompt_uses_custom_assistant_name_each_turn(tmp_path):
    prompt = build_system_prompt(datetime(2026, 12, 25, 12, 0), assistant_name="Friday")
    assert "You are Friday," in prompt
    assert "Stay in character as Friday" in prompt
    assert "You are Shrewdy" not in prompt

    messages = build_messages(
        [], "hello", now=datetime(2026, 12, 25, 12, 0), assistant_name="Ada"
    )
    assert "You are Ada," in messages[0]["content"]

    _db, services = make_services(tmp_path)
    services.settings.set_setting("assistant_name", "Friday")
    client = FakeChatClient()

    run_turn(client, [], "hi", services=services)
    assert "You are Friday," in client.calls[0][0]["content"]

    services.settings.set_setting("assistant_name", "Ada")
    run_turn(client, [], "hi again", services=services)
    assert "You are Ada," in client.calls[1][0]["content"]
    assert "You are Friday," not in client.calls[1][0]["content"]


def test_voice_loop_build_reads_wake_word_settings(tmp_path, monkeypatch):
    _db, services = make_services(tmp_path)
    services.settings.set_setting("wake_word_model", "hey_mycroft")
    services.settings.set_setting("wake_word_threshold", "0.42")
    captured = {}

    def fake_create_voice_loop(client, **kwargs):
        captured.update(kwargs)
        return object()

    monkeypatch.setattr(server, "create_voice_loop", fake_create_voice_loop)
    app = server.create_app(client=object(), services=services)

    loop = app.state.shrewdy._build_voice_loop()

    assert loop is not None
    assert captured["wake_word"] == "hey_mycroft"
    assert captured["wake_threshold"] == pytest.approx(0.42)


def test_create_voice_loop_reads_settings_for_detector(monkeypatch):
    class DummyCapture:
        pass

    class DummyTranscriber:
        def __init__(self, model):
            self.model = model

    class DummySpeaker:
        def __init__(self, path):
            self.path = path

    class DummySettings:
        def wake_word_model(self):
            return "hey_mycroft"

        def wake_word_threshold(self):
            return 0.35

    monkeypatch.setattr(voice_loop, "AudioCapture", DummyCapture)
    monkeypatch.setattr(voice_loop, "WhisperTranscriber", DummyTranscriber)
    monkeypatch.setattr(voice_loop, "PiperSpeaker", DummySpeaker)

    loop = voice_loop.create_voice_loop(object(), settings=DummySettings())

    assert loop.detector.wake_phrase == "hey_mycroft"
    assert loop.detector.threshold == pytest.approx(0.35)


class FakeWakeModel:
    def __init__(self):
        self.predictions = [{"hey_shrewdy": 0.9}, {"hey_mycroft": 0.9}]

    def predict(self, chunk):
        return self.predictions.pop(0)


def test_wakeword_detector_reads_settings_and_reloads_cleanly(tmp_path):
    db, _services = make_services(tmp_path)
    store = SettingsStore(db)
    store.set_setting("wake_word_model", "hey_mycroft")
    store.set_setting("wake_word_threshold", "0.8")

    loaded = []
    model = FakeWakeModel()

    def factory(phrase):
        loaded.append(phrase)
        return model

    detector = WakeWordDetector.from_settings(store, model_factory=factory)
    assert detector.wake_phrase == "hey_mycroft"
    assert detector.threshold == pytest.approx(0.8)
    assert detector.is_wake(np.zeros(1280, dtype=np.int16)) is True
    assert loaded == ["hey_mycroft"]

    detector.reload("hey_shrewdy", threshold=0.95)
    assert detector.wake_phrase == "hey_shrewdy"
    assert detector.threshold == pytest.approx(0.95)
    assert detector.is_wake(np.zeros(1280, dtype=np.int16)) is False
    assert loaded == ["hey_mycroft", "hey_shrewdy"]


def test_wakeword_detector_supports_custom_onnx_path(tmp_path, monkeypatch):
    model_path = tmp_path / "custom_wake.onnx"
    model_path.write_bytes(b"onnx-placeholder")
    captured = []

    class FakeOpenWakeWordModel:
        def __init__(self, *, wakeword_models, inference_framework):
            captured.append((list(wakeword_models), inference_framework))

        def predict(self, chunk):
            return {"custom_wake": 0.95}

    openwakeword_module = types.ModuleType("openwakeword")
    openwakeword_module.utils = types.SimpleNamespace(
        download_models=lambda: None
    )
    model_module = types.ModuleType("openwakeword.model")
    model_module.Model = FakeOpenWakeWordModel
    monkeypatch.setitem(sys.modules, "openwakeword", openwakeword_module)
    monkeypatch.setitem(sys.modules, "openwakeword.model", model_module)

    detector = WakeWordDetector(str(model_path), threshold=0.5)
    assert detector.is_wake(np.zeros(1280, dtype=np.int16)) is True
    assert captured == [([str(model_path)], "onnx")]

    missing = WakeWordDetector(str(tmp_path / "missing.onnx"))
    with pytest.raises(Exception, match="not found"):
        missing.is_wake(np.zeros(1280, dtype=np.int16))


def test_settings_new_defaults_seed_only_when_missing(tmp_path):
    db = Database(tmp_path / "shrewdy.db")
    db.initialize()

    defaults = db.get_all_settings()
    assert defaults["model_path"] == ""
    assert defaults["llama_server_path"] == ""
    assert defaults["setup_completed"] == "false"

    db.set_setting("model_path", str(tmp_path / "custom.gguf"))
    db.set_setting("setup_completed", "true")
    db.initialize()
    assert db.get_setting("model_path") == str(tmp_path / "custom.gguf")
    assert db.get_setting("setup_completed") == "true"
    assert db.get_setting("llama_server_path") == ""


def test_settings_api_validates_model_and_llama_paths(tmp_path):
    _db, services = make_services(tmp_path)
    app = server.create_app(client=object(), services=services, voice=None)
    gguf = tmp_path / "model.gguf"
    gguf.write_bytes(b"gguf")
    wrong_ext = tmp_path / "model.bin"
    wrong_ext.write_bytes(b"bin")
    llama_exe = tmp_path / "llama-server.exe"
    llama_exe.write_bytes(b"exe")

    with TestClient(app) as client:
        missing_model = client.post(
            "/api/settings", json={"model_path": str(tmp_path / "missing.gguf")}
        )
        non_gguf = client.post(
            "/api/settings", json={"model_path": str(wrong_ext)}
        )
        missing_llama = client.post(
            "/api/settings",
            json={"llama_server_path": str(tmp_path / "missing.exe")},
        )
        valid = client.post(
            "/api/settings",
            json={
                "model_path": str(gguf),
                "llama_server_path": str(llama_exe),
                "setup_completed": True,
            },
        )
        cleared = client.post(
            "/api/settings", json={"model_path": "", "llama_server_path": ""}
        )

    assert missing_model.status_code == 422
    assert non_gguf.status_code == 422
    assert missing_llama.status_code == 422
    assert valid.status_code == 200
    assert valid.json()["model_path"] == str(gguf)
    assert valid.json()["llama_server_path"] == str(llama_exe)
    assert valid.json()["setup_completed"] is True
    assert valid.json()["restart_required"] is True
    assert cleared.status_code == 200
    assert cleared.json()["model_path"] == ""
    assert cleared.json()["restart_required"] is True


def test_model_path_resolution_prefers_db_setting_over_env(tmp_path, monkeypatch):
    import shrewdy.desktop as desktop

    db = Database(tmp_path / "shrewdy.db")
    db.initialize()
    db_gguf = tmp_path / "from-db.gguf"
    db_gguf.write_bytes(b"gguf")
    env_gguf = tmp_path / "from-env.gguf"
    env_gguf.write_bytes(b"gguf")
    db.set_setting("model_path", str(db_gguf))
    llama_exe = tmp_path / "llama-server.exe"
    llama_exe.write_bytes(b"exe")
    db.set_setting("llama_server_path", str(llama_exe))

    monkeypatch.setenv("SHREWDY_DB_PATH", str(tmp_path / "shrewdy.db"))
    monkeypatch.setenv("SHREWDY_MODEL_PATH", str(env_gguf))
    monkeypatch.setattr(desktop, "is_port_listening", lambda: False)
    spawned = []

    class FakeProcess:
        pid = 1234

    def fake_popen(args, **kwargs):
        spawned.append(list(args))
        return FakeProcess()

    monkeypatch.setattr(desktop.subprocess, "Popen", fake_popen)

    process = desktop.maybe_start_llama_server(
        log_path=tmp_path / "gui.log"
    )

    assert process is not None
    assert spawned and spawned[0][0] == str(llama_exe)
    assert str(db_gguf) in spawned[0]
    assert str(env_gguf) not in spawned[0]

    # An explicit DB setting wins over PATH discovery as well.
    command = desktop.find_llama_command({"llama_server_path": str(llama_exe)})
    assert command == [str(llama_exe)]


def test_model_path_falls_back_to_env_when_db_setting_empty(tmp_path, monkeypatch):
    import shrewdy.desktop as desktop

    db = Database(tmp_path / "shrewdy.db")
    db.initialize()
    env_gguf = tmp_path / "from-env.gguf"
    env_gguf.write_bytes(b"gguf")
    fake_llama = tmp_path / "llama"
    fake_llama.write_bytes(b"bin")

    monkeypatch.setenv("SHREWDY_DB_PATH", str(tmp_path / "shrewdy.db"))
    monkeypatch.setenv("SHREWDY_MODEL_PATH", str(env_gguf))
    monkeypatch.setattr(desktop, "is_port_listening", lambda: False)
    monkeypatch.setattr(
        desktop.shutil,
        "which",
        lambda name: str(fake_llama) if name == "llama-server" else None,
    )
    spawned = []

    class FakeProcess:
        pid = 1234

    def fake_popen(args, **kwargs):
        spawned.append(list(args))
        return FakeProcess()

    monkeypatch.setattr(desktop.subprocess, "Popen", fake_popen)

    assert desktop.maybe_start_llama_server(log_path=tmp_path / "gui.log")
    assert spawned[0][:2] == [str(fake_llama), "-m"]
    assert str(env_gguf) in spawned[0]


def test_browse_file_endpoint_handles_headless_environment_gracefully(
    tmp_path, monkeypatch
):
    _db, services = make_services(tmp_path)
    app = server.create_app(client=object(), services=services, voice=None)

    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    monkeypatch.setattr(server.os, "name", "posix")

    with TestClient(app) as client:
        cancelled = client.post("/api/browse-file", json={"type": "gguf"})
        invalid = client.post("/api/browse-file", json={"type": "txt"})

    assert cancelled.status_code == 200
    assert cancelled.json()["path"] is None
    assert invalid.status_code == 422

    # Dialog exceptions (for example missing tkinter) are swallowed.
    def broken_dialog(_filter_type):
        raise RuntimeError("no display")

    monkeypatch.setattr(server, "_browse_file_dialog", broken_dialog)
    with TestClient(app) as client:
        failed = client.post("/api/browse-file", json={"type": "exe"})
    assert failed.status_code == 200
    assert failed.json()["path"] is None


def test_browse_file_endpoint_returns_selected_path(tmp_path, monkeypatch):
    _db, services = make_services(tmp_path)
    app = server.create_app(client=object(), services=services, voice=None)
    selected = tmp_path / "model.gguf"
    selected.write_bytes(b"gguf")
    monkeypatch.setattr(
        server, "_browse_file_dialog", lambda _filter_type: str(selected)
    )

    with TestClient(app) as client:
        response = client.post("/api/browse-file", json={"type": "gguf"})

    assert response.status_code == 200
    assert response.json()["path"] == str(selected)


def test_settings_avatar_and_icon_fields_persist_via_api(tmp_path):
    _db, services = make_services(tmp_path)
    icon = tmp_path / "custom.ico"
    icon.write_bytes(b"ico")
    avatar_dir = tmp_path / "avatars"
    avatar_dir.mkdir()
    idle = avatar_dir / "idle.png"
    idle.write_bytes(b"idle")
    typing = avatar_dir / "typing.webp"
    typing.write_bytes(b"typing")
    app = server.create_app(client=object(), services=services, voice=None)

    payload = {
        "window_icon_path": str(icon),
        "avatar_mode": "photo",
        "avatar_dir": str(avatar_dir),
        "avatar_idle_path": str(idle),
        "avatar_typing_path": str(typing),
    }
    with TestClient(app) as client:
        saved = client.post("/api/settings", json=payload)
        loaded = client.get("/api/settings")

    assert saved.status_code == 200
    saved_json = saved.json()
    assert saved_json["window_icon_path"] == str(icon)
    assert saved_json["avatar_mode"] == "photo"
    assert saved_json["avatar_dir"] == str(avatar_dir)
    assert saved_json["avatar_idle_path"] == str(idle)
    assert saved_json["avatar_typing_path"] == str(typing)
    assert loaded.status_code == 200
    loaded_json = loaded.json()
    for key, value in payload.items():
        assert loaded_json[key] == value

    store = services.settings
    assert store.window_icon_path() == str(icon)
    assert store.avatar_mode() == "photo"
    assert store.avatar_dir() == str(avatar_dir)
    assert store.avatar_idle_path() == str(idle)
    assert store.avatar_typing_path() == str(typing)
    assert store.resolve_icon_file() == icon
    assert store.resolve_avatar_asset("idle") == idle
    assert store.resolve_avatar_asset("typing") == typing


def test_avatar_auto_detection_and_photo_single_fallback(tmp_path):
    from shrewdy.settings import resolve_avatar_asset

    avatar_dir = tmp_path / "avatars"
    avatar_dir.mkdir()
    idle = avatar_dir / "idle.gif"
    idle.write_bytes(b"gif")
    typing = avatar_dir / "typing.png"
    typing.write_bytes(b"png")

    assert resolve_avatar_asset("idle", avatar_dir=avatar_dir) == idle
    assert resolve_avatar_asset("typing", avatar_dir=avatar_dir) == typing

    custom_idle = tmp_path / "custom_idle.svg"
    custom_idle.write_text("<svg></svg>", encoding="utf-8")
    assert (
        resolve_avatar_asset("idle", idle_path=custom_idle, avatar_dir=avatar_dir)
        == custom_idle
    )

    photos = tmp_path / "photos"
    photos.mkdir()
    portrait = photos / "portrait.jpg"
    portrait.write_bytes(b"jpg")
    assert resolve_avatar_asset("idle", mode="photo", avatar_dir=photos) == portrait
    assert resolve_avatar_asset("typing", mode="photo", avatar_dir=photos) == portrait

    invalid = tmp_path / "invalid"
    invalid.mkdir()
    (invalid / "idle.txt").write_text("nope", encoding="utf-8")
    assert resolve_avatar_asset("idle", avatar_dir=invalid) is None


def test_settings_api_rejects_invalid_icon_and_avatar_settings(tmp_path):
    _db, services = make_services(tmp_path)
    app = server.create_app(client=object(), services=services, voice=None)
    bad_icon = tmp_path / "icon.bmp"
    bad_icon.write_bytes(b"bmp")
    bad_avatar = tmp_path / "avatar.txt"
    bad_avatar.write_text("nope", encoding="utf-8")

    with TestClient(app) as client:
        wrong_icon_ext = client.post(
            "/api/settings", json={"window_icon_path": str(bad_icon)}
        )
        missing_icon = client.post(
            "/api/settings",
            json={"window_icon_path": str(tmp_path / "missing.ico")},
        )
        bad_mode = client.post(
            "/api/settings", json={"avatar_mode": "video"}
        )
        missing_dir = client.post(
            "/api/settings",
            json={"avatar_dir": str(tmp_path / "missing-dir")},
        )
        wrong_avatar_ext = client.post(
            "/api/settings", json={"avatar_idle_path": str(bad_avatar)}
        )
        missing_avatar = client.post(
            "/api/settings",
            json={"avatar_typing_path": str(tmp_path / "missing.png")},
        )

    assert wrong_icon_ext.status_code == 422
    assert missing_icon.status_code == 422
    assert bad_mode.status_code == 422
    assert missing_dir.status_code == 422
    assert wrong_avatar_ext.status_code == 422
    assert missing_avatar.status_code == 422


def test_custom_asset_endpoints_serve_valid_files_and_reject_unsafe_ones(
    tmp_path,
):
    _db, services = make_services(tmp_path)
    icon = tmp_path / "icon.png"
    icon.write_bytes(b"PNGDATA")
    idle = tmp_path / "idle.gif"
    idle.write_bytes(b"GIFDATA")
    typing = tmp_path / "typing.svg"
    typing.write_text("<svg></svg>", encoding="utf-8")
    services.settings.set_setting("window_icon_path", str(icon))
    services.settings.set_setting("avatar_idle_path", str(idle))
    services.settings.set_setting("avatar_typing_path", str(typing))
    app = server.create_app(client=object(), services=services, voice=None)

    with TestClient(app) as client:
        idle_response = client.get("/assets/custom-avatar?kind=idle")
        typing_response = client.get("/assets/custom-avatar?kind=typing")
        icon_response = client.get("/assets/custom-icon")
        bad_kind = client.get("/assets/custom-avatar?kind=other")

        services.settings.set_setting(
            "avatar_typing_path", str(tmp_path / "bad.txt")
        )
        (tmp_path / "bad.txt").write_text("nope", encoding="utf-8")
        invalid_ext = client.get("/assets/custom-avatar?kind=typing")

        services.settings.set_setting(
            "avatar_typing_path", str(tmp_path / "missing.png")
        )
        missing_avatar = client.get("/assets/custom-avatar?kind=typing")

        services.settings.set_setting(
            "window_icon_path", str(tmp_path / "icon.txt")
        )
        (tmp_path / "icon.txt").write_text("nope", encoding="utf-8")
        invalid_icon = client.get("/assets/custom-icon")

        services.settings.set_setting("window_icon_path", "")
        missing_icon = client.get("/assets/custom-icon")

    assert idle_response.status_code == 200
    assert idle_response.content == b"GIFDATA"
    assert typing_response.status_code == 200
    assert typing_response.text == "<svg></svg>"
    assert icon_response.status_code == 200
    assert icon_response.content == b"PNGDATA"
    assert bad_kind.status_code == 400
    assert invalid_ext.status_code == 404
    assert missing_avatar.status_code == 404
    assert invalid_icon.status_code == 404
    assert missing_icon.status_code == 404


def test_backend_settings_default_to_local_and_persist_masked_key(tmp_path):
    from shrewdy.settings import API_KEY_MASK, is_masked_api_key


    db, services = make_services(tmp_path)
    store = services.settings
    assert db.get_setting("backend_mode") == "local"
    assert db.get_setting("api_base_url") == ""
    assert db.get_setting("api_key") == ""
    assert db.get_setting("api_model") == ""
    assert store.backend_mode() == "local"
    assert store.api_base_url() == ""
    assert store.api_key() == ""
    assert store.api_model() == ""
    assert store.as_dict()["api_key"] == ""

    store.set_setting("backend_mode", "cloud")
    store.set_setting("api_base_url", " https://api.openai.com/v1/ ")
    store.set_setting("api_key", " sk-secret-123 ")
    store.set_setting("api_model", " gpt-4o-mini ")

    assert store.backend_mode() == "cloud"
    assert store.api_base_url() == "https://api.openai.com/v1"
    assert store.api_key() == "sk-secret-123"
    assert store.api_model() == "gpt-4o-mini"
    payload = store.as_dict()
    assert payload["backend_mode"] == "cloud"
    assert payload["api_base_url"] == "https://api.openai.com/v1"
    assert payload["api_key"] == API_KEY_MASK
    assert "sk-secret-123" not in str(payload)
    assert payload["api_model"] == "gpt-4o-mini"

    reopened = Database(tmp_path / "shrewdy.db")
    reopened.initialize()
    reloaded = SettingsStore(reopened)
    assert reloaded.backend_mode() == "cloud"
    assert reloaded.api_key() == "sk-secret-123"
    assert is_masked_api_key(API_KEY_MASK) is True
    assert is_masked_api_key("") is True
    assert is_masked_api_key("•" * 8) is True
    assert is_masked_api_key("sk-new") is False


def test_settings_api_masks_api_key_and_preserves_it_on_blank_update(tmp_path):
    db, services = make_services(tmp_path)
    app = server.create_app(client=object(), services=services, voice=None)

    with TestClient(app) as client:
        initial = client.get("/api/settings")
        saved = client.post(
            "/api/settings",
            json={
                "backend_mode": "cloud",
                "api_base_url": " https://openrouter.ai/api/v1/ ",
                "api_key": " sk-or-secret ",
                "api_model": " openai/gpt-4o-mini ",
            },
        )
        assert db.get_setting("api_key") == "sk-or-secret"
        masked = client.get("/api/settings")
        blank_key = client.post(
            "/api/settings",
            json={
                "backend_mode": "cloud",
                "api_key": "",
                "api_model": "openai/gpt-4.1-mini",
            },
        )
        assert db.get_setting("api_key") == "sk-or-secret"
        masked_key = client.post(
            "/api/settings",
            json={"api_key": "********"},
        )
        assert db.get_setting("api_key") == "sk-or-secret"
        replaced_key = client.post(
            "/api/settings",
            json={"api_key": "sk-or-new-key"},
        )
        assert db.get_setting("api_key") == "sk-or-new-key"
        local = client.post(
            "/api/settings",
            json={"backend_mode": "local"},
        )

    assert initial.status_code == 200
    initial_json = initial.json()
    assert initial_json["backend_mode"] == "local"
    assert initial_json["api_base_url"] == ""
    assert initial_json["api_key"] == ""
    assert initial_json["api_model"] == ""

    assert saved.status_code == 200
    saved_json = saved.json()
    assert saved_json["backend_mode"] == "cloud"
    assert saved_json["api_base_url"] == "https://openrouter.ai/api/v1"
    assert saved_json["api_key"] == "********"
    assert saved_json["api_model"] == "openai/gpt-4o-mini"
    assert masked.json()["api_key"] == "********"

    assert blank_key.status_code == 200
    assert blank_key.json()["api_key"] == "********"
    assert db.get_setting("api_model") == "openai/gpt-4.1-mini"

    assert masked_key.status_code == 200

    assert replaced_key.status_code == 200
    assert replaced_key.json()["api_key"] == "********"

    assert local.status_code == 200
    assert local.json()["backend_mode"] == "local"
    assert db.get_setting("api_key") == "sk-or-new-key"


def test_settings_api_rejects_invalid_backend_mode_and_base_url(tmp_path):
    db, services = make_services(tmp_path)
    app = server.create_app(client=object(), services=services, voice=None)

    with TestClient(app) as client:
        invalid_mode = client.post(
            "/api/settings", json={"backend_mode": "quantum"}
        )
        missing_scheme = client.post(
            "/api/settings", json={"api_base_url": "api.openai.com/v1"}
        )
        bad_scheme = client.post(
            "/api/settings", json={"api_base_url": "ftp://example.com/v1"}
        )
        still_local = client.get("/api/settings")

    assert invalid_mode.status_code == 422
    assert missing_scheme.status_code == 422
    assert bad_scheme.status_code == 422
    assert db.get_setting("backend_mode") == "local"
    assert db.get_setting("api_base_url") == ""
    assert still_local.json()["backend_mode"] == "local"


def test_maybe_start_llama_server_skips_cloud_mode(tmp_path, monkeypatch):
    import shrewdy.desktop as desktop

    log_file = tmp_path / "gui.log"
    calls = []
    monkeypatch.setattr(
        desktop, "is_port_listening", lambda: calls.append("probe") or False
    )
    monkeypatch.setattr(
        desktop.subprocess,
        "Popen",
        lambda *args, **kwargs: calls.append("spawn"),
    )

    process = desktop.maybe_start_llama_server(
        log_path=log_file,
        settings={"backend_mode": "cloud", "model_path": str(tmp_path / "m.gguf")},
    )

    assert process is None
    assert calls == []
    assert "Cloud API mode enabled" in log_file.read_text(encoding="utf-8")
    assert "skipped llama-server auto-start" in log_file.read_text(
        encoding="utf-8"
    )
