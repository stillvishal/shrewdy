import sys
import types
from datetime import datetime

import numpy as np
import pytest
from fastapi.testclient import TestClient

import jarvis.voice.loop as voice_loop
from jarvis.api import server
from jarvis.cli import run_turn
from jarvis.prompt import build_messages, build_system_prompt
from jarvis.services import JarvisServices
from jarvis.settings import SettingsStore
from jarvis.storage import (
    DEFAULT_SETTINGS,
    Database,
    get_all_settings,
    get_setting,
    set_setting,
)
from jarvis.voice.wakeword import WakeWordDetector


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
    db = Database(tmp_path / "jarvis.db")
    db.initialize()
    return db, JarvisServices.from_database(db)


def test_settings_table_seeds_defaults_and_persists_updates(tmp_path):
    db = Database(tmp_path / "jarvis.db")
    db.initialize()

    assert db.get_all_settings() == DEFAULT_SETTINGS

    db.set_setting("assistant_name", "Friday")
    assert db.get_setting("assistant_name") == "Friday"
    assert db.get_setting("missing", "fallback") == "fallback"

    reopened = Database(tmp_path / "jarvis.db")
    reopened.initialize()
    assert reopened.get_setting("assistant_name") == "Friday"

    with reopened.transaction() as connection:
        connection.execute("DELETE FROM settings WHERE key = 'wake_word_model'")
    reopened.initialize()
    assert reopened.get_setting("wake_word_model") == "hey_jarvis"
    assert reopened.get_setting("assistant_name") == "Friday"


def test_module_setting_helpers_read_and_write_jarvis_db(tmp_path, monkeypatch):
    path = tmp_path / "jarvis.db"
    monkeypatch.setenv("JARVIS_DB_PATH", str(path))

    assert get_setting("assistant_name") == "Jarvis"
    set_setting("wake_word_threshold", "0.75")

    assert get_setting("wake_word_threshold") == "0.75"
    assert get_all_settings()["assistant_name"] == "Jarvis"
    assert get_all_settings()["wake_word_threshold"] == "0.75"


def test_settings_store_reads_typed_values(tmp_path):
    db, services = make_services(tmp_path)
    store = services.settings
    assert isinstance(store, SettingsStore)

    assert store.assistant_name() == "Jarvis"
    assert store.wake_word_model() == "hey_jarvis"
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
    assert initial_json["assistant_name"] == "Jarvis"
    assert initial_json["wake_word_model"] == "hey_jarvis"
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
    assert defaults_json["assistant_name"] == "Jarvis"
    assert defaults_json["wake_word_model"] == "hey_jarvis"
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
            "/api/settings", json={"wake_word_model": "hey_jarvis"}
        )
        status = client.get("/voice/status").json()

    assert result.status_code == 200
    assert result.json()["wake_word_model"] == "hey_jarvis"
    assert status["active"] is False
    assert "wake model unavailable" in status["error"]


def test_system_prompt_uses_custom_assistant_name_each_turn(tmp_path):
    prompt = build_system_prompt(datetime(2026, 12, 25, 12, 0), assistant_name="Friday")
    assert "You are Friday," in prompt
    assert "Stay in character as Friday" in prompt
    assert "You are Jarvis" not in prompt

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

    loop = app.state.jarvis._build_voice_loop()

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
        self.predictions = [{"hey_jarvis": 0.9}, {"hey_mycroft": 0.9}]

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

    detector.reload("hey_jarvis", threshold=0.95)
    assert detector.wake_phrase == "hey_jarvis"
    assert detector.threshold == pytest.approx(0.95)
    assert detector.is_wake(np.zeros(1280, dtype=np.int16)) is False
    assert loaded == ["hey_mycroft", "hey_jarvis"]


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
    db = Database(tmp_path / "jarvis.db")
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
    import jarvis.desktop as desktop

    db = Database(tmp_path / "jarvis.db")
    db.initialize()
    db_gguf = tmp_path / "from-db.gguf"
    db_gguf.write_bytes(b"gguf")
    env_gguf = tmp_path / "from-env.gguf"
    env_gguf.write_bytes(b"gguf")
    db.set_setting("model_path", str(db_gguf))
    llama_exe = tmp_path / "llama-server.exe"
    llama_exe.write_bytes(b"exe")
    db.set_setting("llama_server_path", str(llama_exe))

    monkeypatch.setenv("JARVIS_DB_PATH", str(tmp_path / "jarvis.db"))
    monkeypatch.setenv("JARVIS_MODEL_PATH", str(env_gguf))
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
    import jarvis.desktop as desktop

    db = Database(tmp_path / "jarvis.db")
    db.initialize()
    env_gguf = tmp_path / "from-env.gguf"
    env_gguf.write_bytes(b"gguf")
    fake_llama = tmp_path / "llama"
    fake_llama.write_bytes(b"bin")

    monkeypatch.setenv("JARVIS_DB_PATH", str(tmp_path / "jarvis.db"))
    monkeypatch.setenv("JARVIS_MODEL_PATH", str(env_gguf))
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
