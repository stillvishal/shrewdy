import pytest

from jarvis import config

ENV_VARS = (
    "JARVIS_BASE_URL",
    "JARVIS_MODEL",
    "JARVIS_TIMEOUT",
    "JARVIS_LLAMA_PROCESS",
    "JARVIS_DB_PATH",
    "JARVIS_WAKE_SOUND",
)


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for var in ENV_VARS:
        monkeypatch.delenv(var, raising=False)


def test_defaults():
    assert config.get_base_url() == config.DEFAULT_BASE_URL == "http://127.0.0.1:9931"
    assert config.get_model() == config.DEFAULT_MODEL == "Qwen3-4B-Q4_K_M"
    assert config.get_timeout() == config.DEFAULT_TIMEOUT == 60.0
    assert config.get_llama_process() == config.DEFAULT_LLAMA_PROCESS == "llama.exe"


def test_env_overrides(monkeypatch):
    monkeypatch.setenv("JARVIS_BASE_URL", " http://127.0.0.1:8080 ")
    monkeypatch.setenv("JARVIS_MODEL", "custom-model")
    monkeypatch.setenv("JARVIS_TIMEOUT", "12.5")

    assert config.get_base_url() == "http://127.0.0.1:8080"
    assert config.get_model() == "custom-model"
    assert config.get_timeout() == 12.5


def test_blank_base_url_and_model_fall_back(monkeypatch):
    monkeypatch.setenv("JARVIS_BASE_URL", "   ")
    monkeypatch.setenv("JARVIS_MODEL", "")

    assert config.get_base_url() == config.DEFAULT_BASE_URL
    assert config.get_model() == config.DEFAULT_MODEL


@pytest.mark.parametrize("raw", ["", "abc", "0", "-5"])
def test_invalid_timeout_falls_back(monkeypatch, raw):
    monkeypatch.setenv("JARVIS_TIMEOUT", raw)

    assert config.get_timeout() == config.DEFAULT_TIMEOUT


def test_llama_process_env_override_and_blank_fallback(monkeypatch):
    monkeypatch.setenv("JARVIS_LLAMA_PROCESS", " llama-server.exe ")
    assert config.get_llama_process() == "llama-server.exe"

    monkeypatch.setenv("JARVIS_LLAMA_PROCESS", "   ")
    assert config.get_llama_process() == config.DEFAULT_LLAMA_PROCESS


def test_db_path_env_override(monkeypatch, tmp_path):
    target = tmp_path / "custom" / "jarvis.db"
    monkeypatch.setenv("JARVIS_DB_PATH", f"  {target}  ")

    assert config.get_db_path() == target


def test_db_path_windows_uses_localappdata(monkeypatch, tmp_path):
    local_app_data = tmp_path / "LocalAppData"
    monkeypatch.setattr(config, "_is_windows", lambda: True)
    monkeypatch.setenv("LOCALAPPDATA", str(local_app_data))

    assert config.get_db_path() == local_app_data / "Jarvis" / "jarvis.db"


def test_db_path_windows_without_localappdata_falls_back(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "_is_windows", lambda: True)
    monkeypatch.delenv("LOCALAPPDATA", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))

    assert (
        config.get_db_path()
        == tmp_path / "AppData" / "Local" / "Jarvis" / "jarvis.db"
    )


def test_db_path_non_windows_uses_xdg_data_home(monkeypatch, tmp_path):
    xdg = tmp_path / "xdg"
    monkeypatch.setattr(config, "_is_windows", lambda: False)
    monkeypatch.setenv("XDG_DATA_HOME", str(xdg))

    assert config.get_db_path() == xdg / "Jarvis" / "jarvis.db"


def test_db_path_blank_override_falls_through(monkeypatch, tmp_path):
    xdg = tmp_path / "xdg"
    monkeypatch.setattr(config, "_is_windows", lambda: False)
    monkeypatch.setenv("XDG_DATA_HOME", str(xdg))
    monkeypatch.setenv("JARVIS_DB_PATH", "   ")

    assert config.get_db_path() == xdg / "Jarvis" / "jarvis.db"


def test_wake_sound_path_env_override(monkeypatch, tmp_path):
    target = tmp_path / "custom-wake.mp3"
    monkeypatch.setenv("JARVIS_WAKE_SOUND", f"  {target}  ")

    assert config.get_wake_sound_path() == target


def test_wake_sound_path_defaults_to_existing_voices_wake_wav(monkeypatch, tmp_path):
    voice_dir = tmp_path / "voices"
    voice_dir.mkdir()
    default = voice_dir / "wake.wav"
    default.write_bytes(b"RIFF")
    monkeypatch.setattr(config, "VOICE_DIR", voice_dir)

    assert config.get_wake_sound_path() == default


def test_wake_sound_path_none_when_default_missing(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "VOICE_DIR", tmp_path / "missing-voices")

    assert config.get_wake_sound_path() is None
