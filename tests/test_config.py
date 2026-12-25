import pytest

from jarvis import config

ENV_VARS = (
    "JARVIS_BASE_URL",
    "JARVIS_MODEL",
    "JARVIS_TIMEOUT",
    "JARVIS_LLAMA_PROCESS",
)


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for var in ENV_VARS:
        monkeypatch.delenv(var, raising=False)


def test_defaults():
    assert config.get_base_url() == config.DEFAULT_BASE_URL == "http://localhost:9931"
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
