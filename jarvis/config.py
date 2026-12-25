from __future__ import annotations

import os

DEFAULT_BASE_URL = "http://localhost:9931"
DEFAULT_MODEL = "Qwen3-4B-Q4_K_M"
DEFAULT_TIMEOUT = 60.0
DEFAULT_LLAMA_PROCESS = "llama.exe"


def get_llama_process() -> str:
    return os.environ.get("JARVIS_LLAMA_PROCESS", DEFAULT_LLAMA_PROCESS).strip() or DEFAULT_LLAMA_PROCESS


def get_base_url() -> str:
    return os.environ.get("JARVIS_BASE_URL", DEFAULT_BASE_URL).strip() or DEFAULT_BASE_URL


def get_model() -> str:
    return os.environ.get("JARVIS_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL


def get_timeout() -> float:
    raw = os.environ.get("JARVIS_TIMEOUT")
    if not raw:
        return DEFAULT_TIMEOUT
    try:
        value = float(raw)
    except ValueError:
        return DEFAULT_TIMEOUT
    return value if value > 0 else DEFAULT_TIMEOUT
