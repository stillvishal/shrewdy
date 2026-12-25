from __future__ import annotations

import os
from pathlib import Path

DEFAULT_BASE_URL = "http://localhost:9931"
DEFAULT_MODEL = "Qwen3-4B-Q4_K_M"
DEFAULT_TIMEOUT = 60.0
DEFAULT_LLAMA_PROCESS = "llama.exe"
DEFAULT_DB_DIR_NAME = "Jarvis"
DEFAULT_DB_FILENAME = "jarvis.db"


def _is_windows() -> bool:
    return os.name == "nt"


def get_db_path() -> Path:
    override = os.environ.get("JARVIS_DB_PATH", "").strip()
    if override:
        return Path(override).expanduser()
    if _is_windows():
        base = os.environ.get("LOCALAPPDATA", "").strip()
        root = Path(base).expanduser() if base else Path.home() / "AppData" / "Local"
    else:
        base = os.environ.get("XDG_DATA_HOME", "").strip()
        root = (
            Path(base).expanduser()
            if base
            else Path.home() / ".local" / "share"
        )
    return root / DEFAULT_DB_DIR_NAME / DEFAULT_DB_FILENAME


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
