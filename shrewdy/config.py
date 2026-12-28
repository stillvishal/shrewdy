from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

DEFAULT_BASE_URL = "http://127.0.0.1:9931"
DEFAULT_MODEL = "Qwen3-4B-Q4_K_M"
DEFAULT_TIMEOUT = 60.0
DEFAULT_LLAMA_PROCESS = "llama.exe"
DEFAULT_DB_DIR_NAME = "Shrewdy"
DEFAULT_DB_FILENAME = "shrewdy.db"
# Backward compatibility for databases created before the rebrand.
LEGACY_DB_DIR_NAME = "Jarvis"
LEGACY_DB_FILENAME = "jarvis.db"
DEFAULT_WAKE_WORD = "hey_shrewdy"
DEFAULT_WAKE_THRESHOLD = 0.5
DEFAULT_STT_MODEL = "base.en"
DEFAULT_PIPER_VOICE_NAME = "en_US-lessac-medium"
DEFAULT_WAKE_SOUND_FILENAME = "wake.wav"
VOICE_DIR = Path(__file__).resolve().parent.parent / "voices"


def _is_windows() -> bool:
    return os.name == "nt"


def is_frozen() -> bool:
    """Return True when running inside a PyInstaller executable."""
    return bool(getattr(sys, "frozen", False))


def _windows_roaming_base() -> Path:
    base = os.environ.get("APPDATA", "").strip()
    if base:
        return Path(base).expanduser()
    return Path.home() / "AppData" / "Roaming"


def _source_data_root() -> Path:
    if _is_windows():
        base = os.environ.get("LOCALAPPDATA", "").strip()
        return (
            Path(base).expanduser()
            if base
            else Path.home() / "AppData" / "Local"
        )
    base = os.environ.get("XDG_DATA_HOME", "").strip()
    return (
        Path(base).expanduser()
        if base
        else Path.home() / ".local" / "share"
    )


def get_data_dir() -> Path:
    """Return the default mutable data directory for Shrewdy."""
    if is_frozen():
        data_dir = _windows_roaming_base() / DEFAULT_DB_DIR_NAME
        data_dir.mkdir(parents=True, exist_ok=True)
        return data_dir
    return _source_data_root() / DEFAULT_DB_DIR_NAME


def get_uploads_dir() -> Path:
    """Return the directory for saved chat attachments."""
    if is_frozen():
        return get_data_dir() / "uploads"
    return Path(tempfile.gettempdir()) / "shrewdy-uploads"


def get_db_path() -> Path:
    override = os.environ.get("SHREWDY_DB_PATH", "").strip()
    if override:
        return Path(override).expanduser()
    data_dir = get_data_dir()
    preferred = data_dir / DEFAULT_DB_FILENAME
    if preferred.is_file():
        return preferred
    if is_frozen():
        legacy_dir = _windows_roaming_base() / LEGACY_DB_DIR_NAME
    else:
        legacy_dir = _source_data_root() / LEGACY_DB_DIR_NAME
    for candidate in (
        data_dir / LEGACY_DB_FILENAME,
        legacy_dir / LEGACY_DB_FILENAME,
    ):
        if candidate.is_file():
            return candidate
    return preferred


def get_llama_process() -> str:
    return os.environ.get("SHREWDY_LLAMA_PROCESS", DEFAULT_LLAMA_PROCESS).strip() or DEFAULT_LLAMA_PROCESS


def get_base_url() -> str:
    return os.environ.get("SHREWDY_BASE_URL", DEFAULT_BASE_URL).strip() or DEFAULT_BASE_URL


def get_model() -> str:
    return os.environ.get("SHREWDY_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL


def get_timeout() -> float:
    raw = os.environ.get("SHREWDY_TIMEOUT")
    if not raw:
        return DEFAULT_TIMEOUT
    try:
        value = float(raw)
    except ValueError:
        return DEFAULT_TIMEOUT
    return value if value > 0 else DEFAULT_TIMEOUT


def get_wake_word() -> str:
    return os.environ.get("SHREWDY_WAKE_WORD", DEFAULT_WAKE_WORD).strip() or DEFAULT_WAKE_WORD


def get_wake_threshold() -> float:
    raw = os.environ.get("SHREWDY_WAKE_THRESHOLD", "").strip()
    if not raw:
        return DEFAULT_WAKE_THRESHOLD
    try:
        value = float(raw)
    except ValueError:
        return DEFAULT_WAKE_THRESHOLD
    return value if 0.0 < value <= 1.0 else DEFAULT_WAKE_THRESHOLD


def get_stt_model() -> str:
    return os.environ.get("SHREWDY_STT_MODEL", DEFAULT_STT_MODEL).strip() or DEFAULT_STT_MODEL


def get_piper_voice_path() -> Path:
    override = os.environ.get("SHREWDY_PIPER_VOICE", "").strip()
    if override:
        return Path(override).expanduser()
    return VOICE_DIR / f"{DEFAULT_PIPER_VOICE_NAME}.onnx"


def get_wake_sound_path() -> Path | None:
    override = os.environ.get("SHREWDY_WAKE_SOUND", "").strip()
    if override:
        return Path(override).expanduser()
    default = VOICE_DIR / DEFAULT_WAKE_SOUND_FILENAME
    return default if default.is_file() else None
