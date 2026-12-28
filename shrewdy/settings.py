"""Runtime settings stored in the ``settings`` table of ``shrewdy.db``."""

from __future__ import annotations

import math
import os
import shutil
from pathlib import Path
from typing import Any

from .storage import DEFAULT_SETTINGS, Database

SETTING_KEYS = (
    "assistant_name",
    "wake_word_model",
    "wake_word_threshold",
    "model_path",
    "llama_server_path",
    "setup_completed",
    "window_icon_path",
    "avatar_mode",
    "avatar_dir",
    "avatar_idle_path",
    "avatar_typing_path",
    "backend_mode",
    "api_base_url",
    "api_key",
    "api_model",
)
DEFAULT_ASSISTANT_NAME = DEFAULT_SETTINGS["assistant_name"]
DEFAULT_WAKE_WORD_MODEL = DEFAULT_SETTINGS["wake_word_model"]
DEFAULT_WAKE_WORD_THRESHOLD = float(DEFAULT_SETTINGS["wake_word_threshold"])
DEFAULT_MODEL_PATH = DEFAULT_SETTINGS["model_path"]
DEFAULT_LLAMA_SERVER_PATH = DEFAULT_SETTINGS["llama_server_path"]
DEFAULT_SETUP_COMPLETED = DEFAULT_SETTINGS["setup_completed"]
DEFAULT_WINDOW_ICON_PATH = DEFAULT_SETTINGS["window_icon_path"]
DEFAULT_AVATAR_MODE = DEFAULT_SETTINGS["avatar_mode"]
DEFAULT_AVATAR_DIR = DEFAULT_SETTINGS["avatar_dir"]
DEFAULT_AVATAR_IDLE_PATH = DEFAULT_SETTINGS["avatar_idle_path"]
DEFAULT_AVATAR_TYPING_PATH = DEFAULT_SETTINGS["avatar_typing_path"]
DEFAULT_BACKEND_MODE = DEFAULT_SETTINGS["backend_mode"]
DEFAULT_API_BASE_URL = DEFAULT_SETTINGS["api_base_url"]
DEFAULT_API_KEY = DEFAULT_SETTINGS["api_key"]
DEFAULT_API_MODEL = DEFAULT_SETTINGS["api_model"]
BACKEND_MODES = ("local", "cloud")
API_KEY_MASK = "********"
ICON_EXTENSIONS = (".ico", ".png")
AVATAR_EXTENSIONS = (".gif", ".webp", ".png", ".jpg", ".jpeg", ".svg")
AVATAR_MODES = ("animated", "photo")

_TRUE_VALUES = {"1", "true", "yes", "on"}


def mask_api_key(value: object) -> str:
    """Return a masked placeholder for a stored API key, or an empty string."""
    if not isinstance(value, str) or not value.strip():
        return ""
    return API_KEY_MASK


def is_masked_api_key(value: object) -> bool:
    """Return True when a submitted API key is blank or a mask placeholder."""
    if not isinstance(value, str):
        return True
    cleaned = value.strip()
    if not cleaned:
        return True
    if cleaned == API_KEY_MASK:
        return True
    return all(char in {"*", "•"} for char in cleaned)


def _clean_path(value: object) -> str:
    if isinstance(value, os.PathLike):
        value = os.fspath(value)
    if not isinstance(value, str):
        return ""
    return value.strip().strip('"')


def resolve_icon_file(configured: object) -> Path | None:
    """Resolve a configured .ico/.png file or directory to a safe icon path."""
    cleaned = _clean_path(configured)
    if not cleaned:
        return None
    candidate = Path(cleaned).expanduser()
    if candidate.is_dir():
        for name in ("icon.ico", "icon.png", "shrewdy.ico", "shrewdy.png"):
            child = candidate / name
            if child.is_file() and child.suffix.lower() in ICON_EXTENSIONS:
                return child
        try:
            for child in sorted(candidate.iterdir()):
                if (
                    child.is_file()
                    and child.suffix.lower() in ICON_EXTENSIONS
                ):
                    return child
        except OSError:
            return None
        return None
    if (
        candidate.is_file()
        and candidate.suffix.lower() in ICON_EXTENSIONS
    ):
        return candidate
    return None


def _existing_avatar_file(value: object) -> Path | None:
    cleaned = _clean_path(value)
    if not cleaned:
        return None
    candidate = Path(cleaned).expanduser()
    if (
        candidate.is_file()
        and candidate.suffix.lower() in AVATAR_EXTENSIONS
    ):
        return candidate
    return None


def find_avatar_asset(directory: object, kind: str) -> Path | None:
    """Find ``idle.*`` or ``typing.*`` inside an avatar directory."""
    cleaned = _clean_path(directory)
    if not cleaned:
        return None
    base = Path(cleaned).expanduser()
    if not base.is_dir():
        return None
    wanted = "typing" if str(kind).strip().lower() == "typing" else "idle"
    try:
        entries = sorted(base.iterdir())
    except OSError:
        return None
    for child in entries:
        if (
            child.is_file()
            and child.suffix.lower() in AVATAR_EXTENSIONS
            and child.stem.lower() == wanted
        ):
            return child
    return None


def _single_avatar_asset(directory: object) -> Path | None:
    cleaned = _clean_path(directory)
    if not cleaned:
        return None
    base = Path(cleaned).expanduser()
    if not base.is_dir():
        return None
    try:
        images = [
            child
            for child in sorted(base.iterdir())
            if child.is_file()
            and child.suffix.lower() in AVATAR_EXTENSIONS
        ]
    except OSError:
        return None
    return images[0] if len(images) == 1 else None


def resolve_avatar_asset(
    kind: str,
    *,
    mode: str = DEFAULT_AVATAR_MODE,
    idle_path: object = "",
    typing_path: object = "",
    avatar_dir: object = "",
) -> Path | None:
    """Resolve idle/typing avatar asset from explicit paths or avatar_dir."""
    normalized_kind = "typing" if str(kind).strip().lower() == "typing" else "idle"
    normalized_mode = (
        "photo" if str(mode).strip().lower() == "photo" else "animated"
    )
    if normalized_kind == "typing":
        explicit = _existing_avatar_file(typing_path)
        if explicit is not None:
            return explicit
        if normalized_mode == "photo":
            return resolve_avatar_asset(
                "idle",
                mode=mode,
                idle_path=idle_path,
                typing_path=typing_path,
                avatar_dir=avatar_dir,
            )
        auto = find_avatar_asset(avatar_dir, "typing")
        if auto is not None:
            return auto
        return None

    explicit_idle = _existing_avatar_file(idle_path)
    if explicit_idle is not None:
        return explicit_idle
    auto_idle = find_avatar_asset(avatar_dir, "idle")
    if auto_idle is not None:
        return auto_idle
    if normalized_mode == "photo":
        explicit_typing = _existing_avatar_file(typing_path)
        if explicit_typing is not None:
            return explicit_typing
        return _single_avatar_asset(avatar_dir)
    return None


def resolve_model_path(configured: str | None = None) -> str | None:
    """Return the configured model path, falling back to SHREWDY_MODEL_PATH."""
    chosen = _clean_path(configured)
    if not chosen:
        chosen = _clean_path(os.environ.get("SHREWDY_MODEL_PATH", ""))
    return chosen or None


def resolve_llama_server_path(configured: str | None = None) -> str | None:
    """Return the configured llama executable, falling back to PATH."""
    chosen = _clean_path(configured)
    if chosen:
        return chosen
    return shutil.which("llama-server") or shutil.which("llama")


class SettingsStore:
    """Typed access to runtime settings persisted in SQLite."""

    def __init__(self, db: Database) -> None:
        self._db = db

    def get_setting(self, key: str, default: str | None = None) -> str | None:
        return self._db.get_setting(key, default)

    def set_setting(self, key: str, value: object) -> str:
        return self._db.set_setting(key, value)

    def get_all_settings(self) -> dict[str, str]:
        return self._db.get_all_settings()

    def seed_defaults(self) -> None:
        self._db.seed_default_settings()

    def assistant_name(self) -> str:
        raw = self.get_setting("assistant_name", DEFAULT_ASSISTANT_NAME)
        if not isinstance(raw, str) or not raw.strip():
            return DEFAULT_ASSISTANT_NAME
        return raw.strip()

    def wake_word_model(self) -> str:
        raw = self.get_setting("wake_word_model", DEFAULT_WAKE_WORD_MODEL)
        if not isinstance(raw, str) or not raw.strip():
            return DEFAULT_WAKE_WORD_MODEL
        return raw.strip()

    def wake_word_threshold(self) -> float:
        raw = self.get_setting(
            "wake_word_threshold", str(DEFAULT_WAKE_WORD_THRESHOLD)
        )
        try:
            value = float(raw)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return DEFAULT_WAKE_WORD_THRESHOLD
        if not math.isfinite(value) or not 0.0 <= value <= 1.0:
            return DEFAULT_WAKE_WORD_THRESHOLD
        return value

    def model_path(self) -> str:
        raw = self.get_setting("model_path", DEFAULT_MODEL_PATH)
        return _clean_path(raw)

    def llama_server_path(self) -> str:
        raw = self.get_setting("llama_server_path", DEFAULT_LLAMA_SERVER_PATH)
        return _clean_path(raw)

    def setup_completed(self) -> bool:
        raw = self.get_setting("setup_completed", DEFAULT_SETUP_COMPLETED)
        if isinstance(raw, bool):
            return raw
        return str(raw).strip().lower() in _TRUE_VALUES

    def window_icon_path(self) -> str:
        raw = self.get_setting("window_icon_path", DEFAULT_WINDOW_ICON_PATH)
        return _clean_path(raw)

    def avatar_mode(self) -> str:
        raw = self.get_setting("avatar_mode", DEFAULT_AVATAR_MODE)
        if not isinstance(raw, str):
            return DEFAULT_AVATAR_MODE
        normalized = raw.strip().lower()
        return "photo" if normalized == "photo" else DEFAULT_AVATAR_MODE

    def avatar_dir(self) -> str:
        raw = self.get_setting("avatar_dir", DEFAULT_AVATAR_DIR)
        return _clean_path(raw)

    def avatar_idle_path(self) -> str:
        raw = self.get_setting("avatar_idle_path", DEFAULT_AVATAR_IDLE_PATH)
        return _clean_path(raw)

    def avatar_typing_path(self) -> str:
        raw = self.get_setting(
            "avatar_typing_path", DEFAULT_AVATAR_TYPING_PATH
        )
        return _clean_path(raw)

    def backend_mode(self) -> str:
        raw = self.get_setting("backend_mode", DEFAULT_BACKEND_MODE)
        if not isinstance(raw, str):
            return DEFAULT_BACKEND_MODE
        normalized = raw.strip().lower()
        return "cloud" if normalized == "cloud" else DEFAULT_BACKEND_MODE

    def api_base_url(self) -> str:
        raw = self.get_setting("api_base_url", DEFAULT_API_BASE_URL)
        if not isinstance(raw, str):
            return DEFAULT_API_BASE_URL
        return raw.strip().rstrip("/")

    def api_key(self) -> str:
        raw = self.get_setting("api_key", DEFAULT_API_KEY)
        if not isinstance(raw, str):
            return DEFAULT_API_KEY
        return raw.strip()

    def api_model(self) -> str:
        raw = self.get_setting("api_model", DEFAULT_API_MODEL)
        if not isinstance(raw, str):
            return DEFAULT_API_MODEL
        return raw.strip()

    def resolve_avatar_asset(self, kind: str) -> Path | None:
        return resolve_avatar_asset(
            kind,
            mode=self.avatar_mode(),
            idle_path=self.avatar_idle_path(),
            typing_path=self.avatar_typing_path(),
            avatar_dir=self.avatar_dir(),
        )

    def resolve_icon_file(self) -> Path | None:
        return resolve_icon_file(self.window_icon_path())

    def effective_model_path(self) -> str | None:
        return resolve_model_path(self.model_path())

    def effective_llama_server_path(self) -> str | None:
        return resolve_llama_server_path(self.llama_server_path())

    def as_dict(self) -> dict[str, Any]:
        return {
            "assistant_name": self.assistant_name(),
            "wake_word_model": self.wake_word_model(),
            "wake_word_threshold": self.wake_word_threshold(),
            "model_path": self.model_path(),
            "llama_server_path": self.llama_server_path(),
            "setup_completed": self.setup_completed(),
            "window_icon_path": self.window_icon_path(),
            "avatar_mode": self.avatar_mode(),
            "avatar_dir": self.avatar_dir(),
            "avatar_idle_path": self.avatar_idle_path(),
            "avatar_typing_path": self.avatar_typing_path(),
            "backend_mode": self.backend_mode(),
            "api_base_url": self.api_base_url(),
            "api_key": mask_api_key(self.api_key()),
            "api_model": self.api_model(),
        }


__all__ = [
    "API_KEY_MASK",
    "AVATAR_EXTENSIONS",
    "AVATAR_MODES",
    "BACKEND_MODES",
    "DEFAULT_API_BASE_URL",
    "DEFAULT_API_KEY",
    "DEFAULT_API_MODEL",
    "DEFAULT_ASSISTANT_NAME",
    "DEFAULT_AVATAR_DIR",
    "DEFAULT_AVATAR_IDLE_PATH",
    "DEFAULT_AVATAR_MODE",
    "DEFAULT_AVATAR_TYPING_PATH",
    "DEFAULT_BACKEND_MODE",
    "DEFAULT_LLAMA_SERVER_PATH",
    "DEFAULT_MODEL_PATH",
    "DEFAULT_SETTINGS",
    "DEFAULT_SETUP_COMPLETED",
    "DEFAULT_WAKE_WORD_MODEL",
    "DEFAULT_WAKE_WORD_THRESHOLD",
    "DEFAULT_WINDOW_ICON_PATH",
    "ICON_EXTENSIONS",
    "SETTING_KEYS",
    "SettingsStore",
    "find_avatar_asset",
    "is_masked_api_key",
    "mask_api_key",
    "resolve_avatar_asset",
    "resolve_icon_file",
    "resolve_llama_server_path",
    "resolve_model_path",
]
