"""Runtime settings stored in the ``settings`` table of ``jarvis.db``."""

from __future__ import annotations

import math
import os
import shutil
from typing import Any

from .storage import DEFAULT_SETTINGS, Database

SETTING_KEYS = (
    "assistant_name",
    "wake_word_model",
    "wake_word_threshold",
    "model_path",
    "llama_server_path",
    "setup_completed",
)
DEFAULT_ASSISTANT_NAME = DEFAULT_SETTINGS["assistant_name"]
DEFAULT_WAKE_WORD_MODEL = DEFAULT_SETTINGS["wake_word_model"]
DEFAULT_WAKE_WORD_THRESHOLD = float(DEFAULT_SETTINGS["wake_word_threshold"])
DEFAULT_MODEL_PATH = DEFAULT_SETTINGS["model_path"]
DEFAULT_LLAMA_SERVER_PATH = DEFAULT_SETTINGS["llama_server_path"]
DEFAULT_SETUP_COMPLETED = DEFAULT_SETTINGS["setup_completed"]

_TRUE_VALUES = {"1", "true", "yes", "on"}


def _clean_path(value: object) -> str:
    if not isinstance(value, str):
        return ""
    return value.strip().strip('"')


def resolve_model_path(configured: str | None = None) -> str | None:
    """Return the configured model path, falling back to JARVIS_MODEL_PATH."""
    chosen = _clean_path(configured)
    if not chosen:
        chosen = _clean_path(os.environ.get("JARVIS_MODEL_PATH", ""))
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
        }


__all__ = [
    "DEFAULT_ASSISTANT_NAME",
    "DEFAULT_LLAMA_SERVER_PATH",
    "DEFAULT_MODEL_PATH",
    "DEFAULT_SETTINGS",
    "DEFAULT_SETUP_COMPLETED",
    "DEFAULT_WAKE_WORD_MODEL",
    "DEFAULT_WAKE_WORD_THRESHOLD",
    "SETTING_KEYS",
    "SettingsStore",
    "resolve_llama_server_path",
    "resolve_model_path",
]
