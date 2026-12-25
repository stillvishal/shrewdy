from __future__ import annotations

import os
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from ..config import get_llama_process

FOLDER_NAMES: dict[str, str] = {
    "desktop": "Desktop",
    "documents": "Documents",
    "downloads": "Downloads",
}

APP_TARGETS: dict[str, str] = {
    "chrome": "chrome",
    "spotify": "spotify:",
}

GAME_URIS: dict[str, str] = {
    "apex": "steam://rungameid/1172470",
    "dota2": "steam://rungameid/570",
}


class ToolError(RuntimeError):
    """Raised when a tool cannot perform the requested action."""

    def __init__(self, message: str, *, stops_server: bool = False) -> None:
        super().__init__(message)
        self.stops_server = stops_server


def _is_windows() -> bool:
    return os.name == "nt"


def _home_dir() -> Path:
    return Path.home()


def _startfile(target: str) -> None:
    os.startfile(target)  # type: ignore[attr-defined]


def _open_target(target: str) -> None:
    if _is_windows():
        _startfile(target)
    elif sys.platform == "darwin":
        subprocess.Popen(["open", target])
    else:
        subprocess.Popen(["xdg-open", target])


def _open_app_target(target: str) -> None:
    if _is_windows():
        subprocess.Popen(["cmd", "/c", "start", "", target])
    elif sys.platform == "darwin":
        subprocess.Popen(["open", "-a", target])
    else:
        subprocess.Popen(["xdg-open", target])


def _normalize_alias(value: Any, kind: str, choices: Mapping[str, str]) -> str:
    allowed = ", ".join(sorted(choices))
    if not isinstance(value, str) or not value.strip():
        raise ToolError(f"{kind} must be one of: {allowed}.")
    key = value.strip().lower()
    if key not in choices:
        raise ToolError(f"Unknown {kind} '{value}'. Allowed {kind}s: {allowed}.")
    return key


def open_folder(folder: str) -> dict[str, Any]:
    key = _normalize_alias(folder, "folder", FOLDER_NAMES)
    path = _home_dir() / FOLDER_NAMES[key]
    if not path.exists():
        raise ToolError(f"Folder '{key}' does not exist at {path}.")
    _open_target(str(path))
    return {"status": "opened", "folder": key, "path": str(path)}


def launch_app(app: str) -> dict[str, Any]:
    key = _normalize_alias(app, "app", APP_TARGETS)
    target = APP_TARGETS[key]
    _open_app_target(target)
    return {"status": "launched", "app": key, "target": target}


def stop_llama_server(process_name: str | None = None) -> dict[str, Any]:
    name = process_name or get_llama_process()
    if _is_windows():
        command = ["taskkill", "/F", "/IM", name]
    else:
        command = ["pkill", "-f", name]
    try:
        completed = subprocess.run(command, capture_output=True, text=True, check=False)
    except OSError as exc:
        return {
            "process": name,
            "stopped": False,
            "returncode": None,
            "detail": f"Could not run {command[0]}: {exc}",
        }
    detail = (completed.stdout or completed.stderr or "").strip()
    return {
        "process": name,
        "stopped": completed.returncode == 0,
        "returncode": completed.returncode,
        "detail": detail,
    }


def launch_game(game: str) -> dict[str, Any]:
    key = _normalize_alias(game, "game", GAME_URIS)
    stop_info = stop_llama_server()
    uri = GAME_URIS[key]
    try:
        _open_target(uri)
    except OSError as exc:
        raise ToolError(
            f"Stopped {stop_info['process']} but could not launch {key}: {exc}",
            stops_server=True,
        ) from exc
    return {"status": "launched", "game": key, "uri": uri, "llama_server": stop_info}
