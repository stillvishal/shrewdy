from __future__ import annotations

import json
import os
import shutil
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

GAME_URIS: dict[str, str] = {
    "apex": "steam://rungameid/1172470",
    "dota2": "steam://rungameid/570",
}

APPS_CACHE_FILENAME = "apps_cache.json"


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
    if sys.platform == "darwin":
        subprocess.Popen(["open", "-a", target])
    else:
        subprocess.Popen(["xdg-open", target])


def _apps_cache_path() -> Path:
    return Path(__file__).resolve().parents[2] / APPS_CACHE_FILENAME


def _load_apps_cache() -> dict[str, str]:
    try:
        data = json.loads(_apps_cache_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(data, dict):
        return {}
    return {
        key.strip().lower(): value
        for key, value in data.items()
        if isinstance(key, str) and isinstance(value, str) and value.strip()
    }


def _save_apps_cache(cache: dict[str, str]) -> None:
    path = _apps_cache_path()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(dict(sorted(cache.items())), indent=2) + "\n",
            encoding="utf-8",
        )
    except OSError:
        # The cache is an optimization; never block launching an app on a write failure.
        pass


def _start_menu_shortcuts() -> list[Path]:
    roots: list[Path] = []
    for env_name in ("APPDATA", "ProgramData", "ALLUSERSPROFILE"):
        base = os.environ.get(env_name)
        if not base:
            continue
        root = Path(base) / "Microsoft" / "Windows" / "Start Menu" / "Programs"
        if root not in roots:
            roots.append(root)
    shortcuts: list[Path] = []
    for root in roots:
        if root.is_dir():
            shortcuts.extend(root.rglob("*.lnk"))
    return sorted(shortcuts, key=lambda path: str(path).lower())


def _find_start_menu_shortcut(app: str) -> Path | None:
    target = app.strip().lower()
    if not target:
        return None
    shortcuts = _start_menu_shortcuts()
    exact = [path for path in shortcuts if path.stem.lower() == target]
    candidates = exact or [
        path for path in shortcuts if target in path.stem.lower()
    ]
    if not candidates:
        return None
    return min(candidates, key=lambda path: (len(path.stem), str(path).lower()))


def _get_start_apps() -> list[dict[str, str]]:
    command = [
        "powershell",
        "-NoProfile",
        "-Command",
        "Get-StartApps | ConvertTo-Json",
    ]
    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            check=False,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    if completed.returncode != 0:
        return []
    stdout = (completed.stdout or "").lstrip("\ufeff").strip()
    if not stdout:
        return []
    try:
        data = json.loads(stdout)
    except ValueError:
        return []
    if isinstance(data, dict):
        data = [data]
    if not isinstance(data, list):
        return []
    apps: list[dict[str, str]] = []
    for item in data:
        if not isinstance(item, dict):
            continue
        name = item.get("Name")
        app_id = item.get("AppID")
        if (
            isinstance(name, str)
            and isinstance(app_id, str)
            and name.strip()
            and app_id.strip()
        ):
            apps.append({"name": name, "app_id": app_id})
    return apps


def _find_start_app_id(app: str) -> str | None:
    target = app.strip().lower()
    if not target:
        return None
    entries = _get_start_apps()
    exact = [entry for entry in entries if entry["name"].lower() == target]
    candidates = exact or [
        entry for entry in entries if target in entry["name"].lower()
    ]
    if not candidates:
        return None
    chosen = min(
        candidates,
        key=lambda entry: (
            len(entry["name"]),
            entry["name"].lower(),
            entry["app_id"],
        ),
    )
    return chosen["app_id"]


def _shell_apps_folder_uri(app_id: str) -> str:
    prefix = "shell:AppsFolder\\"
    if app_id.lower().startswith(prefix.lower()):
        return app_id
    return f"{prefix}{app_id}"


def _find_app(app: str) -> tuple[str | None, str | None]:
    executable = shutil.which(app)
    if executable:
        return executable, "path"
    shortcut = _find_start_menu_shortcut(app)
    if shortcut is not None:
        return str(shortcut), "start_menu"
    app_id = _find_start_app_id(app)
    if app_id is not None:
        return _shell_apps_folder_uri(app_id), "start_apps"
    return None, None


def _open_app_entry(target: str) -> None:
    if target.lower().startswith("shell:appsfolder\\"):
        subprocess.Popen(["explorer.exe", target])
    else:
        _startfile(target)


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
    if not isinstance(app, str) or not app.strip():
        raise ToolError("app must be a non-empty app name.")
    name = app.strip()

    if not _is_windows():
        _open_app_target(name)
        return {"status": "launched", "app": name, "target": name}

    key = name.lower()
    cache = _load_apps_cache()
    cached = cache.get(key)
    if cached:
        try:
            _open_app_entry(cached)
        except OSError as exc:
            raise ToolError(
                f"Could not launch cached app '{name}' at {cached}: {exc}"
            ) from exc
        return {
            "status": "launched",
            "app": name,
            "path": cached,
            "source": "cache",
        }

    resolved, source = _find_app(name)
    if resolved is None:
        raise ToolError(
            f"Could not find app '{name}' in PATH, Start Menu shortcuts, or Get-StartApps."
        )
    cache[key] = resolved
    _save_apps_cache(cache)
    try:
        _open_app_entry(resolved)
    except OSError as exc:
        raise ToolError(
            f"Found app '{name}' at {resolved} but could not launch it: {exc}"
        ) from exc
    return {
        "status": "launched",
        "app": name,
        "path": resolved,
        "source": source,
    }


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
