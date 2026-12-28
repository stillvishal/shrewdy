"""Desktop GUI launcher: local FastAPI server + pywebview window.

Can be started as ``python -m shrewdy.desktop`` or ``python shrewdy/desktop.py``.
The FastAPI server runs on a free loopback port in a background daemon thread,
and is shut down cleanly when the native window closes.
"""

from __future__ import annotations

import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import requests
import uvicorn

from shrewdy.config import get_data_dir, get_db_path, is_frozen
from shrewdy.settings import resolve_icon_file, resolve_model_path
from shrewdy.storage import Database

HOST = "127.0.0.1"
WINDOW_TITLE = "Shrewdy"
WINDOW_WIDTH = 1100
WINDOW_HEIGHT = 740
READY_TIMEOUT = 60.0
READY_REQUEST_TIMEOUT = 5.0
LLAMA_HOST = "127.0.0.1"
LLAMA_PORT = 9931
LLAMA_START_TIMEOUT = 0.5
CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)

# Lazily imported; tests can replace this module attribute with a fake.
webview: Any = None


def _is_windows() -> bool:
    return os.name == "nt"


def get_log_path() -> Path:
    """Return the safe log file used by the desktop launcher."""
    override = os.environ.get("SHREWDY_GUI_LOG", "").strip()
    if override:
        return Path(override).expanduser()
    if is_frozen():
        return get_data_dir() / "shrewdy-gui.log"
    temp_dir = os.environ.get("TEMP") or os.environ.get("TMP") or tempfile.gettempdir()
    return Path(temp_dir) / "shrewdy-gui.log"


def log_message(message: str, *, log_path: Path | str | None = None) -> None:
    """Append a timestamped message to the launcher log, never raising."""
    path = get_log_path() if log_path is None else Path(log_path)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y-%m-%d %H:%M:%S")
        with path.open("a", encoding="utf-8") as handle:
            handle.write(f"[{stamp}] {message.rstrip()}\n")
    except Exception:
        pass


def configure_streams(log_path: Path | str | None = None) -> Path | None:
    """Redirect missing stdout/stderr (pythonw.exe) to the launcher log file."""
    if sys.stdout is not None and sys.stderr is not None:
        return None
    path = get_log_path() if log_path is None else Path(log_path)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        stream = path.open("a", encoding="utf-8", buffering=1)
    except Exception:
        try:
            stream = open(os.devnull, "w", encoding="utf-8")
        except Exception:
            return None
    if sys.stdout is None:
        sys.stdout = stream
    if sys.stderr is None:
        sys.stderr = stream
    return path


def is_port_listening(
    host: str = LLAMA_HOST,
    port: int = LLAMA_PORT,
    *,
    timeout: float = LLAMA_START_TIMEOUT,
) -> bool:
    """Return True if a TCP listener accepts connections on host:port."""
    try:
        with socket.create_connection((host, int(port)), timeout=timeout):
            return True
    except OSError:
        return False


def _load_desktop_settings() -> dict[str, str]:
    """Read persisted settings without creating or initializing a database."""
    try:
        path = Path(get_db_path()).expanduser()
        if not path.is_file():
            return {}
        return Database(path).get_all_settings()
    except Exception:
        return {}


def _settings_value(settings: Any, key: str) -> str:
    if settings is None:
        return ""
    if isinstance(settings, Mapping):
        raw = settings.get(key, "")
    else:
        getter = getattr(settings, "get_setting", None)
        raw = getter(key, "") if callable(getter) else ""
    if not isinstance(raw, str):
        return ""
    return raw.strip().strip('"')


def normalize_window_title(value: Any) -> str:
    if isinstance(value, str) and value.strip():
        return value.strip()
    return WINDOW_TITLE


def get_window_title(settings: Any = None) -> str:
    """Return the configured assistant name for the native window title."""
    resolved = _load_desktop_settings() if settings is None else settings
    return normalize_window_title(_settings_value(resolved, "assistant_name"))


resolve_window_title = get_window_title


def get_window_icon_path(settings: Any = None) -> str | None:
    """Resolve a configured window icon, falling back to packaging/shrewdy.ico."""
    resolved = _load_desktop_settings() if settings is None else settings
    configured = resolve_icon_file(
        _settings_value(resolved, "window_icon_path")
    )
    if configured is not None:
        return str(configured)
    candidates = [PROJECT_ROOT / "packaging" / "shrewdy.ico"]
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        candidates.append(Path(meipass) / "packaging" / "shrewdy.ico")
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    return None


class _WindowTitleBridge:
    """pywebview js_api bridge used by the UI to update the native title."""

    def __init__(self) -> None:
        self.window: Any = None
        self.title = WINDOW_TITLE

    def set_title(self, title: Any) -> str:
        cleaned = normalize_window_title(title)
        self.title = cleaned
        setter = getattr(self.window, "set_title", None)
        if callable(setter):
            try:
                setter(cleaned)
            except Exception:
                pass
        return cleaned


def _executable_command(executable: str) -> list[str]:
    """Build the llama command list for an explicit executable path."""
    path = Path(executable).expanduser()
    if path.name.lower() in {"llama", "llama.exe"}:
        return [str(path), "serve"]
    return [str(path)]


def find_llama_command(settings: Any = None) -> list[str] | None:
    """Resolve the llama-server CLI.

    Priority: configured ``llama_server_path`` -> PATH ``llama-server`` ->
    PATH ``llama serve``.
    """
    configured = _settings_value(settings, "llama_server_path")
    if configured:
        candidate = Path(configured).expanduser()
        if candidate.is_file():
            return _executable_command(str(candidate))
        return None
    server_exe = shutil.which("llama-server")
    if server_exe:
        return [server_exe]
    llama_exe = shutil.which("llama")
    if llama_exe:
        return [llama_exe, "serve"]
    return None


def maybe_start_llama_server(
    *,
    log_path: Path | str | None = None,
    settings: Any = None,
) -> Any:
    """Start llama-server in the background when no server is listening.

    Returns the spawned process handle, or None when an existing server is
    already listening or startup was skipped/failed. Never raises and never
    waits for the model to finish loading.
    """
    resolved_settings = (
        _load_desktop_settings() if settings is None else settings
    )
    backend_mode = _settings_value(resolved_settings, "backend_mode").lower()
    if backend_mode == "cloud":
        log_message(
            "Cloud API mode enabled; skipped llama-server auto-start.",
            log_path=log_path,
        )
        return None

    if is_port_listening():
        log_message(
            f"llama-server: port {LLAMA_PORT} is already listening; skipped "
            "auto-start.",
            log_path=log_path,
        )
        return None

    configured_server = _settings_value(
        resolved_settings, "llama_server_path"
    )
    if configured_server and not Path(configured_server).expanduser().is_file():
        log_message(
            "Warning: configured llama_server_path does not point to an "
            f"existing file ({configured_server}); skipped llama-server "
            "auto-start. The GUI will open with llama-server offline.",
            log_path=log_path,
        )
        return None

    raw_model_path = resolve_model_path(
        _settings_value(resolved_settings, "model_path")
    )
    if not raw_model_path:
        log_message(
            "Warning: model_path / SHREWDY_MODEL_PATH is not set; skipped "
            "llama-server auto-start. The GUI will open with llama-server "
            "offline.",
            log_path=log_path,
        )
        return None

    model_path = Path(raw_model_path).expanduser()
    if not model_path.is_file():
        log_message(
            "Warning: model_path / SHREWDY_MODEL_PATH does not point to an "
            f"existing file ({model_path}); skipped llama-server auto-start. "
            "The GUI will open with llama-server offline.",
            log_path=log_path,
        )
        return None

    command = find_llama_command(resolved_settings)
    if not command:
        log_message(
            "Warning: llama-server (or llama serve) was not found in settings "
            "or on PATH; skipped auto-start. The GUI will open with "
            "llama-server offline.",
            log_path=log_path,
        )
        return None

    args = [
        *command,
        "-m",
        str(model_path),
        "--port",
        str(LLAMA_PORT),
        "--host",
        "0.0.0.0",
        "--jinja",
        "-ngl",
        "99",
        "-fa",
        "on",
        "-c",
        "8192",
    ]
    kwargs: dict[str, Any] = {
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.DEVNULL,
        "stdin": subprocess.DEVNULL,
    }
    if _is_windows():
        kwargs["creationflags"] = getattr(
            subprocess, "CREATE_NO_WINDOW", CREATE_NO_WINDOW
        )
    try:
        process = subprocess.Popen(args, **kwargs)
    except Exception as exc:
        log_message(
            f"Warning: Could not start llama-server ({exc}); the GUI will open "
            "with llama-server offline.",
            log_path=log_path,
        )
        return None
    pid = getattr(process, "pid", None)
    log_message(
        f"llama-server: started in background (pid={pid}) with model "
        f"{model_path}.",
        log_path=log_path,
    )
    return process


def stop_llama_server(process: Any, *, timeout: float = 5.0) -> None:
    """Terminate a llama-server process tree spawned by this launcher."""
    if process is None:
        return
    poll = getattr(process, "poll", None)
    if callable(poll):
        try:
            if poll() is not None:
                return
        except Exception:
            pass
    if _is_windows():
        pid = getattr(process, "pid", None)
        if pid is not None:
            try:
                completed = subprocess.run(
                    ["taskkill", "/PID", str(pid), "/T", "/F"],
                    capture_output=True,
                    text=True,
                    check=False,
                )
            except Exception:
                completed = None
            else:
                if completed is None or int(getattr(completed, "returncode", 0)) == 0:
                    return
    terminate = getattr(process, "terminate", None)
    if callable(terminate):
        try:
            terminate()
        except Exception:
            pass
    wait = getattr(process, "wait", None)
    if callable(wait):
        try:
            wait(timeout=timeout)
        except TypeError:
            try:
                wait()
            except Exception:
                pass
        except Exception:
            kill = getattr(process, "kill", None)
            if callable(kill):
                try:
                    kill()
                except Exception:
                    pass


def find_free_port(host: str = HOST) -> int:
    """Reserve and return an available TCP port on the loopback interface."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


def wait_for_server(
    url: str,
    *,
    timeout: float = READY_TIMEOUT,
    poll_interval: float = 0.1,
    request_timeout: float = READY_REQUEST_TIMEOUT,
    clock: Callable[[], float] | None = None,
    sleep: Callable[[float], None] | None = None,
    getter: Callable[..., Any] | None = None,
) -> bool:
    """Poll ``<url>/health`` until it returns HTTP 200 or the timeout expires.

    Any HTTP 200 means the local Shrewdy server is ready; the JSON body (for
    example ``"llama_server": false``) is intentionally not inspected. The
    per-request timeout is comfortably longer than the health endpoint's own
    llama-server probe so an offline model server cannot make every readiness
    probe time out.
    """
    root = url.rstrip("/")
    health_url = root if root.endswith("/health") else f"{root}/health"
    now = time.monotonic if clock is None else clock
    pause = time.sleep if sleep is None else sleep
    get = requests.get if getter is None else getter
    deadline = now() + max(0.0, float(timeout))
    while True:
        try:
            response = get(health_url, timeout=request_timeout)
            status_code = int(getattr(response, "status_code", 0))
            if status_code == 200:
                return True
        except Exception:
            pass
        if now() >= deadline:
            return False
        pause(poll_interval)


def load_app() -> Any:
    """Import and return the FastAPI app object directly."""
    from shrewdy.api.server import app

    return app


def _run_server(server: Any, log_path: Any = None) -> None:
    """Run uvicorn in the background thread and log any fatal exception."""
    try:
        server.run()
    except BaseException as exc:
        if isinstance(exc, SystemExit) and exc.code in (None, 0):
            return
        detail = traceback.format_exc()
        message = f"uvicorn background server failed:\n{detail}"
        log_message(message, log_path=log_path)
        try:
            if sys.stderr is not None:
                print(f"Error: {message}", file=sys.stderr, flush=True)
        except Exception:
            pass


def start_server(
    *,
    app: Any = None,
    host: str = HOST,
    port: int | None = None,
    log_level: str = "warning",
    log_path: Path | str | None = None,
) -> tuple[Any, threading.Thread, str]:
    """Start uvicorn in a daemon thread and return (server, thread, url)."""
    configure_streams(log_path=log_path)
    chosen_port = find_free_port(host) if port is None else int(port)
    application = load_app() if app is None else app
    config = uvicorn.Config(
        application,
        host=host,
        port=chosen_port,
        log_level=log_level,
    )
    server = uvicorn.Server(config)
    thread = threading.Thread(
        target=_run_server,
        args=(server, log_path),
        daemon=True,
        name="shrewdy-uvicorn",
    )
    thread.start()
    return server, thread, f"http://{host}:{chosen_port}"


def stop_server(server: Any, thread: Any, *, timeout: float = 5.0) -> None:
    """Ask uvicorn to exit gracefully and wait briefly for its thread."""
    try:
        server.should_exit = True
    except Exception:
        pass
    join = getattr(thread, "join", None)
    if callable(join):
        try:
            join(timeout=timeout)
        except TypeError:
            join()
        except RuntimeError:
            pass
    if getattr(thread, "is_alive", lambda: False)():
        try:
            server.force_exit = True
        except Exception:
            pass


def _load_webview() -> Any:
    global webview
    if webview is None:
        import webview as webview_module

        webview = webview_module
    return webview


def launch_window(
    url: str,
    *,
    title: str | None = None,
    width: int = WINDOW_WIDTH,
    height: int = WINDOW_HEIGHT,
) -> None:
    """Open the native pywebview window pointing at the local server."""
    resolved_title = (
        get_window_title() if title is None else normalize_window_title(title)
    )
    icon_path = get_window_icon_path()
    gui = _load_webview()
    bridge = _WindowTitleBridge()
    window = gui.create_window(
        title=resolved_title,
        url=url,
        width=width,
        height=height,
        js_api=bridge,
    )
    bridge.window = window
    bridge.title = resolved_title
    if icon_path:
        try:
            gui.start(icon=icon_path)
            return
        except TypeError:
            pass
    gui.start()


def main() -> int:
    configure_streams()
    server = None
    thread = None
    llama_process = None
    try:
        server, thread, url = start_server()
        if not wait_for_server(url):
            message = (
                f"Error: Shrewdy server did not become ready at {url} "
                f"(see {get_log_path()})"
            )
            print(message, file=sys.stderr, flush=True)
            log_message(message)
            return 1
        llama_process = maybe_start_llama_server()
        launch_window(url)
        return 0
    except Exception as exc:
        detail = traceback.format_exc()
        message = f"Error: Could not start Shrewdy desktop GUI: {exc}\n{detail}"
        print(message, file=sys.stderr, flush=True)
        log_message(message)
        return 1
    finally:
        if llama_process is not None:
            stop_llama_server(llama_process)
        else:
            import shutil, subprocess
            if shutil.which("llama"):
                try:
                    subprocess.run(
                    ["llama", "service", "stop"],
                    check=False,
                    timeout=5,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
                except Exception:
                    pass
        if server is not None and thread is not None:
            stop_server(server, thread)


if __name__ == "__main__":
    raise SystemExit(main())
