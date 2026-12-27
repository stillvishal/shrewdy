"""Desktop GUI launcher: local FastAPI server + pywebview window.

Can be started as ``python -m jarvis.desktop`` or ``python jarvis/desktop.py``.
The FastAPI server runs on a free loopback port in a background daemon thread,
and is shut down cleanly when the native window closes.
"""

from __future__ import annotations

import os
import socket
import sys
import tempfile
import threading
import time
import traceback
from collections.abc import Callable
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import requests
import uvicorn

HOST = "127.0.0.1"
WINDOW_TITLE = "Jarvis"
WINDOW_WIDTH = 1100
WINDOW_HEIGHT = 740
READY_TIMEOUT = 20.0

# Lazily imported; tests can replace this module attribute with a fake.
webview: Any = None


def get_log_path() -> Path:
    """Return the safe log file used by the desktop launcher."""
    override = os.environ.get("JARVIS_GUI_LOG", "").strip()
    if override:
        return Path(override).expanduser()
    temp_dir = os.environ.get("TEMP") or os.environ.get("TMP") or tempfile.gettempdir()
    return Path(temp_dir) / "jarvis-gui.log"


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
    clock: Callable[[], float] | None = None,
    sleep: Callable[[float], None] | None = None,
    getter: Callable[..., Any] | None = None,
) -> bool:
    """Poll ``<url>/health`` until it responds OK or the timeout expires."""
    root = url.rstrip("/")
    health_url = root if root.endswith("/health") else f"{root}/health"
    now = time.monotonic if clock is None else clock
    pause = time.sleep if sleep is None else sleep
    get = requests.get if getter is None else getter
    deadline = now() + max(0.0, float(timeout))
    while True:
        try:
            response = get(health_url, timeout=0.5)
            status_code = int(getattr(response, "status_code", 0))
            if 200 <= status_code < 400:
                return True
        except Exception:
            pass
        if now() >= deadline:
            return False
        pause(poll_interval)


def load_app() -> Any:
    """Import and return the FastAPI app object directly."""
    from jarvis.api.server import app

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
        name="jarvis-uvicorn",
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
    title: str = WINDOW_TITLE,
    width: int = WINDOW_WIDTH,
    height: int = WINDOW_HEIGHT,
) -> None:
    """Open the native pywebview window pointing at the local server."""
    gui = _load_webview()
    gui.create_window(title=title, url=url, width=width, height=height)
    gui.start()


def main() -> int:
    configure_streams()
    server = None
    thread = None
    try:
        server, thread, url = start_server()
        if not wait_for_server(url):
            message = (
                f"Error: Jarvis server did not become ready at {url} "
                f"(see {get_log_path()})"
            )
            print(message, file=sys.stderr, flush=True)
            log_message(message)
            return 1
        launch_window(url)
        return 0
    except Exception as exc:
        detail = traceback.format_exc()
        message = f"Error: Could not start Jarvis desktop GUI: {exc}\n{detail}"
        print(message, file=sys.stderr, flush=True)
        log_message(message)
        return 1
    finally:
        if server is not None and thread is not None:
            stop_server(server, thread)


if __name__ == "__main__":
    raise SystemExit(main())
