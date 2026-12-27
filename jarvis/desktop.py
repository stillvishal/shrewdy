"""Desktop GUI launcher: local FastAPI server + pywebview window.

Can be started as ``python -m jarvis.desktop`` or ``python jarvis/desktop.py``.
The FastAPI server runs on a free loopback port in a background daemon thread,
and is shut down cleanly when the native window closes.
"""

from __future__ import annotations

import socket
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import requests
import uvicorn

if __package__ in (None, ""):  # Allow running `python jarvis/desktop.py`.
    project_root = str(Path(__file__).resolve().parent.parent)
    if project_root not in sys.path:
        sys.path.insert(0, project_root)

APP_REF = "jarvis.api.server:app"
HOST = "127.0.0.1"
WINDOW_TITLE = "Jarvis"
WINDOW_WIDTH = 1100
WINDOW_HEIGHT = 740

# Lazily imported; tests can replace this module attribute with a fake.
webview: Any = None


def find_free_port(host: str = HOST) -> int:
    """Reserve and return an available TCP port on the loopback interface."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


def wait_for_server(
    url: str,
    *,
    timeout: float = 15.0,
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


def start_server(
    *,
    app_ref: str = APP_REF,
    host: str = HOST,
    port: int | None = None,
    log_level: str = "warning",
) -> tuple[Any, threading.Thread, str]:
    """Start uvicorn in a daemon thread and return (server, thread, url)."""
    chosen_port = find_free_port(host) if port is None else int(port)
    config = uvicorn.Config(
        app_ref,
        host=host,
        port=chosen_port,
        log_level=log_level,
    )
    server = uvicorn.Server(config)
    thread = threading.Thread(
        target=server.run,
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
    server = None
    thread = None
    try:
        server, thread, url = start_server()
        if not wait_for_server(url):
            print(
                f"Error: Jarvis server did not become ready at {url}",
                file=sys.stderr,
            )
            return 1
        launch_window(url)
        return 0
    except Exception as exc:
        print(f"Error: Could not start Jarvis desktop GUI: {exc}", file=sys.stderr)
        return 1
    finally:
        if server is not None and thread is not None:
            stop_server(server, thread)


if __name__ == "__main__":
    raise SystemExit(main())
