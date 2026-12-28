from __future__ import annotations

import argparse
import logging
import os
import signal
import sqlite3
import sys
import threading
from collections.abc import Callable, Sequence
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any

from .clock import Clock, local_now
from .config import get_db_path
from .notify import Notifier, default_notifier
from .reminders import ReminderStore, ReminderWorker
from .storage import Database

DEFAULT_POLL_SECONDS = 15.0
STARTUP_FILENAME = "ShrewdyReminders.cmd"
LOG_FILENAME = "shrewdy.log"


class StartupError(RuntimeError):
    """Raised when the Windows Startup launcher cannot be managed."""


def _is_windows() -> bool:
    return os.name == "nt"


def _startup_directory() -> Path:
    if not _is_windows():
        raise StartupError("Startup installation is only supported on Windows.")
    appdata = os.environ.get("APPDATA", "").strip()
    if not appdata:
        raise StartupError(
            "APPDATA is not set; cannot locate the Windows Startup folder."
        )
    return (
        Path(appdata)
        / "Microsoft"
        / "Windows"
        / "Start Menu"
        / "Programs"
        / "Startup"
    )


def _resolve_launch_directory(startup_dir: str | Path | None) -> Path:
    if startup_dir is not None:
        return Path(startup_dir)
    return _startup_directory()


def _pythonw_executable(python_executable: str | Path | None = None) -> Path:
    executable = Path(python_executable) if python_executable else Path(sys.executable)
    windowless = executable.with_name("pythonw.exe")
    if windowless.exists():
        return windowless
    return executable


def startup_launcher_path(startup_dir: str | Path | None = None) -> Path:
    return _resolve_launch_directory(startup_dir) / STARTUP_FILENAME


def install_startup_launcher(
    *,
    python_executable: str | Path | None = None,
    startup_dir: str | Path | None = None,
) -> Path:
    directory = _resolve_launch_directory(startup_dir)
    pythonw = _pythonw_executable(python_executable)
    path = directory / STARTUP_FILENAME
    try:
        directory.mkdir(parents=True, exist_ok=True)
        content = (
            "@echo off\r\n"
            f'start "" "{pythonw}" -m shrewdy.daemon\r\n'
        )
        path.write_bytes(content.encode("utf-8"))
    except OSError as exc:
        raise StartupError(f"Could not write startup launcher {path}: {exc}") from exc
    return path


def uninstall_startup_launcher(
    *, startup_dir: str | Path | None = None
) -> bool:
    path = _resolve_launch_directory(startup_dir) / STARTUP_FILENAME
    try:
        path.unlink()
    except FileNotFoundError:
        return False
    except OSError as exc:
        raise StartupError(f"Could not remove startup launcher {path}: {exc}") from exc
    return True


def _default_scheduler_factory() -> Any:
    try:
        from apscheduler.schedulers.background import BackgroundScheduler
    except ImportError as exc:
        raise RuntimeError(
            "APScheduler is required to run the reminder daemon. "
            "Run `python -m pip install -e .` to install dependencies."
        ) from exc
    return BackgroundScheduler()


class ReminderDaemon:
    def __init__(
        self,
        worker: ReminderWorker,
        *,
        poll_seconds: float = DEFAULT_POLL_SECONDS,
        scheduler_factory: Callable[[], Any] | None = None,
    ) -> None:
        if poll_seconds <= 0:
            raise ValueError("poll_seconds must be greater than zero.")
        self._worker = worker
        self._poll_seconds = float(poll_seconds)
        self._scheduler_factory = scheduler_factory or _default_scheduler_factory
        self._scheduler: Any = None

    @property
    def poll_seconds(self) -> float:
        return self._poll_seconds

    def start(self) -> None:
        if self._scheduler is not None:
            raise RuntimeError("Reminder daemon is already running.")
        scheduler = self._scheduler_factory()
        self._worker.run_once()
        scheduler.add_job(
            self._worker.run_once,
            trigger="interval",
            seconds=self._poll_seconds,
            id="reminder-tick",
            replace_existing=True,
            coalesce=True,
            max_instances=1,
        )
        scheduler.start()
        self._scheduler = scheduler

    def stop(self) -> None:
        if self._scheduler is None:
            return
        scheduler = self._scheduler
        self._scheduler = None
        scheduler.shutdown(wait=True)


def serve_forever(daemon: ReminderDaemon) -> int:
    daemon.start()
    stop_event = threading.Event()
    previous_handlers: dict[int, Any] = {}

    def request_stop(_signum: int, _frame: Any) -> None:
        stop_event.set()

    for name in ("SIGINT", "SIGTERM"):
        signum = getattr(signal, name, None)
        if signum is None:
            continue
        try:
            previous_handlers[signum] = signal.getsignal(signum)
            signal.signal(signum, request_stop)
        except (ValueError, OSError):
            continue

    try:
        stop_event.wait()
    except KeyboardInterrupt:
        pass
    finally:
        for signum, handler in previous_handlers.items():
            try:
                signal.signal(signum, handler)
            except (ValueError, OSError):
                pass
        daemon.stop()
    return 0


def _positive_seconds(raw: str) -> float:
    try:
        value = float(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a number") from exc
    if value <= 0:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return value


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m shrewdy.daemon",
        description="Deliver Shrewdy reminders independently of llama-server.",
    )
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument(
        "--install-startup",
        action="store_true",
        help="Install a Windows Startup-folder launcher for the reminder daemon.",
    )
    actions.add_argument(
        "--uninstall-startup",
        action="store_true",
        help="Remove the reminder daemon's Windows Startup-folder launcher.",
    )
    actions.add_argument(
        "--once",
        action="store_true",
        help="Deliver due reminders once and exit (useful for testing).",
    )
    parser.add_argument(
        "--poll-seconds",
        type=_positive_seconds,
        default=DEFAULT_POLL_SECONDS,
        help="How often to check for due reminders (default: %(default)s).",
    )
    return parser.parse_args(argv)


def _safe_print(message: str) -> None:
    # pythonw.exe can launch the daemon with sys.stdout/stderr set to None.
    stream = sys.stderr if message.startswith("Error:") else sys.stdout
    if stream is not None:
        print(message, file=stream)


def _configure_logging(log_path: Path) -> None:
    try:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        handler: logging.Handler = RotatingFileHandler(
            log_path, maxBytes=1_000_000, backupCount=1, encoding="utf-8"
        )
    except OSError:
        handler = logging.NullHandler()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=[handler],
        force=True,
    )


def main(
    argv: Sequence[str] | None = None,
    *,
    db_path: str | Path | None = None,
    notifier: Notifier | None = None,
    clock: Clock | None = None,
    scheduler_factory: Callable[[], Any] | None = None,
    startup_dir: str | Path | None = None,
) -> int:
    args = parse_args(argv)

    if args.install_startup:
        try:
            path = install_startup_launcher(startup_dir=startup_dir)
        except StartupError as exc:
            _safe_print(f"Error: {exc}")
            return 1
        _safe_print(f"Installed reminder daemon launcher: {path}")
        return 0

    if args.uninstall_startup:
        try:
            removed = uninstall_startup_launcher(startup_dir=startup_dir)
        except StartupError as exc:
            _safe_print(f"Error: {exc}")
            return 1
        if removed:
            _safe_print("Removed reminder daemon launcher.")
        else:
            _safe_print("No reminder daemon launcher was installed.")
        return 0

    database = Database(db_path if db_path is not None else get_db_path())
    try:
        database.initialize()
    except (OSError, sqlite3.Error, RuntimeError) as exc:
        _safe_print(f"Error: Could not open Shrewdy database at {database.path}: {exc}")
        return 1

    _configure_logging(database.path.with_name(LOG_FILENAME))
    active_clock = clock if clock is not None else local_now
    store = ReminderStore(database, clock=active_clock)
    active_notifier = notifier if notifier is not None else default_notifier()
    worker = ReminderWorker(store, active_notifier, clock=active_clock)

    if args.once:
        delivered = worker.run_once()
        _safe_print(f"Delivered {delivered} reminder(s).")
        return 0

    daemon = ReminderDaemon(
        worker,
        poll_seconds=args.poll_seconds,
        scheduler_factory=scheduler_factory,
    )
    try:
        return serve_forever(daemon)
    except RuntimeError as exc:
        _safe_print(f"Error: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
