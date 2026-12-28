from __future__ import annotations

import sys
from collections.abc import Callable
from typing import Protocol, TextIO


class NotificationError(RuntimeError):
    """Raised when a reminder notification could not be displayed."""


class Notifier(Protocol):
    def notify(self, title: str, message: str) -> None: ...


def _is_windows() -> bool:
    return sys.platform == "win32"


def _load_win11toast_notify() -> Callable[[str, str], object]:
    try:
        from win11toast import notify
    except ImportError as exc:
        raise NotificationError(
            "win11toast is not installed; install Shrewdy on Windows with "
            "`python -m pip install -e .`."
        ) from exc
    return notify


class WindowsToastNotifier:
    """Adapter around win11toast, injected so tests never show real toasts."""

    def __init__(
        self, notify_fn: Callable[[str, str], object] | None = None
    ) -> None:
        self._notify_fn = notify_fn

    def notify(self, title: str, message: str) -> None:
        notify_fn = self._notify_fn or _load_win11toast_notify()
        try:
            notify_fn(title, message)
        except Exception as exc:
            raise NotificationError(
                f"Windows toast notification failed: {type(exc).__name__}: {exc}"
            ) from exc


class ConsoleNotifier:
    """Fallback for development on non-Windows platforms."""

    def __init__(self, stream: TextIO | None = None) -> None:
        self._stream = stream

    def notify(self, title: str, message: str) -> None:
        stream = self._stream if self._stream is not None else sys.stdout
        print(f"[{title}] {message}", file=stream, flush=True)


class TerminalReminderNotifier:
    """Print reminders directly to the terminal with a bell, even while input is active."""

    def __init__(self, stream: TextIO | None = None) -> None:
        self._stream = stream

    def notify(self, title: str, message: str) -> None:
        stream = self._stream if self._stream is not None else sys.stdout
        print(f"\n\a[{title}] {message}", file=stream, flush=True)


def default_notifier() -> Notifier:
    if _is_windows():
        return WindowsToastNotifier()
    return ConsoleNotifier()
