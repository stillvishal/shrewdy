from __future__ import annotations

import sys
import threading
from collections.abc import Callable
from typing import Any

from .reminders import ReminderWorker

DEFAULT_REMINDER_POLL_SECONDS = 1.0


def _stderr_error(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


class BackgroundReminderPoller:
    """Poll due reminders on a daemon thread while the CLI waits at input."""

    def __init__(
        self,
        worker: ReminderWorker,
        *,
        poll_seconds: float = DEFAULT_REMINDER_POLL_SECONDS,
        error_fn: Callable[[str], None] | None = None,
        thread_factory: Callable[..., Any] | None = None,
        stop_event_factory: Callable[[], Any] | None = None,
    ) -> None:
        if poll_seconds <= 0:
            raise ValueError("poll_seconds must be greater than zero.")
        self._worker = worker
        self._poll_seconds = float(poll_seconds)
        self._error_fn = error_fn if error_fn is not None else _stderr_error
        self._thread_factory = thread_factory if thread_factory is not None else threading.Thread
        self._stop_event_factory = (
            stop_event_factory if stop_event_factory is not None else threading.Event
        )
        self._stop_event: Any = None
        self._thread: Any = None

    @property
    def poll_seconds(self) -> float:
        return self._poll_seconds

    def start(self) -> None:
        if self._thread is not None:
            raise RuntimeError("Reminder poller is already running.")
        stop_event = self._stop_event_factory()
        self._stop_event = stop_event
        thread = self._thread_factory(
            target=self._run,
            name="shrewdy-reminder-poller",
            daemon=True,
        )
        self._thread = thread
        thread.start()

    def _run(self) -> None:
        stop_event = self._stop_event
        while not stop_event.is_set():
            try:
                self._worker.run_once()
            except Exception as exc:
                self._error_fn(f"Reminder check failed: {type(exc).__name__}: {exc}")
            stop_event.wait(self._poll_seconds)

    def stop(self) -> None:
        thread = self._thread
        if thread is None:
            return
        self._thread = None
        stop_event = self._stop_event
        if stop_event is not None:
            stop_event.set()
        current = threading.current_thread()
        if thread is not current and hasattr(thread, "join"):
            thread.join(timeout=2.0)
