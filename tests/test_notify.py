import io
import sys
import types

import pytest

from shrewdy import notify
from shrewdy.notify import (
    ConsoleNotifier,
    NotificationError,
    TerminalReminderNotifier,
    WindowsToastNotifier,
    default_notifier,
)


def test_windows_toast_notifier_calls_injected_function():
    calls = []
    notifier = WindowsToastNotifier(lambda title, message: calls.append((title, message)))

    notifier.notify("Shrewdy reminder", "Stretch")

    assert calls == [("Shrewdy reminder", "Stretch")]


def test_windows_toast_notifier_wraps_failures():
    def failing(_title, _message):
        raise OSError("no notification service")

    with pytest.raises(NotificationError, match="no notification service"):
        WindowsToastNotifier(failing).notify("title", "body")


def test_windows_toast_notifier_imports_win11toast_lazily(monkeypatch):
    calls = []
    fake_module = types.SimpleNamespace(
        notify=lambda title, message: calls.append((title, message))
    )
    monkeypatch.setitem(sys.modules, "win11toast", fake_module)

    WindowsToastNotifier().notify("Shrewdy reminder", "Stretch")

    assert calls == [("Shrewdy reminder", "Stretch")]


def test_windows_toast_notifier_reports_missing_dependency(monkeypatch):
    monkeypatch.setitem(sys.modules, "win11toast", None)

    with pytest.raises(NotificationError, match="win11toast is not installed"):
        WindowsToastNotifier().notify("title", "body")


def test_console_notifier_writes_to_injected_stream():
    stream = io.StringIO()

    ConsoleNotifier(stream).notify("Shrewdy reminder", "Stretch")

    assert stream.getvalue() == "[Shrewdy reminder] Stretch\n"


def test_terminal_reminder_notifier_prints_bell_and_flushes():
    calls = []

    class RecordingStream:
        def write(self, text):
            calls.append(("write", text))

        def flush(self):
            calls.append(("flush", None))

    stream = RecordingStream()
    TerminalReminderNotifier(stream).notify("Shrewdy reminder", "Stretch")

    text = "".join(value for kind, value in calls if kind == "write")
    assert "Shrewdy reminder" in text
    assert "Stretch" in text
    assert "\a" in text
    assert calls[-1] == ("flush", None)


def test_default_notifier_selects_by_platform(monkeypatch):
    monkeypatch.setattr(notify, "_is_windows", lambda: True)
    assert isinstance(default_notifier(), WindowsToastNotifier)

    monkeypatch.setattr(notify, "_is_windows", lambda: False)
    assert isinstance(default_notifier(), ConsoleNotifier)
