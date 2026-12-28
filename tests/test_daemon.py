from datetime import datetime, timezone

import pytest

from shrewdy import daemon
from shrewdy.reminders import ReminderStore
from shrewdy.storage import Database

NOW = datetime(2026, 12, 25, 15, 0, tzinfo=timezone.utc)


class RecordingNotifier:
    def __init__(self):
        self.calls = []

    def notify(self, title, message):
        self.calls.append((title, message))


class FakeScheduler:
    def __init__(self):
        self.jobs = []
        self.started = False
        self.shutdown_calls = []

    def add_job(self, function, **kwargs):
        self.jobs.append((function, kwargs))

    def start(self):
        self.started = True

    def shutdown(self, wait=True):
        self.shutdown_calls.append(wait)
        self.started = False


def make_database(tmp_path):
    db = Database(tmp_path / "shrewdy.db")
    db.initialize()
    return db


def add_reminder(db, message="Stretch", due_at=NOW):
    store = ReminderStore(db, clock=lambda: NOW)
    return store.add(message, due_at)


def test_reminder_daemon_runs_once_immediately_and_schedules_interval(tmp_path):
    db = make_database(tmp_path)
    reminder = add_reminder(db)
    store = ReminderStore(db, clock=lambda: NOW)
    notifier = RecordingNotifier()
    worker = daemon.ReminderWorker(store, notifier, clock=lambda: NOW)
    scheduler = FakeScheduler()
    reminder_daemon = daemon.ReminderDaemon(
        worker, poll_seconds=5, scheduler_factory=lambda: scheduler
    )

    reminder_daemon.start()

    assert notifier.calls == [("Shrewdy reminder", "Stretch")]
    assert store.get(reminder.id).status == "fired"
    assert scheduler.started is True
    function, kwargs = scheduler.jobs[0]
    assert function == worker.run_once
    assert kwargs == {
        "trigger": "interval",
        "seconds": 5.0,
        "id": "reminder-tick",
        "replace_existing": True,
        "coalesce": True,
        "max_instances": 1,
    }

    with pytest.raises(RuntimeError, match="already running"):
        reminder_daemon.start()

    reminder_daemon.stop()
    reminder_daemon.stop()
    assert scheduler.shutdown_calls == [True]


@pytest.mark.parametrize("poll_seconds", [0, -5])
def test_reminder_daemon_rejects_non_positive_poll_interval(tmp_path, poll_seconds):
    db = make_database(tmp_path)
    store = ReminderStore(db, clock=lambda: NOW)
    worker = daemon.ReminderWorker(store, RecordingNotifier(), clock=lambda: NOW)

    with pytest.raises(ValueError, match="greater than zero"):
        daemon.ReminderDaemon(worker, poll_seconds=poll_seconds)


def test_parse_args_defaults_and_actions():
    args = daemon.parse_args([])

    assert args.poll_seconds == 15.0
    assert args.once is False
    assert args.install_startup is False
    assert args.uninstall_startup is False

    with pytest.raises(SystemExit):
        daemon.parse_args(["--once", "--install-startup"])
    with pytest.raises(SystemExit):
        daemon.parse_args(["--poll-seconds", "0"])


def test_serve_forever_stops_daemon_on_interrupt():
    class InterruptingEvent:
        def wait(self):
            raise KeyboardInterrupt

    class FakeDaemon:
        def __init__(self):
            self.started = False
            self.stopped = False

        def start(self):
            self.started = True

        def stop(self):
            self.stopped = True

    fake_daemon = FakeDaemon()
    previous_event = daemon.threading.Event
    daemon.threading.Event = InterruptingEvent
    try:
        assert daemon.serve_forever(fake_daemon) == 0
    finally:
        daemon.threading.Event = previous_event

    assert fake_daemon.started is True
    assert fake_daemon.stopped is True


def test_daemon_main_once_delivers_due_reminder(tmp_path, monkeypatch, capsys):
    db = make_database(tmp_path)
    reminder = add_reminder(db)
    notifier = RecordingNotifier()
    monkeypatch.setattr(daemon, "_configure_logging", lambda _path: None)

    code = daemon.main(
        ["--once"],
        db_path=db.path,
        notifier=notifier,
        clock=lambda: NOW,
    )

    assert code == 0
    assert "Delivered 1 reminder(s)." in capsys.readouterr().out
    assert notifier.calls == [("Shrewdy reminder", "Stretch")]
    store = ReminderStore(db, clock=lambda: NOW)
    assert store.get(reminder.id).status == "fired"


def test_daemon_main_once_with_nothing_due(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(daemon, "_configure_logging", lambda _path: None)

    code = daemon.main(
        ["--once"],
        db_path=tmp_path / "shrewdy.db",
        notifier=RecordingNotifier(),
        clock=lambda: NOW,
    )

    assert code == 0
    assert "Delivered 0 reminder(s)." in capsys.readouterr().out


def test_daemon_main_wires_poll_seconds_and_serve_loop(tmp_path, monkeypatch):
    captured = {}

    def fake_serve(reminder_daemon):
        captured["daemon"] = reminder_daemon
        return 0

    monkeypatch.setattr(daemon, "serve_forever", fake_serve)
    monkeypatch.setattr(daemon, "_configure_logging", lambda _path: None)

    code = daemon.main(
        ["--poll-seconds", "7.5"],
        db_path=tmp_path / "shrewdy.db",
        notifier=RecordingNotifier(),
        clock=lambda: NOW,
        scheduler_factory=FakeScheduler,
    )

    assert code == 0
    assert isinstance(captured["daemon"], daemon.ReminderDaemon)
    assert captured["daemon"].poll_seconds == 7.5


def test_daemon_main_reports_database_error(tmp_path, capsys):
    bad_path = tmp_path / "blocked"
    bad_path.mkdir()

    code = daemon.main(["--once"], db_path=bad_path, notifier=RecordingNotifier())

    assert code == 1
    assert "Could not open Shrewdy database" in capsys.readouterr().err


def test_install_and_uninstall_startup_launcher(tmp_path):
    executable = tmp_path / "python.exe"
    pythonw = tmp_path / "pythonw.exe"
    executable.write_text("", encoding="utf-8")
    pythonw.write_text("", encoding="utf-8")
    startup = tmp_path / "Startup"

    path = daemon.install_startup_launcher(
        python_executable=executable, startup_dir=startup
    )

    assert path == startup / daemon.STARTUP_FILENAME
    content = path.read_bytes().decode("utf-8")
    assert content.startswith("@echo off\r\n")
    assert f'start "" "{pythonw}" -m shrewdy.daemon\r\n' in content

    assert daemon.startup_launcher_path(startup) == path
    assert daemon.uninstall_startup_launcher(startup_dir=startup) is True
    assert not path.exists()
    assert daemon.uninstall_startup_launcher(startup_dir=startup) is False


def test_install_startup_falls_back_when_pythonw_missing(tmp_path):
    executable = tmp_path / "python.exe"
    executable.write_text("", encoding="utf-8")
    startup = tmp_path / "Startup"

    path = daemon.install_startup_launcher(
        python_executable=executable, startup_dir=startup
    )

    assert f'"{executable}" -m shrewdy.daemon' in path.read_text(encoding="utf-8")


def test_startup_directory_uses_appdata_on_windows(monkeypatch, tmp_path):
    monkeypatch.setattr(daemon, "_is_windows", lambda: True)
    monkeypatch.setenv("APPDATA", str(tmp_path / "Roaming"))

    path = daemon.startup_launcher_path()

    assert path == (
        tmp_path
        / "Roaming"
        / "Microsoft"
        / "Windows"
        / "Start Menu"
        / "Programs"
        / "Startup"
        / daemon.STARTUP_FILENAME
    )


def test_startup_directory_requires_windows(monkeypatch):
    monkeypatch.setattr(daemon, "_is_windows", lambda: False)

    with pytest.raises(daemon.StartupError, match="only supported on Windows"):
        daemon.startup_launcher_path()


def test_daemon_main_installs_and_uninstalls_startup(monkeypatch, tmp_path, capsys):
    startup = tmp_path / "Startup"
    monkeypatch.setattr(daemon, "_configure_logging", lambda _path: None)

    assert daemon.main(["--install-startup"], startup_dir=startup) == 0
    launcher = startup / daemon.STARTUP_FILENAME
    assert launcher.exists()
    assert "Installed reminder daemon launcher" in capsys.readouterr().out

    assert daemon.main(["--uninstall-startup"], startup_dir=startup) == 0
    assert not launcher.exists()
    assert "Removed reminder daemon launcher." in capsys.readouterr().out

    assert daemon.main(["--uninstall-startup"], startup_dir=startup) == 0
    assert "No reminder daemon launcher was installed." in capsys.readouterr().out
