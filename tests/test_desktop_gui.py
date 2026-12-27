from pathlib import Path

import jarvis.desktop as desktop

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "start-jarvis-gui.bat"


class FakeResponse:
    def __init__(self, status_code):
        self.status_code = status_code


def test_wait_for_server_polls_until_health_succeeds_without_real_sleep():
    responses = [OSError("not ready"), FakeResponse(503), FakeResponse(200)]
    calls = []
    times = iter([0.0, 0.1, 0.2, 0.3])
    sleeps = []

    def fake_get(url, timeout):
        calls.append((url, timeout))
        result = responses.pop(0)
        if isinstance(result, Exception):
            raise result
        return result

    assert (
        desktop.wait_for_server(
            "http://127.0.0.1:9999",
            timeout=5.0,
            poll_interval=0.1,
            clock=lambda: next(times),
            sleep=sleeps.append,
            getter=fake_get,
        )
        is True
    )
    assert calls == [
        ("http://127.0.0.1:9999/health", desktop.READY_REQUEST_TIMEOUT),
        ("http://127.0.0.1:9999/health", desktop.READY_REQUEST_TIMEOUT),
        ("http://127.0.0.1:9999/health", desktop.READY_REQUEST_TIMEOUT),
    ]
    assert sleeps == [0.1, 0.1]


def test_wait_for_server_times_out():
    times = iter([0.0, 1.0])
    sleeps = []

    assert (
        desktop.wait_for_server(
            "http://127.0.0.1:9999/health",
            timeout=0.5,
            clock=lambda: next(times),
            sleep=sleeps.append,
            getter=lambda url, timeout: FakeResponse(500),
        )
        is False
    )
    assert sleeps == []


def test_desktop_main_launches_window_and_stops_server(monkeypatch):
    events = []

    class FakeServer:
        should_exit = False
        force_exit = False

    class FakeThread:
        def join(self, timeout=None):
            events.append(("join", timeout))

    monkeypatch.setattr(
        desktop,
        "start_server",
        lambda: (
            events.append("start") or FakeServer(),
            FakeThread(),
            "http://127.0.0.1:9999",
        ),
    )
    monkeypatch.setattr(desktop, "wait_for_server", lambda url: True)
    monkeypatch.setattr(
        desktop,
        "launch_window",
        lambda url: events.append(("window", url)),
    )

    assert desktop.main() == 0
    assert events[0] == "start"
    assert events[1] == ("window", "http://127.0.0.1:9999")
    assert events[2] == ("join", 5.0)


def test_desktop_main_stops_server_when_window_or_wait_fails(
    monkeypatch, tmp_path
):
    events = []
    log_file = tmp_path / "jarvis-gui.log"

    class FakeServer:
        should_exit = False
        force_exit = False

    class FakeThread:
        def join(self, timeout=None):
            events.append(("join", timeout))

    monkeypatch.setattr(desktop, "get_log_path", lambda: log_file)
    monkeypatch.setattr(
        desktop,
        "start_server",
        lambda: (
            FakeServer(),
            FakeThread(),
            "http://127.0.0.1:9999",
        ),
    )
    monkeypatch.setattr(desktop, "wait_for_server", lambda url: False)

    assert desktop.main() == 1
    assert ("join", 5.0) in events
    assert "did not become ready" in log_file.read_text(encoding="utf-8")


def test_start_server_passes_app_object_to_uvicorn_config(
    monkeypatch, tmp_path
):
    sentinel_app = object()
    config_calls = []
    server_calls = []
    thread_calls = []

    class FakeConfig:
        def __init__(self, app, **kwargs):
            config_calls.append((app, kwargs))

    class FakeServer:
        def __init__(self, config):
            self.config = config
            server_calls.append(config)

    class FakeThread:
        def __init__(self, target, args=(), daemon=None, name=None):
            self.target = target
            self.args = args
            self.daemon = daemon
            self.name = name
            thread_calls.append(self)

        def start(self):
            self.started = True

    monkeypatch.setattr(desktop, "load_app", lambda: sentinel_app)
    monkeypatch.setattr(desktop, "find_free_port", lambda host: 9123)
    monkeypatch.setattr(desktop.uvicorn, "Config", FakeConfig)
    monkeypatch.setattr(desktop.uvicorn, "Server", FakeServer)
    monkeypatch.setattr(desktop.threading, "Thread", FakeThread)

    server, thread, url = desktop.start_server(
        host="127.0.0.1",
        log_path=tmp_path / "jarvis-gui.log",
    )

    assert url == "http://127.0.0.1:9123"
    assert config_calls == [
        (
            sentinel_app,
            {"host": "127.0.0.1", "port": 9123, "log_level": "warning"},
        )
    ]
    assert len(server_calls) == 1
    assert thread.started is True
    assert thread.daemon is True
    assert thread.target is desktop._run_server


def test_start_server_default_app_is_imported_object_not_string(
    monkeypatch, tmp_path
):
    import jarvis.api.server as api_server

    captured = []

    class FakeConfig:
        def __init__(self, app, **kwargs):
            captured.append(app)

    class FakeServer:
        def __init__(self, config):
            pass

    class FakeThread:
        def __init__(self, *args, **kwargs):
            pass

        def start(self):
            pass

    monkeypatch.setattr(desktop, "find_free_port", lambda host: 9124)
    monkeypatch.setattr(desktop.uvicorn, "Config", FakeConfig)
    monkeypatch.setattr(desktop.uvicorn, "Server", FakeServer)
    monkeypatch.setattr(desktop.threading, "Thread", FakeThread)

    desktop.start_server(log_path=tmp_path / "jarvis-gui.log")

    assert captured == [api_server.app]
    assert isinstance(captured[0], object)
    assert not isinstance(captured[0], str)


def test_run_server_logs_background_thread_exceptions(tmp_path):
    log_file = tmp_path / "jarvis-gui.log"

    class BrokenServer:
        def run(self):
            raise RuntimeError("boom from uvicorn")

    desktop._run_server(BrokenServer(), log_path=log_file)

    text = log_file.read_text(encoding="utf-8")
    assert "uvicorn background server failed" in text
    assert "boom from uvicorn" in text


def test_run_server_logs_system_exit_startup_failures(tmp_path):
    log_file = tmp_path / "jarvis-gui.log"

    class ExitingServer:
        def run(self):
            raise SystemExit(1)

    desktop._run_server(ExitingServer(), log_path=log_file)

    text = log_file.read_text(encoding="utf-8")
    assert "uvicorn background server failed" in text
    assert "SystemExit: 1" in text


def test_configure_streams_redirects_missing_stdout_to_log_file(
    monkeypatch, tmp_path
):
    log_file = tmp_path / "jarvis-gui.log"
    original_stdout = desktop.sys.stdout
    monkeypatch.setattr(desktop.sys, "stdout", None)

    result = desktop.configure_streams(log_path=log_file)

    assert result == log_file
    assert desktop.sys.stdout is not None
    stream = desktop.sys.stdout
    print("pythonw output captured", file=stream, flush=True)
    stream.close()
    desktop.sys.stdout = original_stdout
    assert "pythonw output captured" in log_file.read_text(encoding="utf-8")


def test_wait_for_server_default_timeout_covers_slow_starts():
    import inspect

    default = inspect.signature(desktop.wait_for_server).parameters["timeout"].default
    assert default >= 60.0
    assert desktop.READY_TIMEOUT >= 60.0


def test_gui_launcher_script_uses_dedicated_env_and_launches_desktop_py():
    data = SCRIPT.read_bytes()
    script = data.decode("utf-8").replace("\r\n", "\n")

    assert SCRIPT.is_file()
    assert b"\r\n" in data
    assert data.endswith(b"\r\n")
    assert b"\n" not in data.replace(b"\r\n", b"")
    assert (
        r'set "JARVIS_PYTHON=%USERPROFILE%\.jarvis-venv-win\Scripts\pythonw.exe"'
        in script
    )
    assert r"%USERPROFILE%\.jarvis-venv-win" in script
    assert r"C:\Users\Vishal" not in script
    assert '"%JARVIS_PYTHON%" jarvis\\desktop.py' in script
    assert "python.exe" not in script
    assert 'pushd "%~dp0.."' in script
    assert "popd" in script
    assert "llama serve" in script
    assert "llama serve -m %JARVIS_MODEL_PATH%" in script
    assert "D:\\torrent" not in script
    assert "if not defined JARVIS_MODEL_PATH" in script
    assert "JARVIS_MODEL_PATH is not set" in script
    assert "-ngl 99 -fa on -c 8192" in script
    assert "--reasoning off" not in script
    assert "-WindowStyle Hidden" in script
    assert "JARVIS_GUI_HIDDEN" in script
