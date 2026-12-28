from pathlib import Path

import shrewdy.desktop as desktop

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "start-shrewdy-gui.bat"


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
    log_file = tmp_path / "shrewdy-gui.log"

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
        log_path=tmp_path / "shrewdy-gui.log",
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
    import shrewdy.api.server as api_server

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

    desktop.start_server(log_path=tmp_path / "shrewdy-gui.log")

    assert captured == [api_server.app]
    assert isinstance(captured[0], object)
    assert not isinstance(captured[0], str)


def test_run_server_logs_background_thread_exceptions(tmp_path):
    log_file = tmp_path / "shrewdy-gui.log"

    class BrokenServer:
        def run(self):
            raise RuntimeError("boom from uvicorn")

    desktop._run_server(BrokenServer(), log_path=log_file)

    text = log_file.read_text(encoding="utf-8")
    assert "uvicorn background server failed" in text
    assert "boom from uvicorn" in text


def test_run_server_logs_system_exit_startup_failures(tmp_path):
    log_file = tmp_path / "shrewdy-gui.log"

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
    log_file = tmp_path / "shrewdy-gui.log"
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
        r'set "SHREWDY_PYTHON=%USERPROFILE%\.shrewdy-venv-win\Scripts\pythonw.exe"'
        in script
    )
    assert r"%USERPROFILE%\.shrewdy-venv-win" in script
    assert (
        r'if not exist "%SHREWDY_PYTHON%" set '
        r'"SHREWDY_PYTHON=%USERPROFILE%\.jarvis-venv-win\Scripts\pythonw.exe"'
        in script
    )
    assert r"C:\Users\Vishal" not in script
    assert '"%SHREWDY_PYTHON%" shrewdy\\desktop.py' in script
    assert "python.exe" not in script
    assert 'pushd "%~dp0.."' in script
    assert "popd" in script
    assert "llama serve" in script
    assert "llama serve -m %SHREWDY_MODEL_PATH%" in script
    assert "D:\\torrent" not in script
    assert "if not defined SHREWDY_MODEL_PATH" in script
    assert "SHREWDY_MODEL_PATH is not set" in script
    assert "-ngl 99 -fa on -c 8192" in script
    assert "--reasoning off" not in script
    assert "-WindowStyle Hidden" in script
    assert "SHREWDY_GUI_HIDDEN" in script


def test_window_title_defaults_and_reflects_custom_assistant_name(monkeypatch):
    assert desktop.get_window_title({}) == "Shrewdy"
    assert desktop.get_window_title({"assistant_name": "  Friday  "}) == "Friday"
    monkeypatch.setattr(
        desktop,
        "_load_desktop_settings",
        lambda: {"assistant_name": "Ada"},
    )
    assert desktop.get_window_title() == "Ada"
    assert desktop.resolve_window_title() == "Ada"


def test_launch_window_uses_configured_title_and_bridge_updates_it(monkeypatch):
    created = []
    events = []

    class FakeWindow:
        def __init__(self):
            self.titles = []

        def set_title(self, title):
            self.titles.append(title)

    fake_window = FakeWindow()

    class FakeGui:
        def create_window(self, **kwargs):
            created.append(kwargs)
            return fake_window

        def start(self):
            events.append("start")

    monkeypatch.setattr(
        desktop,
        "_load_desktop_settings",
        lambda: {"assistant_name": "Friday"},
    )
    monkeypatch.setattr(desktop, "_load_webview", lambda: FakeGui())

    desktop.launch_window("http://127.0.0.1:9999")

    assert len(created) == 1
    assert created[0]["title"] == "Friday"
    assert created[0]["url"] == "http://127.0.0.1:9999"
    bridge = created[0]["js_api"]
    assert bridge.set_title("Ada") == "Ada"
    assert fake_window.titles == ["Ada"]
    assert events == ["start"]


def test_packaging_scripts_expose_branding_and_icon_hooks():
    root = Path(__file__).resolve().parents[1]
    spec = (root / "packaging" / "Shrewdy.spec").read_text(encoding="utf-8")
    iss = (root / "packaging" / "installer.iss").read_text(encoding="utf-8")
    build = (root / "scripts" / "build-windows.bat").read_text(
        encoding="utf-8"
    )

    assert 'APP_NAME = os.environ.get("SHREWDY_APP_NAME", "Shrewdy")' in spec
    assert "ICON_PATH" in spec and "icon=ICON_PATH" in spec
    assert 'shrewdy.ico' in spec
    assert '#define MyAppName "Shrewdy"' in iss
    assert '#define OutputBaseFilename "ShrewdySetup"' in iss
    assert '#define MyAppExeName "Shrewdy.exe"' in iss
    assert "OutputBaseFilename={#OutputBaseFilename}" in iss
    assert 'set "APP_NAME=Shrewdy"' in build
    assert 'set "OUTPUT_BASE_FILENAME=ShrewdySetup"' in build
    assert 'set "MY_APP_EXE_NAME=Shrewdy.exe"' in build
    assert "SHREWDY_APP_NAME" in build
    assert (
        r'if not exist "%SHREWDY_PYTHON%" set '
        r'"SHREWDY_PYTHON=%USERPROFILE%\.jarvis-venv-win\Scripts\python.exe"'
        in build
    )


def test_launch_window_passes_configured_icon_to_start(monkeypatch, tmp_path):
    icon = tmp_path / "custom.ico"
    icon.write_bytes(b"ico")
    created = []
    starts = []

    class FakeGui:
        def create_window(self, **kwargs):
            created.append(kwargs)
            return object()

        def start(self, icon=None):
            starts.append(icon)

    monkeypatch.setattr(
        desktop,
        "_load_desktop_settings",
        lambda: {"assistant_name": "Friday", "window_icon_path": str(icon)},
    )
    monkeypatch.setattr(desktop, "_load_webview", lambda: FakeGui())

    assert desktop.get_window_icon_path() == str(icon)
    desktop.launch_window("http://127.0.0.1:9999")

    assert len(created) == 1
    assert created[0]["title"] == "Friday"
    assert starts == [str(icon)]


def test_window_icon_falls_back_to_packaged_icon(monkeypatch, tmp_path):
    packaging = tmp_path / "packaging"
    packaging.mkdir()
    packaged_icon = packaging / "shrewdy.ico"
    packaged_icon.write_bytes(b"ico")
    monkeypatch.setattr(desktop, "PROJECT_ROOT", tmp_path)

    assert desktop.get_window_icon_path({}) == str(packaged_icon)
    assert (
        desktop.get_window_icon_path(
            {"window_icon_path": str(tmp_path / "missing.ico")}
        )
        == str(packaged_icon)
    )


def test_desktop_main_skips_llama_lifecycle_in_cloud_mode(
    monkeypatch, tmp_path
):
    events = []
    log_file = tmp_path / "shrewdy-gui.log"

    class FakeServer:
        should_exit = False
        force_exit = False

    class FakeThread:
        def join(self, timeout=None):
            events.append(("join", timeout))

    monkeypatch.setattr(desktop, "get_log_path", lambda: log_file)
    monkeypatch.setattr(
        desktop,
        "_load_desktop_settings",
        lambda: {
            "backend_mode": "cloud",
            "model_path": str(tmp_path / "model.gguf"),
        },
    )
    monkeypatch.setattr(
        desktop,
        "is_port_listening",
        lambda: events.append("probe") or False,
    )
    monkeypatch.setattr(
        desktop.subprocess,
        "Popen",
        lambda *args, **kwargs: events.append("spawn"),
    )
    monkeypatch.setattr(
        desktop,
        "stop_llama_server",
        lambda *args, **kwargs: events.append("stop"),
    )
    monkeypatch.setattr(
        desktop,
        "start_server",
        lambda: (
            FakeServer(),
            FakeThread(),
            "http://127.0.0.1:9999",
        ),
    )
    monkeypatch.setattr(desktop, "wait_for_server", lambda url: True)
    monkeypatch.setattr(
        desktop, "launch_window", lambda url: events.append(("window", url))
    )

    assert desktop.main() == 0
    assert "spawn" not in events
    assert "probe" not in events
    assert "stop" not in events
    assert ("window", "http://127.0.0.1:9999") in events
    assert "Cloud API mode enabled" in log_file.read_text(encoding="utf-8")
