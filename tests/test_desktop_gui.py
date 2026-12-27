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
        ("http://127.0.0.1:9999/health", 0.5),
        ("http://127.0.0.1:9999/health", 0.5),
        ("http://127.0.0.1:9999/health", 0.5),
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


def test_desktop_main_stops_server_when_window_or_wait_fails(monkeypatch):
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
            FakeServer(),
            FakeThread(),
            "http://127.0.0.1:9999",
        ),
    )
    monkeypatch.setattr(desktop, "wait_for_server", lambda url: False)

    assert desktop.main() == 1
    assert ("join", 5.0) in events


def test_gui_launcher_script_uses_dedicated_env_and_launches_desktop_py():
    data = SCRIPT.read_bytes()
    script = data.decode("utf-8").replace("\r\n", "\n")

    assert SCRIPT.is_file()
    assert b"\r\n" in data
    assert data.endswith(b"\r\n")
    assert b"\n" not in data.replace(b"\r\n", b"")
    assert (
        r'set "JARVIS_PYTHON=C:\Users\Vishal\.jarvis-venv-win\Scripts\python.exe"'
        in script
    )
    assert '"%JARVIS_PYTHON%" jarvis\\desktop.py' in script
    assert 'pushd "%~dp0.."' in script
    assert "popd" in script
    assert "llama serve" in script
    assert "-ngl 99 -fa on -c 8192" in script
    assert "--reasoning off" not in script
