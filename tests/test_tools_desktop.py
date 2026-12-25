from types import SimpleNamespace

import pytest

from jarvis.tools import desktop
from jarvis.tools.desktop import ToolError


@pytest.fixture
def linux(monkeypatch):
    monkeypatch.setattr(desktop, "_is_windows", lambda: False)
    monkeypatch.setattr(desktop.sys, "platform", "linux")


@pytest.fixture
def windows(monkeypatch):
    monkeypatch.setattr(desktop, "_is_windows", lambda: True)


@pytest.fixture
def startfile(monkeypatch, windows):
    opened = []
    monkeypatch.setattr(desktop.os, "startfile", opened.append, raising=False)
    return opened


@pytest.fixture
def popen(monkeypatch):
    calls = []

    def fake_popen(arguments, *args, **kwargs):
        calls.append((arguments, args, kwargs))
        return SimpleNamespace(pid=1234)

    monkeypatch.setattr(desktop.subprocess, "Popen", fake_popen)
    return calls


@pytest.fixture
def run(monkeypatch):
    calls = []

    def fake_run(command, *args, **kwargs):
        calls.append((command, args, kwargs))
        return SimpleNamespace(returncode=0, stdout="SUCCESS: killed", stderr="")

    monkeypatch.setattr(desktop.subprocess, "run", fake_run)
    return calls


@pytest.fixture
def home(tmp_path, monkeypatch):
    for name in ("Desktop", "Documents", "Downloads"):
        (tmp_path / name).mkdir()
    monkeypatch.setattr(desktop, "_home_dir", lambda: tmp_path)
    return tmp_path


def test_open_folder_windows_uses_startfile(home, startfile):
    result = desktop.open_folder("Downloads")

    assert result == {
        "status": "opened",
        "folder": "downloads",
        "path": str(home / "Downloads"),
    }
    assert startfile == [str(home / "Downloads")]


def test_open_folder_linux_uses_xdg_open(home, linux, popen):
    result = desktop.open_folder("desktop")

    assert result["folder"] == "desktop"
    assert popen == [(["xdg-open", str(home / "Desktop")], (), {})]


def test_open_folder_unknown_alias_raises(home, startfile):
    with pytest.raises(ToolError, match="Allowed folders: desktop, documents, downloads"):
        desktop.open_folder("secrets")

    assert startfile == []


@pytest.mark.parametrize("value", ["", "   ", None, 3])
def test_open_folder_invalid_value_raises(home, value):
    with pytest.raises(ToolError):
        desktop.open_folder(value)


def test_open_folder_missing_directory_raises(tmp_path, monkeypatch, startfile):
    monkeypatch.setattr(desktop, "_home_dir", lambda: tmp_path)

    with pytest.raises(ToolError, match="does not exist"):
        desktop.open_folder("Documents")


def test_launch_app_windows_uses_cmd_start(windows, popen):
    result = desktop.launch_app("chrome")

    assert result == {"status": "launched", "app": "chrome", "target": "chrome"}
    assert popen == [(["cmd", "/c", "start", "", "chrome"], (), {})]


def test_launch_app_spotify_windows_uses_protocol(windows, popen):
    result = desktop.launch_app("Spotify")

    assert result == {"status": "launched", "app": "spotify", "target": "spotify:"}
    assert popen == [(["cmd", "/c", "start", "", "spotify:"], (), {})]


def test_launch_app_linux_uses_xdg_open(linux, popen):
    desktop.launch_app("spotify")

    assert popen == [(["xdg-open", "spotify:"], (), {})]


def test_launch_app_unknown_raises(popen):
    with pytest.raises(ToolError, match="Allowed apps: chrome, spotify"):
        desktop.launch_app("notepad")

    assert popen == []


@pytest.mark.parametrize(
    ("game", "uri"),
    [
        ("apex", "steam://rungameid/1172470"),
        ("dota2", "steam://rungameid/570"),
    ],
)
def test_launch_game_stops_llama_before_opening_steam(
    game, uri, windows, monkeypatch
):
    events = []

    def fake_run(command, *args, **kwargs):
        events.append(("run", command))
        return SimpleNamespace(returncode=0, stdout="SUCCESS", stderr="")

    def fake_startfile(target):
        events.append(("startfile", target))

    monkeypatch.setattr(desktop.subprocess, "run", fake_run)
    monkeypatch.setattr(desktop.os, "startfile", fake_startfile, raising=False)

    result = desktop.launch_game(game)

    assert events == [
        ("run", ["taskkill", "/F", "/IM", "llama.exe"]),
        ("startfile", uri),
    ]
    assert result["game"] == game
    assert result["uri"] == uri
    assert result["llama_server"]["stopped"] is True


def test_launch_game_uses_configured_process_name(windows, monkeypatch, run):
    monkeypatch.setenv("JARVIS_LLAMA_PROCESS", "llama-server.exe")
    monkeypatch.setattr(desktop.os, "startfile", lambda _target: None, raising=False)

    result = desktop.launch_game("apex")

    assert run[0][0] == ["taskkill", "/F", "/IM", "llama-server.exe"]
    assert result["llama_server"]["process"] == "llama-server.exe"


def test_launch_game_continues_when_server_not_running(windows, monkeypatch):
    opened = []

    def fake_run(command, *args, **kwargs):
        return SimpleNamespace(
            returncode=128, stdout="", stderr="ERROR: The process not found."
        )

    monkeypatch.setattr(desktop.subprocess, "run", fake_run)
    monkeypatch.setattr(desktop.os, "startfile", opened.append, raising=False)

    result = desktop.launch_game("dota2")

    assert opened == ["steam://rungameid/570"]
    assert result["llama_server"]["stopped"] is False
    assert result["llama_server"]["returncode"] == 128


def test_launch_game_stop_oserror_is_reported_and_game_still_launches(
    windows, monkeypatch
):
    opened = []

    def fake_run(command, *args, **kwargs):
        raise FileNotFoundError("taskkill not found")

    monkeypatch.setattr(desktop.subprocess, "run", fake_run)
    monkeypatch.setattr(desktop.os, "startfile", opened.append, raising=False)

    result = desktop.launch_game("apex")

    assert opened == ["steam://rungameid/1172470"]
    assert result["llama_server"]["stopped"] is False
    assert "taskkill" in result["llama_server"]["detail"]


def test_launch_game_linux_uses_pkill_and_xdg_open(linux, run, popen):
    result = desktop.launch_game("apex")

    assert run[0][0] == ["pkill", "-f", "llama.exe"]
    assert popen == [(["xdg-open", "steam://rungameid/1172470"], (), {})]
    assert result["status"] == "launched"


def test_launch_game_unknown_does_not_stop_server(windows, run, monkeypatch):
    monkeypatch.setattr(desktop.os, "startfile", lambda _target: None, raising=False)

    with pytest.raises(ToolError, match="Allowed games: apex, dota2"):
        desktop.launch_game("ghost")

    assert run == []


def test_launch_game_open_failure_marks_server_stopped(windows, run, monkeypatch):
    def failing_startfile(_target):
        raise OSError("no protocol handler")

    monkeypatch.setattr(desktop.os, "startfile", failing_startfile, raising=False)

    with pytest.raises(ToolError) as excinfo:
        desktop.launch_game("apex")

    assert excinfo.value.stops_server is True
    assert "could not launch apex" in str(excinfo.value)
