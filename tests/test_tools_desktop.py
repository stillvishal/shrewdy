import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from shrewdy.tools import desktop
from shrewdy.tools.desktop import ToolError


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


@pytest.fixture
def cache_file(tmp_path, monkeypatch):
    path = tmp_path / "apps_cache.json"
    monkeypatch.setattr(desktop, "_apps_cache_path", lambda: path)
    return path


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


def test_launch_app_uses_cache_first_without_searching(
    windows, cache_file, startfile, monkeypatch
):
    cached_path = r"C:\Program Files\Chrome\chrome.exe"
    cache_file.write_text(json.dumps({"chrome": cached_path}), encoding="utf-8")

    def fail_search(*args):
        raise AssertionError("cache hit should not trigger a filesystem search")

    monkeypatch.setattr(desktop.shutil, "which", fail_search)
    monkeypatch.setattr(desktop, "_find_start_menu_shortcut", fail_search)

    result = desktop.launch_app("Chrome")

    assert result == {
        "status": "launched",
        "app": "Chrome",
        "path": cached_path,
        "source": "cache",
    }
    assert startfile == [cached_path]
    assert json.loads(cache_file.read_text(encoding="utf-8")) == {"chrome": cached_path}


def test_launch_app_finds_via_which_and_saves_cache(
    windows, cache_file, startfile, monkeypatch
):
    executable = r"C:\Tools\notepad.exe"
    which_calls = []

    def fake_which(app):
        which_calls.append(app)
        return executable

    def fail_shortcut(_app):
        raise AssertionError("shortcut discovery should not run after which succeeds")

    monkeypatch.setattr(desktop.shutil, "which", fake_which)
    monkeypatch.setattr(desktop, "_find_start_menu_shortcut", fail_shortcut)

    result = desktop.launch_app("Notepad")

    assert which_calls == ["Notepad"]
    assert result == {
        "status": "launched",
        "app": "Notepad",
        "path": executable,
        "source": "path",
    }
    assert startfile == [executable]
    assert json.loads(cache_file.read_text(encoding="utf-8")) == {
        "notepad": executable
    }


def test_launch_app_finds_start_menu_shortcut_and_saves_cache(
    windows, cache_file, startfile, monkeypatch, tmp_path
):
    shortcut = tmp_path / "Start Menu" / "Programs" / "Spotify.lnk"
    monkeypatch.setattr(desktop.shutil, "which", lambda _app: None)
    monkeypatch.setattr(
        desktop, "_find_start_menu_shortcut", lambda _app: shortcut
    )

    result = desktop.launch_app("spotify")

    assert result == {
        "status": "launched",
        "app": "spotify",
        "path": str(shortcut),
        "source": "start_menu",
    }
    assert startfile == [str(shortcut)]
    assert json.loads(cache_file.read_text(encoding="utf-8")) == {
        "spotify": str(shortcut)
    }


def test_launch_app_not_found_raises_without_saving(
    windows, cache_file, startfile, monkeypatch
):
    monkeypatch.setattr(desktop.shutil, "which", lambda _app: None)
    monkeypatch.setattr(desktop, "_find_start_menu_shortcut", lambda _app: None)
    monkeypatch.setattr(desktop, "_get_start_apps", lambda: [])

    with pytest.raises(ToolError, match="Could not find app 'ghost'"):
        desktop.launch_app("ghost")

    assert startfile == []
    assert not cache_file.exists()


def test_launch_app_corrupt_cache_is_ignored_and_rewritten(
    windows, cache_file, startfile, monkeypatch
):
    cache_file.write_text("{not valid json", encoding="utf-8")
    executable = r"C:\Tools\notepad.exe"
    monkeypatch.setattr(desktop.shutil, "which", lambda _app: executable)

    result = desktop.launch_app("notepad")

    assert result["source"] == "path"
    assert startfile == [executable]
    assert json.loads(cache_file.read_text(encoding="utf-8")) == {
        "notepad": executable
    }


def test_launch_app_save_preserves_existing_cache_entries(
    windows, cache_file, startfile, monkeypatch
):
    cache_file.write_text(json.dumps({"vlc": r"C:\vlc.exe"}), encoding="utf-8")
    executable = r"C:\Tools\notepad.exe"
    monkeypatch.setattr(desktop.shutil, "which", lambda _app: executable)

    desktop.launch_app("notepad")

    assert json.loads(cache_file.read_text(encoding="utf-8")) == {
        "notepad": executable,
        "vlc": r"C:\vlc.exe",
    }


@pytest.mark.parametrize("value", ["", "   ", None, 3])
def test_launch_app_invalid_value_raises(windows, cache_file, value, monkeypatch):
    monkeypatch.setattr(
        desktop.shutil,
        "which",
        lambda _app: (_ for _ in ()).throw(AssertionError("should not search")),
    )

    with pytest.raises(ToolError, match="non-empty app name"):
        desktop.launch_app(value)

    assert not cache_file.exists()


def test_launch_app_linux_uses_xdg_open(linux, popen, cache_file):
    result = desktop.launch_app("firefox")

    assert result == {"status": "launched", "app": "firefox", "target": "firefox"}
    assert popen == [(["xdg-open", "firefox"], (), {})]
    assert not cache_file.exists()


def test_find_start_menu_shortcut_prefers_exact_stem_match(monkeypatch):
    shortcuts = [
        Path("/sm/Google Chrome.lnk"),
        Path("/sm/Chrome Remote Desktop.lnk"),
        Path("/sm/Chrome.lnk"),
    ]
    monkeypatch.setattr(desktop, "_start_menu_shortcuts", lambda: shortcuts)

    assert desktop._find_start_menu_shortcut("chrome") == Path("/sm/Chrome.lnk")
    assert desktop._find_start_menu_shortcut("CHROME") == Path("/sm/Chrome.lnk")


def test_find_start_menu_shortcut_falls_back_to_substring(monkeypatch):
    shortcuts = [
        Path("/sm/Spotify.lnk"),
        Path("/sm/Google Chrome.lnk"),
    ]
    monkeypatch.setattr(desktop, "_start_menu_shortcuts", lambda: shortcuts)

    assert desktop._find_start_menu_shortcut("chrome") == Path(
        "/sm/Google Chrome.lnk"
    )
    assert desktop._find_start_menu_shortcut("potify") == Path("/sm/Spotify.lnk")
    assert desktop._find_start_menu_shortcut("missing") is None


def test_start_menu_shortcuts_discovers_user_and_all_users_lnk_files(
    tmp_path, monkeypatch
):
    appdata = tmp_path / "AppData" / "Roaming"
    programdata = tmp_path / "ProgramData"
    user_programs = appdata / "Microsoft" / "Windows" / "Start Menu" / "Programs"
    all_programs = programdata / "Microsoft" / "Windows" / "Start Menu" / "Programs"
    user_programs.mkdir(parents=True)
    all_programs.mkdir(parents=True)

    user_chrome = user_programs / "Google Chrome.lnk"
    all_dota = all_programs / "Dota 2.lnk"
    ignored_txt = user_programs / "readme.txt"
    for path in (user_chrome, all_dota, ignored_txt):
        path.write_text("", encoding="utf-8")

    monkeypatch.setenv("APPDATA", str(appdata))
    monkeypatch.setenv("ProgramData", str(programdata))
    monkeypatch.delenv("ALLUSERSPROFILE", raising=False)

    found = desktop._start_menu_shortcuts()

    assert found == sorted(
        [user_chrome, all_dota], key=lambda path: str(path).lower()
    )


def test_launch_app_falls_back_to_get_start_apps_and_launches_via_explorer(
    windows, cache_file, popen, monkeypatch
):
    start_apps = [
        {"Name": "Windows Terminal Preview", "AppID": "Preview!App"},
        {
            "Name": "Windows Terminal",
            "AppID": "Microsoft.WindowsTerminal_8wekyb3d8bbwe!App",
        },
    ]
    run_calls = []

    def fake_run(command, *args, **kwargs):
        run_calls.append((command, args, kwargs))
        return SimpleNamespace(
            returncode=0, stdout=json.dumps(start_apps), stderr=""
        )

    monkeypatch.setattr(desktop.shutil, "which", lambda _app: None)
    monkeypatch.setattr(desktop, "_find_start_menu_shortcut", lambda _app: None)
    monkeypatch.setattr(desktop.subprocess, "run", fake_run)

    result = desktop.launch_app("Windows Terminal")

    expected_uri = (
        "shell:AppsFolder\\Microsoft.WindowsTerminal_8wekyb3d8bbwe!App"
    )
    assert run_calls == [
        (
            [
                "powershell",
                "-NoProfile",
                "-Command",
                "Get-StartApps | ConvertTo-Json",
            ],
            (),
            {"capture_output": True, "text": True, "check": False, "timeout": 10},
        )
    ]
    assert result == {
        "status": "launched",
        "app": "Windows Terminal",
        "path": expected_uri,
        "source": "start_apps",
    }
    assert popen == [(["explorer.exe", expected_uri], (), {})]
    assert json.loads(cache_file.read_text(encoding="utf-8")) == {
        "windows terminal": expected_uri
    }


def test_launch_app_cached_shell_entry_uses_explorer_without_search(
    windows, cache_file, popen, monkeypatch
):
    uri = "shell:AppsFolder\\Microsoft.WindowsTerminal_8wekyb3d8bbwe!App"
    cache_file.write_text(json.dumps({"terminal": uri}), encoding="utf-8")

    def fail_search(*args, **kwargs):
        raise AssertionError("cache hit should not search or run powershell")

    monkeypatch.setattr(desktop.shutil, "which", fail_search)
    monkeypatch.setattr(desktop.subprocess, "run", fail_search)

    result = desktop.launch_app("Terminal")

    assert result == {
        "status": "launched",
        "app": "Terminal",
        "path": uri,
        "source": "cache",
    }
    assert popen == [(["explorer.exe", uri], (), {})]


def test_find_start_app_id_matches_exact_then_substring(monkeypatch):
    apps = [
        {"name": "App Beta", "app_id": "Beta!App"},
        {"name": "App", "app_id": "Exact!App"},
        {"name": "Other", "app_id": "Other!App"},
    ]
    monkeypatch.setattr(desktop, "_get_start_apps", lambda: apps)

    assert desktop._find_start_app_id("app") == "Exact!App"
    assert desktop._find_start_app_id("APP") == "Exact!App"
    assert desktop._find_start_app_id("beta") == "Beta!App"
    assert desktop._find_start_app_id("missing") is None


def test_get_start_apps_parses_single_object_output(monkeypatch):
    payload = json.dumps({"Name": "Solo", "AppID": "Solo!App"})
    monkeypatch.setattr(
        desktop.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(
            returncode=0, stdout=payload, stderr=""
        ),
    )

    assert desktop._get_start_apps() == [
        {"name": "Solo", "app_id": "Solo!App"}
    ]


@pytest.mark.parametrize(
    "completed",
    [
        SimpleNamespace(returncode=1, stdout="", stderr="powershell failed"),
        SimpleNamespace(returncode=0, stdout="not json", stderr=""),
        SimpleNamespace(returncode=0, stdout="", stderr=""),
        SimpleNamespace(returncode=0, stdout="[1, null, {}]", stderr=""),
    ],
)
def test_get_start_apps_handles_bad_output(completed, monkeypatch):
    monkeypatch.setattr(
        desktop.subprocess,
        "run",
        lambda *args, **kwargs: completed,
    )

    assert desktop._get_start_apps() == []


def test_get_start_apps_handles_missing_powershell(monkeypatch):
    def fake_run(*args, **kwargs):
        raise FileNotFoundError("powershell")

    monkeypatch.setattr(desktop.subprocess, "run", fake_run)

    assert desktop._get_start_apps() == []


def test_close_app_windows_maps_chrome_and_taskkills_without_shell(windows, run):
    result = desktop.close_app("Chrome")

    command, args, kwargs = run[0]
    assert command == ["taskkill", "/IM", "chrome.exe", "/F"]
    assert args == ()
    assert kwargs.get("shell") is not True
    assert result["status"] == "closed"
    assert result["app"] == "Chrome"
    assert result["process"] == "chrome.exe"
    assert result["message"] == "Closed Chrome (chrome.exe)."
    assert result["returncode"] == 0


def test_close_app_maps_spotify_and_reports_not_running(windows, monkeypatch):
    calls = []

    def fake_run(command, *args, **kwargs):
        calls.append(command)
        return SimpleNamespace(
            returncode=128,
            stdout="",
            stderr='ERROR: The process "Spotify.exe" not found.',
        )

    monkeypatch.setattr(desktop.subprocess, "run", fake_run)

    result = desktop.close_app("spotify")

    assert calls == [["taskkill", "/IM", "Spotify.exe", "/F"]]
    assert result["status"] == "not_running"
    assert result["process"] == "Spotify.exe"
    assert result["message"] == "spotify (Spotify.exe) is not running."
    assert result["returncode"] == 128


def test_close_app_uses_cache_then_executable_basename(windows, cache_file, monkeypatch):
    cache_file.write_text(
        json.dumps({"customapp": r"C:\Program Files\Custom\customapp.exe"}),
        encoding="utf-8",
    )
    calls = []

    def fake_run(command, *args, **kwargs):
        calls.append(command)
        return SimpleNamespace(returncode=0, stdout="SUCCESS", stderr="")

    monkeypatch.setattr(desktop.subprocess, "run", fake_run)

    result = desktop.close_app("customapp")

    assert calls == [["taskkill", "/IM", "customapp.exe", "/F"]]
    assert result["status"] == "closed"
    assert result["process"] == "customapp.exe"


def test_close_app_unknown_name_appends_exe_on_windows(windows, monkeypatch):
    monkeypatch.setattr(desktop, "_load_apps_cache", lambda: {})
    monkeypatch.setattr(desktop.shutil, "which", lambda _app: None)
    calls = []

    def fake_run(command, *args, **kwargs):
        calls.append(command)
        return SimpleNamespace(returncode=0, stdout="SUCCESS", stderr="")

    monkeypatch.setattr(desktop.subprocess, "run", fake_run)

    result = desktop.close_app("  MyApp  ")

    assert calls == [["taskkill", "/IM", "MyApp.exe", "/F"]]
    assert result["app"] == "MyApp"
    assert result["process"] == "MyApp.exe"


@pytest.mark.parametrize("value", ["", "   ", None, 3])
def test_close_app_invalid_value_raises_without_running(windows, run, value):
    with pytest.raises(ToolError, match="non-empty app name"):
        desktop.close_app(value)

    assert run == []


@pytest.mark.parametrize("value", ["chrome & calc", "chrome; rm -rf /", "*", "../evil.exe"])
def test_close_app_rejects_unsafe_process_names(windows, run, value):
    with pytest.raises(ToolError, match="Invalid app name"):
        desktop.close_app(value)

    assert run == []


def test_close_app_oserror_wrapped_as_tool_error(windows, monkeypatch):
    def fake_run(command, *args, **kwargs):
        raise FileNotFoundError("taskkill not found")

    monkeypatch.setattr(desktop.subprocess, "run", fake_run)

    with pytest.raises(ToolError, match="Could not close app 'spotify' \\(Spotify.exe\\)"):
        desktop.close_app("spotify")


def test_close_app_unexpected_taskkill_failure_raises(windows, monkeypatch):
    def fake_run(command, *args, **kwargs):
        return SimpleNamespace(returncode=5, stdout="", stderr="Access is denied.")

    monkeypatch.setattr(desktop.subprocess, "run", fake_run)

    with pytest.raises(ToolError, match="Access is denied"):
        desktop.close_app("spotify")


def test_close_app_linux_uses_pkill(linux, run):
    result = desktop.close_app("spotify")

    assert run[0][0] == ["pkill", "-f", "Spotify.exe"]
    assert result["status"] == "closed"


def test_close_app_linux_pkill_not_found_reports_not_running(linux, monkeypatch):
    def fake_run(command, *args, **kwargs):
        return SimpleNamespace(returncode=1, stdout="", stderr="")

    monkeypatch.setattr(desktop.subprocess, "run", fake_run)

    result = desktop.close_app("chrome")

    assert result["status"] == "not_running"
    assert result["process"] == "chrome.exe"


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
    monkeypatch.setenv("SHREWDY_LLAMA_PROCESS", "llama-server.exe")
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


def test_launch_game_can_skip_stopping_llama_in_cloud_mode(
    windows, run, monkeypatch
):
    opened = []
    monkeypatch.setattr(desktop.os, "startfile", opened.append, raising=False)

    result = desktop.launch_game("apex", stop_server=False)

    assert run == []
    assert opened == ["steam://rungameid/1172470"]
    assert result["status"] == "launched"
    assert result["llama_server"]["stopped"] is False
    assert result["llama_server"]["skipped"] is True
    assert "Cloud API mode" in result["llama_server"]["detail"]
