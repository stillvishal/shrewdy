from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "start-shrewdy.bat"


def read_script() -> str:
    return SCRIPT.read_text(encoding="utf-8").replace("\r\n", "\n")


def test_start_script_exists_and_uses_windows_line_endings():
    data = SCRIPT.read_bytes()

    assert SCRIPT.is_file()
    assert b"\r\n" in data
    assert data.endswith(b"\r\n")
    assert b"\n" not in data.replace(b"\r\n", b"")


def test_start_script_starts_llama_serve_with_rtx_4050_flags_and_thinking_capable():
    script = read_script()

    assert (
        "llama serve -m %SHREWDY_MODEL_PATH% "
        "--port 9931 --host 0.0.0.0 --jinja -ngl 99 -fa on -c 8192"
    ) in script
    assert "D:\\torrent" not in script
    assert "if not defined SHREWDY_MODEL_PATH" in script
    assert "SHREWDY_MODEL_PATH is not set" in script
    assert "-WindowStyle Hidden" in script
    assert "--reasoning off" not in script


def test_start_script_runs_shrewdy_from_project_directory():
    script = read_script()

    assert 'pushd "%~dp0.."' in script
    assert "popd" in script
    assert r".venv-win\Scripts\python.exe" in script
    assert r".venv\Scripts\python.exe" in script
    assert "set \"SHREWDY_PYTHON=python\"" in script
    assert '"%SHREWDY_PYTHON%" -m shrewdy' in script
    assert script.index('pushd "%~dp0.."') < script.index("-m shrewdy")
    assert script.index("-m shrewdy") < script.index("popd")


def test_start_script_waits_and_stops_llama_service_after_shrewdy_exits():
    script = read_script()
    wait_index = script.index("timeout /t 8 /nobreak >nul")
    python_index = script.index("-m shrewdy")
    stop_index = script.index("llama service stop")

    assert wait_index < python_index < stop_index


def test_start_script_prefers_dedicated_voice_env_and_launches_unified_mode():
    script = read_script()

    assert (
        r'set "SHREWDY_PYTHON=%USERPROFILE%\.shrewdy-venv-win\Scripts\python.exe"'
        in script
    )
    assert r"C:\Users\Vishal" not in script
    assert r"%USERPROFILE%\.shrewdy-venv-win" in script
    assert (
        r'if not exist "%SHREWDY_PYTHON%" set '
        r'"SHREWDY_PYTHON=%USERPROFILE%\.jarvis-venv-win\Scripts\python.exe"'
        in script
    )
    assert '"%SHREWDY_PYTHON%" -m shrewdy --voice --stt-model small.en' in script
    dedicated = script.index(r"%USERPROFILE%\.shrewdy-venv-win")
    run_line = script.index("-m shrewdy --voice --stt-model small.en")
    assert dedicated < run_line
    assert "start-shrewdy-voice.bat" not in script
    assert not (SCRIPT.parent / "start-shrewdy-voice.bat").exists()


def test_start_script_checks_llama_health_before_starting_server():
    script = read_script()

    assert "http://127.0.0.1:9931/health" in script
    assert "if errorlevel 1 (" in script
    health_index = script.index("http://127.0.0.1:9931/health")
    start_index = script.index("llama serve -m")
    assert health_index < start_index
    assert script.index('pushd "%~dp0.."') < health_index
