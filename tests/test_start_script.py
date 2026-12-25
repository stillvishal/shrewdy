from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "start-jarvis.bat"


def read_script() -> str:
    return SCRIPT.read_text(encoding="utf-8").replace("\r\n", "\n")


def test_start_script_exists_and_uses_windows_line_endings():
    assert SCRIPT.is_file()
    assert b"\r\n" in SCRIPT.read_bytes()


def test_start_script_starts_llama_server_with_rtx_4050_flags():
    script = read_script()

    assert 'set "LLAMA_TITLE=Jarvis llama-server"' in script
    assert 'set "LLAMA_MODEL=D:\\torrent\\Qwen3-4B-Q4_K_M.gguf"' in script
    assert 'set "JARVIS_LLAMA_PROCESS=llama-server.exe"' in script
    assert (
        'start "%LLAMA_TITLE%" cmd /k "title %LLAMA_TITLE% & llama-server '
        '-m "%LLAMA_MODEL%" --port 9931 --host 0.0.0.0 --jinja '
        '-ngl 99 -fa on -c 8192"'
    ) in script


def test_start_script_runs_jarvis_from_project_directory():
    script = read_script()

    assert 'set "PROJECT_DIR=%~dp0.."' in script
    assert 'pushd "%PROJECT_DIR%" || exit /b 1' in script
    assert script.index("pushd") < script.index("python -m jarvis")


def test_start_script_waits_and_cleans_up_llama_server_after_jarvis_exits():
    script = read_script()
    python_index = script.index("python -m jarvis")
    exit_capture_index = script.index('set "JARVIS_EXIT=%ERRORLEVEL%"')
    cleanup_index = script.index(
        'taskkill /FI "WINDOWTITLE eq %LLAMA_TITLE%*" /T /F >nul 2>&1'
    )

    assert "timeout /t 8 /nobreak >nul" in script
    assert script.index("timeout /t 8 /nobreak >nul") < python_index
    assert python_index < exit_capture_index < cleanup_index
    assert script.index("popd") < script.index("exit /b %JARVIS_EXIT%")
