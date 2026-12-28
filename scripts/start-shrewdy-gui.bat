@echo off
title Shrewdy

:: Relaunch this GUI launcher hidden so no console window stays on screen.
if not defined SHREWDY_GUI_HIDDEN (
  set "SHREWDY_GUI_HIDDEN=1"
  powershell -NoProfile -Command "Start-Process -FilePath '%~f0' -WindowStyle Hidden"
  exit /b
)

:: Work from the project directory so UNC paths (\\wsl.localhost\...) work.
pushd "%~dp0.."

:: Use the dedicated Windows windowless Python first, with existing
:: fallbacks (including the legacy .jarvis-venv-win path).
set "SHREWDY_PYTHON=%USERPROFILE%\.shrewdy-venv-win\Scripts\pythonw.exe"
if not exist "%SHREWDY_PYTHON%" set "SHREWDY_PYTHON=%USERPROFILE%\.jarvis-venv-win\Scripts\pythonw.exe"
if not exist "%SHREWDY_PYTHON%" set "SHREWDY_PYTHON=.venv-win\Scripts\pythonw.exe"
if not exist "%SHREWDY_PYTHON%" set "SHREWDY_PYTHON=.venv\Scripts\pythonw.exe"
if not exist "%SHREWDY_PYTHON%" set "SHREWDY_PYTHON=pythonw"
if not exist "%USERPROFILE%\.shrewdy-venv-win\Scripts\pythonw.exe" if not exist "%USERPROFILE%\.jarvis-venv-win\Scripts\pythonw.exe" if not exist ".venv-win\Scripts\pythonw.exe" if not exist ".venv\Scripts\pythonw.exe" set "SHREWDY_PYTHON=python"

:: 1. Start llama serve hidden (no titled terminal window) only if 9931 is not already up
powershell -NoProfile -Command "try { $r = Invoke-WebRequest -UseBasicParsing -Uri 'http://127.0.0.1:9931/health' -TimeoutSec 2; if ($r.StatusCode -eq 200) { exit 0 } } catch {}; exit 1"
if errorlevel 1 (
  if not defined SHREWDY_MODEL_PATH (
    echo Error: SHREWDY_MODEL_PATH is not set. Set it to your Qwen3 GGUF model file, or start llama-server on http://127.0.0.1:9931 first.
    timeout /t 5 /nobreak >nul
  ) else (
    powershell -NoProfile -Command "Start-Process -WindowStyle Hidden -FilePath 'cmd.exe' -ArgumentList '/c','llama serve -m %SHREWDY_MODEL_PATH% --port 9931 --host 0.0.0.0 --jinja -ngl 99 -fa on -c 8192'"
    timeout /t 8 /nobreak >nul
  )
)

:: 2. Launch the FastAPI + pywebview desktop shell with windowless Python
start "" /WAIT "%SHREWDY_PYTHON%" shrewdy\desktop.py
popd

:: 3. Stop llama service when Shrewdy exits
llama service stop
