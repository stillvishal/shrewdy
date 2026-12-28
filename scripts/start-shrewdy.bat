@echo off
title Shrewdy

:: Work from the project directory so UNC paths (\\wsl.localhost\...) work.
pushd "%~dp0.."

:: Use the dedicated Windows voice+text environment first, with existing
:: fallbacks (including the legacy .jarvis-venv-win path).
set "SHREWDY_PYTHON=%USERPROFILE%\.shrewdy-venv-win\Scripts\python.exe"
if not exist "%SHREWDY_PYTHON%" set "SHREWDY_PYTHON=%USERPROFILE%\.jarvis-venv-win\Scripts\python.exe"
if not exist "%SHREWDY_PYTHON%" set "SHREWDY_PYTHON=.venv-win\Scripts\python.exe"
if not exist "%SHREWDY_PYTHON%" set "SHREWDY_PYTHON=.venv\Scripts\python.exe"
if not exist "%SHREWDY_PYTHON%" set "SHREWDY_PYTHON=python"

:: 1. Start llama serve hidden (no terminal window) only if 9931 is not already up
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

:: 2. Launch one unified window: type messages or say "Hey Shrewdy"
"%SHREWDY_PYTHON%" -m shrewdy --voice --stt-model small.en
popd

:: 3. Stop llama service when Shrewdy exits
llama service stop
