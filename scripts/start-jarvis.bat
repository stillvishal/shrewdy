@echo off
title Jarvis

:: Work from the project directory so UNC paths (\\wsl.localhost\...) work.
pushd "%~dp0.."

:: Use the dedicated Windows voice+text environment first, with existing fallbacks.
set "JARVIS_PYTHON=C:\Users\Vishal\.jarvis-venv-win\Scripts\python.exe"
if not exist "%JARVIS_PYTHON%" set "JARVIS_PYTHON=.venv-win\Scripts\python.exe"
if not exist "%JARVIS_PYTHON%" set "JARVIS_PYTHON=.venv\Scripts\python.exe"
if not exist "%JARVIS_PYTHON%" set "JARVIS_PYTHON=python"

:: 1. Start llama serve in its own titled window only if 9931 is not already up
powershell -NoProfile -Command "try { $r = Invoke-WebRequest -UseBasicParsing -Uri 'http://127.0.0.1:9931/health' -TimeoutSec 2; if ($r.StatusCode -eq 200) { exit 0 } } catch {}; exit 1"
if errorlevel 1 (
  start "Jarvis llama-server" llama serve -m "D:\torrent\Qwen3-4B-Q4_K_M.gguf" --port 9931 --host 0.0.0.0 --jinja -ngl 99 -fa on -c 8192
  echo Waiting for Qwen3-4B to load on RTX 4050...
  timeout /t 8 /nobreak >nul
)

:: 2. Launch one unified window: type messages or say "Hey Jarvis"
"%JARVIS_PYTHON%" -m jarvis --voice --stt-model small.en
popd

:: 3. Stop llama service when Jarvis exits
echo.
echo Stopping llama service...
llama service stop
