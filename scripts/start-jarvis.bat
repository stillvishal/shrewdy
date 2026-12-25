@echo off
title Jarvis

:: 1. Start llama serve in its own titled window
start "Jarvis llama-server" llama serve -m "D:\torrent\Qwen3-4B-Q4_K_M.gguf" --port 9931 --host 0.0.0.0 --jinja -ngl 99 -fa on -c 8192

:: 2. Wait for Qwen3-4B to finish loading into VRAM
echo Waiting for Qwen3-4B to load on RTX 4050...
timeout /t 8 /nobreak >nul

:: 3. Run Jarvis from the project directory using the Windows .venv-win
pushd "%~dp0.."
set "JARVIS_PYTHON=.venv-win\Scripts\python.exe"
if not exist "%JARVIS_PYTHON%" set "JARVIS_PYTHON=.venv\Scripts\python.exe"
if not exist "%JARVIS_PYTHON%" set "JARVIS_PYTHON=python"
"%JARVIS_PYTHON%" -m jarvis
popd

:: 4. Stop llama service when Jarvis exits
echo.
echo Stopping llama service...
llama service stop
