@echo off
setlocal
set "PROJECT_DIR=%~dp0.."
set "LLAMA_TITLE=Jarvis llama-server"
set "LLAMA_MODEL=D:\torrent\Qwen3-4B-Q4_K_M.gguf"
set "JARVIS_LLAMA_PROCESS=llama-server.exe"

pushd "%PROJECT_DIR%" || exit /b 1

start "%LLAMA_TITLE%" cmd /k "title %LLAMA_TITLE% & llama-server -m "%LLAMA_MODEL%" --port 9931 --host 0.0.0.0 --jinja -ngl 99 -fa on -c 8192"

timeout /t 8 /nobreak >nul

python -m jarvis
set "JARVIS_EXIT=%ERRORLEVEL%"

taskkill /FI "WINDOWTITLE eq %LLAMA_TITLE%*" /T /F >nul 2>&1

popd
exit /b %JARVIS_EXIT%
