@echo off
title Jarvis Build
setlocal

:: Work from the project root so relative spec and dist paths resolve.
pushd "%~dp0.."

:: Prefer the dedicated Windows environment, with existing fallbacks.
set "JARVIS_PYTHON=%USERPROFILE%\.jarvis-venv-win\Scripts\python.exe"
if not exist "%JARVIS_PYTHON%" set "JARVIS_PYTHON=.venv-win\Scripts\python.exe"
if not exist "%JARVIS_PYTHON%" set "JARVIS_PYTHON=.venv\Scripts\python.exe"
if not exist "%JARVIS_PYTHON%" set "JARVIS_PYTHON=python"

echo Building Jarvis with PyInstaller...
"%JARVIS_PYTHON%" -m PyInstaller --noconfirm --clean packaging\Jarvis.spec
if errorlevel 1 (
  echo Error: PyInstaller build failed. Install PyInstaller in the environment first.
  popd
  exit /b 1
)

echo.
echo Bundle created at dist\Jarvis\Jarvis.exe
echo Reminder: run Inno Setup to create JarvisSetup.exe:
echo     iscc packaging\installer.iss
echo The installer will be written to dist\JarvisSetup.exe

popd
endlocal
