@echo off
setlocal

:: --- Branding knobs: rename the app/installer by editing these lines ---
set "APP_NAME=Shrewdy"
set "OUTPUT_BASE_FILENAME=ShrewdySetup"
set "MY_APP_EXE_NAME=Shrewdy.exe"
title %APP_NAME% Build

:: Work from the project root so relative spec and dist paths resolve.
pushd "%~dp0.."

:: Prefer the dedicated Windows environment, keeping the legacy
:: .jarvis-venv-win path as a fallback for existing machines.
set "SHREWDY_PYTHON=%USERPROFILE%\.shrewdy-venv-win\Scripts\python.exe"
if not exist "%SHREWDY_PYTHON%" set "SHREWDY_PYTHON=%USERPROFILE%\.jarvis-venv-win\Scripts\python.exe"
if not exist "%SHREWDY_PYTHON%" set "SHREWDY_PYTHON=.venv-win\Scripts\python.exe"
if not exist "%SHREWDY_PYTHON%" set "SHREWDY_PYTHON=.venv\Scripts\python.exe"
if not exist "%SHREWDY_PYTHON%" set "SHREWDY_PYTHON=python"

:: Pass the app name to packaging\Shrewdy.spec.
set "SHREWDY_APP_NAME=%APP_NAME%"

echo Building %APP_NAME% with PyInstaller...
"%SHREWDY_PYTHON%" -m PyInstaller --noconfirm --clean packaging\Shrewdy.spec
if errorlevel 1 (
  echo Error: PyInstaller build failed. Install PyInstaller in the environment first.
  popd
  exit /b 1
)

echo.
echo Bundle created at dist\%APP_NAME%\%MY_APP_EXE_NAME%
echo Reminder: run Inno Setup to create %OUTPUT_BASE_FILENAME%.exe:
echo     iscc packaging\installer.iss
echo The installer will be written to dist\%OUTPUT_BASE_FILENAME%.exe
echo Update MyAppName, MyAppExeName, and OutputBaseFilename in packaging\installer.iss to match.

popd
endlocal
