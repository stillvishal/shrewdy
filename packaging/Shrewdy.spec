# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for the Shrewdy Windows desktop application.

Build from the repository root with:
    pyinstaller packaging\\Shrewdy.spec --noconfirm --clean

Produces a windowed, one-directory bundle at dist\\<APP_NAME>\\<APP_NAME>.exe
(default: dist\\Shrewdy\\Shrewdy.exe). Rename by changing APP_NAME below or
setting SHREWDY_APP_NAME. Drop an icon at packaging\\shrewdy.ico (or set
SHREWDY_ICON to an .ico path) and it is picked up automatically by PyInstaller.
Mutable user data is created under %APPDATA%\\Shrewdy at runtime; large
language models, user databases, and OCR model weights stay external.
"""

import os
from pathlib import Path

try:
    PACKAGING_DIR = Path(SPECPATH).resolve()
except NameError:
    PACKAGING_DIR = (
        Path(__file__).resolve().parent
        if "__file__" in globals()
        else Path.cwd() / "packaging"
    )
PROJECT_ROOT = PACKAGING_DIR.parent
UI_DIR = PROJECT_ROOT / "shrewdy" / "ui"
VOICES_DIR = PROJECT_ROOT / "voices"

# --- Branding knobs (change these to rename the app) ---
APP_NAME = os.environ.get("SHREWDY_APP_NAME", "Shrewdy").strip() or "Shrewdy"
ICON_FILE = Path(
    os.environ.get("SHREWDY_ICON", str(PACKAGING_DIR / "shrewdy.ico"))
).expanduser()
ICON_PATH = str(ICON_FILE) if ICON_FILE.is_file() else None

datas = [(str(UI_DIR), "shrewdy/ui")]
if ICON_PATH is not None:
    datas.append((ICON_PATH, "packaging"))

# Bundle only small default voice assets that ship alongside the project.
if VOICES_DIR.is_dir():
    for candidate in sorted(VOICES_DIR.iterdir()):
        if candidate.name == "wake.wav" or candidate.name.endswith(
            (".onnx", ".onnx.json")
        ):
            datas.append((str(candidate), "voices"))

try:
    from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs

    datas += collect_data_files("sqlite_vec")
    binaries = collect_dynamic_libs("sqlite_vec")
except Exception:
    binaries = []

hiddenimports = [
    # FastAPI / uvicorn (uvicorn loads loops and protocol backends dynamically).
    "fastapi",
    "fastapi.responses",
    "fastapi.staticfiles",
    "starlette",
    "starlette.responses",
    "starlette.staticfiles",
    "pydantic",
    "python_multipart",
    "multipart",
    "uvicorn",
    "uvicorn.config",
    "uvicorn.logging",
    "uvicorn.main",
    "uvicorn.server",
    "uvicorn.loops",
    "uvicorn.loops.auto",
    "uvicorn.loops.asyncio",
    "uvicorn.protocols",
    "uvicorn.protocols.http",
    "uvicorn.protocols.http.auto",
    "uvicorn.protocols.http.h11_impl",
    "uvicorn.protocols.http.httptools_impl",
    "uvicorn.protocols.websockets",
    "uvicorn.protocols.websockets.auto",
    "uvicorn.protocols.websockets.websockets_impl",
    "uvicorn.protocols.websockets.wsproto_impl",
    "uvicorn.lifespan",
    "uvicorn.lifespan.on",
    "uvicorn.lifespan.off",
    "uvicorn.lifespan.auto",
    # Native desktop shell.
    "webview",
    "webview.platforms.winforms",
    "webview.platforms.edgechromium",
    "webview.platforms.mshtml",
    "clr",
    # Local storage / RAG / documents.
    "sqlite3",
    "sqlite_vec",
    "requests",
    "fitz",
    "fpdf",
    "APScheduler",
    "apscheduler.schedulers.background",
    "win11toast",
    # Voice stack (imported lazily by shrewdy.voice).
    "numpy",
    "sounddevice",
    "soundfile",
    "openwakeword",
    "openwakeword.model",
    "faster_whisper",
    "piper",
    "piper_tts",
    # Application modules loaded lazily or via imports inside functions.
    "shrewdy",
    "shrewdy.api.server",
    "shrewdy.cli",
    "shrewdy.config",
    "shrewdy.desktop",
    "shrewdy.daemon",
    "shrewdy.prompt",
    "shrewdy.storage",
    "shrewdy.tools.registry",
    "shrewdy.voice.loop",
]

a = Analysis(
    [str(PROJECT_ROOT / "shrewdy" / "desktop.py")],
    pathex=[str(PROJECT_ROOT)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name=APP_NAME,
    icon=ICON_PATH,
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name=APP_NAME,
)
