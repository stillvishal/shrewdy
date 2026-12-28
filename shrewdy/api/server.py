"""FastAPI backend for the local Shrewdy desktop GUI.

The server wraps the existing CLI tool loop, SQLite services, and optional
UnifiedVoiceLoop wake-word listener. Chat turns and voice turns share one
history, services, client, and lock so they never interleave.
"""

from __future__ import annotations

import json
import math
import os
import queue
import re
import sys
import tempfile
import threading
import time
import warnings
from collections.abc import Callable, Iterator
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse
from uuid import uuid4

import numpy as np
import requests
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, field_validator

from .. import cli as cli_module
from ..cli import run_turn as _imported_run_turn
from ..cli import strip_markdown
from ..client import ShrewdyClient, resolve_backend_config
from ..config import (
    get_base_url,
    get_db_path,
    get_model,
    get_piper_voice_path,
    get_stt_model,
    get_timeout,
    get_uploads_dir,
    get_wake_threshold,
    get_wake_word,
)
from ..notify import default_notifier
from ..poller import BackgroundReminderPoller
from ..prompt import Message
from ..reminders import ReminderWorker
from ..services import ShrewdyServices
from ..settings import (
    AVATAR_EXTENSIONS,
    AVATAR_MODES,
    BACKEND_MODES,
    DEFAULT_API_BASE_URL,
    DEFAULT_API_KEY,
    DEFAULT_API_MODEL,
    DEFAULT_ASSISTANT_NAME,
    DEFAULT_AVATAR_DIR,
    DEFAULT_AVATAR_IDLE_PATH,
    DEFAULT_AVATAR_MODE,
    DEFAULT_AVATAR_TYPING_PATH,
    DEFAULT_BACKEND_MODE,
    DEFAULT_LLAMA_SERVER_PATH,
    DEFAULT_MODEL_PATH,
    DEFAULT_SETUP_COMPLETED,
    DEFAULT_WAKE_WORD_MODEL,
    DEFAULT_WAKE_WORD_THRESHOLD,
    DEFAULT_WINDOW_ICON_PATH,
    ICON_EXTENSIONS,
    SettingsStore,
    is_masked_api_key,
    mask_api_key,
    resolve_avatar_asset,
    resolve_icon_file,
)
from ..storage import Database
from ..thinking import normalize_think_mode, resolve_enable_thinking
from ..voice import loop as voice_loop_module
from ..voice.audio import SAMPLE_RATE, AudioCapture
from ..voice.errors import VoiceError
from ..voice.loop import create_voice_loop as _imported_create_voice_loop
from ..voice.stt import WhisperTranscriber

run_turn = _imported_run_turn
create_voice_loop = _imported_create_voice_loop

UI_DIR = Path(__file__).resolve().parent.parent / "ui"
UPLOAD_DIR = get_uploads_dir()
MAX_ATTACHMENT_CHARS = 20000
TEXT_EXTENSIONS = {
    ".txt",
    ".md",
    ".markdown",
    ".py",
    ".json",
    ".csv",
    ".tsv",
    ".js",
    ".jsx",
    ".ts",
    ".tsx",
    ".html",
    ".htm",
    ".css",
    ".scss",
    ".xml",
    ".yaml",
    ".yml",
    ".toml",
    ".ini",
    ".cfg",
    ".conf",
    ".log",
    ".rst",
    ".sql",
    ".sh",
    ".bat",
    ".ps1",
    ".c",
    ".h",
    ".cpp",
    ".hpp",
    ".java",
    ".go",
    ".rs",
    ".rb",
    ".php",
    ".gitignore",
}
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}

_OCR_READER: Any = None
_OCR_LOCK = threading.Lock()
EASYOCR_DETECTION_MODEL = "craft_mlt_25k.pth"
EASYOCR_RECOGNITION_MODEL = "english_g2.pth"



def _resolve_run_turn() -> Callable[..., Any]:
    if run_turn is not _imported_run_turn:
        return run_turn
    return getattr(cli_module, "run_turn", run_turn)


def _resolve_create_voice_loop() -> Callable[..., Any]:
    if create_voice_loop is not _imported_create_voice_loop:
        return create_voice_loop
    return getattr(voice_loop_module, "create_voice_loop", create_voice_loop)


class DictationController:
    """Thread-safe continuous microphone capture for start/stop dictation."""

    def __init__(
        self,
        *,
        capture_factory: Callable[[], Any] | None = None,
        thread_factory: Callable[..., Any] | None = None,
    ) -> None:
        self._capture_factory = capture_factory
        self._thread_factory = thread_factory
        self._lock = threading.Lock()
        self._recording = False
        self._capture: Any = None
        self._thread: Any = None
        self._stop_event: Any = None
        self._chunks: list[Any] = []
        self._errors: list[Any] = []

    @property
    def recording(self) -> bool:
        with self._lock:
            return self._recording

    @staticmethod
    def _default_thread_factory(
        *, target: Callable[[], None], daemon: bool = True, name: str = "shrewdy-dictation"
    ) -> Any:
        return threading.Thread(target=target, daemon=daemon, name=name)

    def start(self) -> bool:
        """Open the microphone and collect chunks until stop() is called."""
        with self._lock:
            if self._recording:
                return False
            factory = self._capture_factory or AudioCapture
            capture = factory()
            open_fn = getattr(capture, "open", None)
            if callable(open_fn):
                open_fn()
            stop_event = threading.Event()
            chunks: list[Any] = []
            errors: list[Any] = []

            def worker() -> None:
                while not stop_event.is_set():
                    try:
                        chunk = capture.read_chunk()
                    except Exception as exc:
                        if not stop_event.is_set():
                            errors.append(exc)
                        break
                    if chunk is None:
                        continue
                    array = np.asarray(chunk, dtype=np.int16).reshape(-1)
                    if array.size:
                        chunks.append(array)

            thread_factory = self._thread_factory or self._default_thread_factory
            thread = thread_factory(
                target=worker,
                daemon=True,
                name="shrewdy-dictation",
            )
            self._capture = capture
            self._thread = thread
            self._stop_event = stop_event
            self._chunks = chunks
            self._errors = errors
            self._recording = True
            try:
                thread.start()
            except Exception as exc:
                self._recording = False
                self._capture = None
                self._thread = None
                self._stop_event = None
                self._chunks = []
                self._errors = []
                close_fn = getattr(capture, "close", None)
                if callable(close_fn):
                    try:
                        close_fn()
                    except Exception:
                        pass
                raise VoiceError(f"Could not start dictation thread: {exc}") from exc
            return True

    def stop(self) -> Any:
        """Stop capture, close the microphone, and return collected PCM."""
        with self._lock:
            if not self._recording:
                raise VoiceError("Dictation is not currently recording.")
            self._recording = False
            stop_event = self._stop_event
            capture = self._capture
            thread = self._thread
            chunks = self._chunks
            errors = self._errors
            self._stop_event = None
            self._capture = None
            self._thread = None
            self._chunks = []
            self._errors = []

            if stop_event is not None:
                stop_event.set()
            if capture is not None:
                close_fn = getattr(capture, "close", None)
                if callable(close_fn):
                    try:
                        close_fn()
                    except Exception:
                        pass
            join = getattr(thread, "join", None)
            if callable(join):
                try:
                    join(timeout=2.0)
                except Exception:
                    pass

            if not chunks and errors:
                raise VoiceError(f"Microphone capture failed: {errors[0]}")
            if not chunks:
                return np.zeros(0, dtype=np.int16)
            return np.concatenate(chunks).astype(np.int16, copy=False)


def _sanitize_filename(filename: str | None) -> str:
    raw = str(filename or "").replace("\\", "/")
    name = raw.rsplit("/", 1)[-1].strip()
    suffix = Path(name).suffix[:16]
    stem = Path(name).stem if suffix else name
    safe_stem = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("._")
    safe_suffix = re.sub(r"[^A-Za-z0-9.]+", "", suffix)
    if not safe_stem:
        safe_stem = "upload"
    return f"{safe_stem[:100]}{safe_suffix}"[:140]


def _unique_upload_path(upload_dir: Path, safe_name: str) -> Path:
    candidate = upload_dir / safe_name
    if not candidate.exists():
        return candidate
    stem = candidate.stem
    suffix = candidate.suffix
    for index in range(1, 1000):
        alternate = upload_dir / f"{stem}_{index}{suffix}"
        if not alternate.exists():
            return alternate
    return upload_dir / f"{uuid4().hex}_{safe_name}"


def _save_upload_file(upload: Any, upload_dir: Path) -> tuple[str, Path]:
    original_name = getattr(upload, "filename", None) or "upload"
    safe_name = _sanitize_filename(original_name)
    upload_dir.mkdir(parents=True, exist_ok=True)
    target = _unique_upload_path(upload_dir, safe_name)
    try:
        file_obj = getattr(upload, "file", None)
        if file_obj is not None:
            data = file_obj.read()
        else:
            data = upload.read()
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Could not read uploaded file '{original_name}': {exc}",
        ) from exc
    if isinstance(data, str):
        data = data.encode("utf-8")
    try:
        target.write_bytes(data or b"")
    except OSError as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Could not save uploaded file '{original_name}': {exc}",
        ) from exc
    return original_name, target


def _truncate_context(text: str, limit: int = MAX_ATTACHMENT_CHARS) -> str:
    if len(text) <= limit:
        return text
    return text[:limit].rstrip() + "\n… [truncated]"


def _extract_pdf_text(path: Path) -> str:
    from ..tools.pdf import read_pdf_notes

    result = read_pdf_notes(str(path))
    return str(result.get("text", "") or "")


def _ocr_model_dir() -> Path:
    base = (
        os.environ.get("EASYOCR_MODULE_PATH")
        or os.environ.get("MODULE_PATH")
        or str(Path.home() / ".EasyOCR")
    )
    return Path(base) / "model"


def _get_ocr_reader() -> Any:
    """Lazily build a CPU-only EasyOCR reader on the first OCR request.

    Neither module import nor FastAPI startup touches EasyOCR/PyTorch, so the
    desktop server boots quickly. Model downloads are disabled: a missing
    EasyOCR install/model must never block an upload while it fetches hundreds
    of MB from the network.
    """
    global _OCR_READER
    if _OCR_READER is not None:
        return _OCR_READER
    with _OCR_LOCK:
        if _OCR_READER is not None:
            return _OCR_READER
        if os.environ.get("SHREWDY_DISABLE_OCR", "").strip().lower() in {
            "1",
            "true",
            "yes",
            "on",
        }:
            raise RuntimeError("OCR is disabled via SHREWDY_DISABLE_OCR.")
        model_dir = _ocr_model_dir()
        missing = [
            name
            for name in (EASYOCR_DETECTION_MODEL, EASYOCR_RECOGNITION_MODEL)
            if not (model_dir / name).is_file()
        ]
        if missing:
            raise RuntimeError(
                "EasyOCR model files are not present in "
                f"{model_dir} ({', '.join(missing)}); skipping OCR instead of "
                "downloading models."
            )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            import easyocr  # type: ignore

            _OCR_READER = easyocr.Reader(
                ["en"],
                gpu=False,
                model_storage_directory=str(model_dir),
                user_network_directory=str(model_dir.parent / "user_network"),
                download_enabled=False,
                verbose=False,
            )
        return _OCR_READER


def _image_attachment_context(original_name: str, path: Path) -> str:
    header = f"[Image attachment '{original_name}' saved at {path}]"
    try:
        reader = _get_ocr_reader()
        raw_lines = reader.readtext(str(path), detail=0)
    except Exception as exc:
        return (
            f"{header}\n[OCR is unavailable ({exc}); use the saved image path "
            "and metadata above.]"
        )
    lines = [str(line).strip() for line in (raw_lines or []) if str(line).strip()]
    if not lines:
        return f"{header}\n[OCR found no readable text in the image.]"
    return f"{header}\nOCR text:\n{_truncate_context(' '.join(lines))}"


def _text_attachment_context(original_name: str, path: Path) -> str:
    try:
        data = path.read_bytes()
    except OSError as exc:
        return f"[Attachment '{original_name}' could not be read: {exc}]"
    if b"\x00" in data[:2048]:
        return (
            f"[Attachment '{original_name}' saved at {path}; binary file content "
            "was not attached.]"
        )
    text = data.decode("utf-8", errors="replace")
    if not text.strip():
        return f"[Attachment '{original_name}' is empty.]"
    return _truncate_context(text)


def _build_attachment_context(original_name: str, path: Path) -> str:
    suffix = path.suffix.lower()
    header = f"--- Attachment: {original_name} (saved at {path}) ---"
    if suffix == ".pdf":
        try:
            text = _extract_pdf_text(path)
        except Exception as exc:
            return f"{header}\n[Could not extract PDF text: {exc}]"
        if not text.strip():
            return f"{header}\n[No text found in PDF.]"
        return f"{header}\n{_truncate_context(text)}"
    if suffix in IMAGE_EXTENSIONS:
        return _image_attachment_context(original_name, path)
    if suffix in TEXT_EXTENSIONS or suffix == "":
        return f"{header}\n{_text_attachment_context(original_name, path)}"
    # Unknown extensions are treated as text only when they look like text.
    return f"{header}\n{_text_attachment_context(original_name, path)}"


def is_llama_reachable(base_url: str | None = None, *, timeout: float = 0.5) -> bool:
    """Return True when llama-server's /health endpoint responds successfully."""
    root = (base_url or get_base_url()).rstrip("/")
    try:
        response = requests.get(f"{root}/health", timeout=timeout)
    except Exception:
        return False
    status_code = getattr(response, "status_code", 0)
    try:
        return 200 <= int(status_code) < 400
    except (TypeError, ValueError):
        return False


class VoiceController:
    """Own the lifecycle of one background UnifiedVoiceLoop wake listener."""

    def __init__(self, loop_factory: Callable[[], Any]) -> None:
        self._loop_factory = loop_factory
        self._loop: Any = None
        self._active = False
        self._last_error: str | None = None
        self._lock = threading.Lock()

    @property
    def active(self) -> bool:
        with self._lock:
            return self._active

    def status(self) -> dict[str, Any]:
        with self._lock:
            active = self._active
            if active:
                state = "listening"
            elif self._last_error:
                state = "error"
            else:
                state = "stopped"
            return {
                "active": active,
                "enabled": active,
                "running": active,
                "status": state,
                "error": self._last_error,
            }

    def _stop_locked(self) -> None:
        loop = self._loop
        if loop is not None:
            stop = getattr(loop, "stop_listener", None)
            if callable(stop):
                try:
                    stop()
                except Exception as exc:
                    self._last_error = str(exc)
        self._active = False

    def start(self) -> bool:
        with self._lock:
            if self._active:
                return True
            try:
                if self._loop is None:
                    self._loop = self._loop_factory()
                start = getattr(self._loop, "start_listener", None)
                if not callable(start):
                    raise RuntimeError("Voice loop does not expose start_listener().")
                start()
            except Exception as exc:
                self._last_error = str(exc)
                self._active = False
                return False
            self._active = True
            self._last_error = None
            return True

    def stop(self) -> bool:
        with self._lock:
            self._stop_locked()
            return False

    def reload(self) -> bool:
        """Rebuild and restart the active listener after a settings change.

        Only an active listener is touched; when inactive the next start builds
        a fresh loop from the current settings. Failures are captured on the
        controller so the API can keep serving.
        """
        with self._lock:
            if not self._active:
                return False
            self._stop_locked()
            self._loop = None
            self._active = False
            try:
                loop = self._loop_factory()
                start = getattr(loop, "start_listener", None)
                if not callable(start):
                    raise RuntimeError("Voice loop does not expose start_listener().")
                self._loop = loop
                start()
            except Exception as exc:
                self._last_error = str(exc)
                self._active = False
                return False
            self._active = True
            self._last_error = None
            return True

    def toggle(self) -> bool:
        with self._lock:
            if self._active:
                self._stop_locked()
                return False
            try:
                if self._loop is None:
                    self._loop = self._loop_factory()
                start = getattr(self._loop, "start_listener", None)
                if not callable(start):
                    raise RuntimeError("Voice loop does not expose start_listener().")
                start()
            except Exception as exc:
                self._last_error = str(exc)
                self._active = False
                return False
            self._active = True
            self._last_error = None
            return True


class ServerState:
    """Lazily initialized backend resources shared by all API routes."""

    def __init__(
        self,
        *,
        client: Any = None,
        services: Any = None,
        history: list[Message] | None = None,
        lock: Any = None,
        voice: Any = None,
        health_checker: Callable[[], bool] | None = None,
        voice_loop_factory: Callable[[], Any] | None = None,
        upload_dir: Path | None = None,
        dictation_thread_factory: Callable[..., Any] | None = None,
    ) -> None:
        self._injected_client = client is not None
        self._injected_services = services is not None
        self.client = client
        self.services = services
        self.history: list[Message] = [] if history is None else history
        self.lock = threading.Lock() if lock is None else lock
        self._health_checker = health_checker
        self._voice_loop_factory = voice_loop_factory
        self.upload_dir = get_uploads_dir() if upload_dir is None else Path(upload_dir)
        self.dictation = DictationController(
            thread_factory=dictation_thread_factory
        )
        self.dictation_lifecycle_lock = threading.Lock()
        self._dictation_wake_paused = False
        self._init_lock = threading.Lock()
        self._db_path: Path | None = None
        self._client_config: dict[str, Any] | None = None
        if voice is not None:
            self.voice = voice
        else:
            self.voice = VoiceController(self._build_voice_loop)

    def _backend_config(self, services: Any) -> dict[str, Any]:
        settings_store = getattr(services, "settings", None)
        return resolve_backend_config(
            settings_store,
            timeout=get_timeout(),
            fallback_base_url=get_base_url(),
            fallback_model=get_model(),
        )

    def ensure_ready(self) -> tuple[Any, Any]:
        with self._init_lock:
            if not self._injected_services:
                db_path = get_db_path()
                if self.services is None or self._db_path != db_path:
                    db = Database(db_path)
                    db.initialize()
                    self.services = ShrewdyServices.from_database(db)
                    self._db_path = db_path
            if not self._injected_client:
                config = self._backend_config(self.services)
                if self.client is None or self._client_config != config:
                    self.client = ShrewdyClient(
                        base_url=config["base_url"],
                        model=config["model"],
                        timeout=config["timeout"],
                        backend_mode=config["backend_mode"],
                        api_key=config["api_key"],
                    )
                    self._client_config = config
            return self.client, self.services

    def llama_reachable(self) -> bool:
        if self._health_checker is not None:
            try:
                return bool(self._health_checker())
            except Exception:
                return False
        return bool(is_llama_reachable())

    def _settings_store_for(self, services: Any) -> SettingsStore:
        store = getattr(services, "settings", None)
        if store is not None:
            return store
        db = Database(get_db_path())
        db.initialize()
        return SettingsStore(db)

    def settings_store(self) -> SettingsStore:
        _client, services = self.ensure_ready()
        return self._settings_store_for(services)

    def wake_word(self) -> str:
        if self._injected_services and getattr(self.services, "settings", None) is None:
            return get_wake_word()
        try:
            return self.settings_store().wake_word_model()
        except Exception:
            return get_wake_word()

    def reload_voice_if_active(self) -> str | None:
        """Reload the wake-word listener when it is currently running."""
        current = _voice_status_payload(self.voice, self.wake_word())
        if not current.get("active"):
            return None
        reload_fn = getattr(self.voice, "reload", None)
        if callable(reload_fn):
            try:
                reload_fn()
            except Exception as exc:
                return str(exc)
        else:
            stop_fn = getattr(self.voice, "stop", None)
            start_fn = getattr(self.voice, "start", None)
            if callable(stop_fn) and callable(start_fn):
                try:
                    stop_fn()
                    start_fn()
                except Exception as exc:
                    return str(exc)
        status = _voice_status_payload(self.voice, self.wake_word())
        error = status.get("error")
        return str(error) if error else None

    def _build_voice_loop(self) -> Any:
        if self._voice_loop_factory is not None:
            return self._voice_loop_factory()
        client, services = self.ensure_ready()
        settings_store = self._settings_store_for(services)
        wake_word = settings_store.wake_word_model()
        wake_threshold = settings_store.wake_word_threshold()
        if wake_threshold <= 0.0:
            wake_threshold = 0.001

        def voice_output(message: str) -> None:
            print(message, flush=True)

        def voice_error(message: str) -> None:
            print(message, file=sys.stderr, flush=True)

        voice_loop_factory = _resolve_create_voice_loop()
        return voice_loop_factory(
            client,
            services=services,
            settings=settings_store,
            wake_word=wake_word,
            wake_threshold=wake_threshold,
            stt_model=get_stt_model(),
            piper_voice_path=str(get_piper_voice_path()),
            history=self.history,
            output_fn=voice_output,
            error_fn=voice_error,
            stop_event=threading.Event(),
            lock=self.lock,
        )

    def stop_voice(self) -> None:
        stop = getattr(self.voice, "stop", None)
        if callable(stop):
            try:
                stop()
            except Exception:
                pass


def _voice_status_payload(
    voice: Any, wake_word: str | None = None
) -> dict[str, Any]:
    active = False
    error: str | None = None
    status_name: str | None = None
    status_fn = getattr(voice, "status", None)
    if callable(status_fn):
        try:
            value = status_fn()
        except Exception as exc:
            error = str(exc)
            value = None
        if isinstance(value, dict):
            active = bool(value.get("active", value.get("enabled", False)))
            maybe_error = value.get("error")
            if maybe_error:
                error = str(maybe_error)
            status_name = value.get("status")
        elif value is not None:
            active = bool(value)
    else:
        active = bool(
            getattr(voice, "active", getattr(voice, "enabled", False))
        )
    if status_name is None:
        if active:
            status_name = "listening"
        elif error:
            status_name = "error"
        else:
            status_name = "stopped"
    return {
        "active": active,
        "enabled": active,
        "running": active,
        "status": status_name,
        "wake_word": wake_word if wake_word is not None else get_wake_word(),
        "error": error,
    }


def _settings_payload(store: Any) -> dict[str, Any]:
    if hasattr(store, "as_dict"):
        return store.as_dict()
    values = store.get_all_settings()
    raw_threshold = values.get(
        "wake_word_threshold", str(DEFAULT_WAKE_WORD_THRESHOLD)
    )
    try:
        threshold = float(raw_threshold)
    except (TypeError, ValueError):
        threshold = DEFAULT_WAKE_WORD_THRESHOLD
    setup_completed = str(
        values.get("setup_completed", DEFAULT_SETUP_COMPLETED)
    ).strip().lower() in {"1", "true", "yes", "on"}
    backend_mode = str(
        values.get("backend_mode", DEFAULT_BACKEND_MODE)
    ).strip().lower()
    if backend_mode != "cloud":
        backend_mode = "local"
    return {
        "assistant_name": values.get("assistant_name", DEFAULT_ASSISTANT_NAME),
        "wake_word_model": values.get(
            "wake_word_model", DEFAULT_WAKE_WORD_MODEL
        ),
        "wake_word_threshold": threshold,
        "model_path": values.get("model_path", DEFAULT_MODEL_PATH),
        "llama_server_path": values.get(
            "llama_server_path", DEFAULT_LLAMA_SERVER_PATH
        ),
        "setup_completed": setup_completed,
        "window_icon_path": values.get(
            "window_icon_path", DEFAULT_WINDOW_ICON_PATH
        ),
        "avatar_mode": values.get("avatar_mode", DEFAULT_AVATAR_MODE),
        "avatar_dir": values.get("avatar_dir", DEFAULT_AVATAR_DIR),
        "avatar_idle_path": values.get(
            "avatar_idle_path", DEFAULT_AVATAR_IDLE_PATH
        ),
        "avatar_typing_path": values.get(
            "avatar_typing_path", DEFAULT_AVATAR_TYPING_PATH
        ),
        "backend_mode": backend_mode,
        "api_base_url": values.get("api_base_url", DEFAULT_API_BASE_URL),
        "api_key": mask_api_key(values.get("api_key", DEFAULT_API_KEY)),
        "api_model": values.get("api_model", DEFAULT_API_MODEL),
    }


BROWSE_FILE_FILTERS: dict[str, tuple[tuple[str, str], ...]] = {
    "gguf": (("GGUF model", "*.gguf"), ("All files", "*.*")),
    "exe": (("Executable", "*.exe"), ("All files", "*.*")),
    "onnx": (("ONNX model", "*.onnx"), ("All files", "*.*")),
}


def _browse_file_dialog(filter_type: str) -> str | None:
    """Open a native file picker safely, returning None when unavailable."""
    filters = BROWSE_FILE_FILTERS.get(filter_type, BROWSE_FILE_FILTERS["gguf"])
    try:
        if os.name != "nt":
            if not (
                os.environ.get("DISPLAY")
                or os.environ.get("WAYLAND_DISPLAY")
            ):
                return None
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        try:
            selected = filedialog.askopenfilename(
                title="Select file",
                filetypes=list(filters),
            )
        finally:
            try:
                root.destroy()
            except Exception:
                pass
    except Exception:
        return None
    if not selected:
        return None
    try:
        return str(Path(selected).expanduser().resolve())
    except Exception:
        return str(selected)


def _sse(payload: dict[str, Any]) -> str:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


def _nonnegative_float(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number) or number < 0:
        return None
    return number


def _nonnegative_int(value: Any) -> int | None:
    number = _nonnegative_float(value)
    if number is None:
        return None
    return int(round(number))


def _positive_float(value: Any) -> float | None:
    number = _nonnegative_float(value)
    if number is None or number <= 0:
        return None
    return number


def _positive_int(value: Any) -> int | None:
    number = _positive_float(value)
    if number is None:
        return None
    return max(1, int(round(number)))


def _estimate_completion_tokens(reply: str) -> int:
    if not isinstance(reply, str) or not reply.strip():
        return 0
    # Rough local tokenizer-free estimate (~4 characters per token).
    return max(1, (len(reply) + 3) // 4)


def _timing_breakdown(
    timings: Any, elapsed_seconds: float
) -> dict[str, Any]:
    """Extract llama-server timing fields plus full-turn wall-clock seconds."""
    breakdown: dict[str, Any] = {}
    if isinstance(timings, dict):
        prompt_n = _nonnegative_int(timings.get("prompt_n"))
        if prompt_n is not None:
            breakdown["prompt_n"] = prompt_n
        prompt_ms = _nonnegative_float(timings.get("prompt_ms"))
        if prompt_ms is not None:
            breakdown["prompt_ms"] = prompt_ms
        prompt_per_second = _nonnegative_float(
            timings.get("prompt_per_second")
        )
        if prompt_per_second is not None:
            breakdown["prompt_per_second"] = prompt_per_second
        predicted_n = _nonnegative_int(timings.get("predicted_n"))
        if predicted_n is not None:
            breakdown["predicted_n"] = predicted_n
        predicted_ms = _nonnegative_float(timings.get("predicted_ms"))
        if predicted_ms is not None:
            breakdown["predicted_ms"] = predicted_ms
        predicted_per_second = _nonnegative_float(
            timings.get("predicted_per_second")
        )
        if predicted_per_second is not None:
            breakdown["predicted_per_second"] = predicted_per_second
    total_seconds = _nonnegative_float(elapsed_seconds)
    if total_seconds is not None:
        breakdown["total_seconds"] = round(total_seconds, 3)
    return breakdown


def _compute_turn_metrics(
    client: Any,
    reply: str,
    elapsed_seconds: float,
) -> dict[str, Any] | None:
    """Build aggregate metrics plus llama-server timing breakdown."""
    timings = getattr(client, "last_timings", None)
    usage = getattr(client, "last_usage", None)
    usage_tokens = None
    if isinstance(usage, dict):
        usage_tokens = _positive_int(usage.get("completion_tokens"))

    tok_s = None
    tokens = None
    if isinstance(timings, dict):
        tok_s = _positive_float(timings.get("predicted_per_second"))
        tokens = _positive_int(timings.get("predicted_n"))
    if tokens is None:
        tokens = usage_tokens
    if tokens is None:
        tokens = _estimate_completion_tokens(reply)
    breakdown = _timing_breakdown(timings, elapsed_seconds)
    if tok_s is not None:
        metrics: dict[str, Any] = {
            "tok_s": round(tok_s, 1),
            "tokens": int(tokens or 0),
        }
        if breakdown:
            metrics["timings"] = breakdown
        return metrics

    elapsed = _positive_float(elapsed_seconds)
    if elapsed is None or tokens <= 0:
        return None
    metrics = {"tok_s": round(tokens / elapsed, 1), "tokens": int(tokens)}
    if breakdown:
        metrics["timings"] = breakdown
    return metrics


class ChatRequest(BaseModel):
    message: str
    think: bool | None = None

    @field_validator("think", mode="before")
    @classmethod
    def normalize_think(cls, value: Any) -> bool | None:
        return normalize_think_mode(value)


class ReminderCompleteRequest(BaseModel):
    completed: bool | None = None


class VoiceToggleRequest(BaseModel):
    enabled: bool | None = None


def _validate_icon_setting(value: str | None) -> str:
    if value is None:
        raise ValueError("Window icon path must be a string.")
    cleaned = value.strip().strip('"')
    if not cleaned:
        return ""
    candidate = Path(cleaned).expanduser()
    if candidate.is_dir():
        return cleaned
    if candidate.suffix.lower() not in ICON_EXTENSIONS:
        raise ValueError("Window icon must be a .ico or .png file.")
    if not candidate.is_file():
        raise ValueError(f"Window icon file does not exist: {cleaned}")
    return cleaned


def _validate_avatar_file_setting(value: str | None, label: str) -> str:
    if value is None:
        raise ValueError(f"{label} must be a string.")
    cleaned = value.strip().strip('"')
    if not cleaned:
        return ""
    candidate = Path(cleaned).expanduser()
    if candidate.suffix.lower() not in AVATAR_EXTENSIONS:
        raise ValueError(
            f"{label} must be one of: {', '.join(AVATAR_EXTENSIONS)}."
        )
    if not candidate.is_file():
        raise ValueError(f"{label} file does not exist: {cleaned}")
    return cleaned


class SettingsUpdate(BaseModel):
    assistant_name: str | None = None
    wake_word_model: str | None = None
    wake_word_threshold: float | None = None
    model_path: str | None = None
    llama_server_path: str | None = None
    setup_completed: bool | str | None = None
    window_icon_path: str | None = None
    avatar_mode: str | None = None
    avatar_dir: str | None = None
    avatar_idle_path: str | None = None
    avatar_typing_path: str | None = None
    backend_mode: str | None = None
    api_base_url: str | None = None
    api_key: str | None = None
    api_model: str | None = None

    @field_validator("assistant_name")
    @classmethod
    def validate_assistant_name(cls, value: str | None) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("Assistant name must not be empty.")
        return value.strip()

    @field_validator("wake_word_model")
    @classmethod
    def validate_wake_word_model(cls, value: str | None) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("Wake word model must not be empty.")
        cleaned = value.strip()
        if cleaned.lower().endswith(".onnx"):
            candidate = Path(cleaned).expanduser()
            if not candidate.is_file():
                raise ValueError(
                    f"Wake word model file does not exist: {cleaned}"
                )
        return cleaned

    @field_validator("wake_word_threshold")
    @classmethod
    def validate_wake_word_threshold(cls, value: float | None) -> float:
        if value is None:
            raise ValueError("Wake word threshold must be between 0.0 and 1.0.")
        try:
            number = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "Wake word threshold must be between 0.0 and 1.0."
            ) from exc
        if not math.isfinite(number) or not 0.0 <= number <= 1.0:
            raise ValueError("Wake word threshold must be between 0.0 and 1.0.")
        return number

    @field_validator("model_path")
    @classmethod
    def validate_model_path(cls, value: str | None) -> str:
        if value is None:
            raise ValueError("Model path must be a string.")
        cleaned = value.strip().strip('"')
        if not cleaned:
            return ""
        candidate = Path(cleaned).expanduser()
        if candidate.suffix.lower() != ".gguf":
            raise ValueError("Model file must end in .gguf.")
        if not candidate.is_file():
            raise ValueError(f"Model file does not exist: {cleaned}")
        return cleaned

    @field_validator("llama_server_path")
    @classmethod
    def validate_llama_server_path(cls, value: str | None) -> str:
        if value is None:
            raise ValueError("llama-server path must be a string.")
        cleaned = value.strip().strip('"')
        if not cleaned:
            return ""
        candidate = Path(cleaned).expanduser()
        if not candidate.is_file():
            raise ValueError(
                f"llama-server executable does not exist: {cleaned}"
            )
        return cleaned

    @field_validator("setup_completed")
    @classmethod
    def validate_setup_completed(cls, value: object) -> bool:
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            normalized = value.strip().lower()
            if normalized in {"1", "true", "yes", "on"}:
                return True
            if normalized in {"0", "false", "no", "off", ""}:
                return False
        raise ValueError("setup_completed must be a boolean.")

    @field_validator("window_icon_path")
    @classmethod
    def validate_window_icon_path(cls, value: str | None) -> str:
        return _validate_icon_setting(value)

    @field_validator("avatar_mode")
    @classmethod
    def validate_avatar_mode(cls, value: str | None) -> str:
        if not isinstance(value, str):
            raise ValueError("avatar_mode must be 'animated' or 'photo'.")
        normalized = value.strip().lower()
        if normalized not in AVATAR_MODES:
            raise ValueError("avatar_mode must be 'animated' or 'photo'.")
        return normalized

    @field_validator("avatar_dir")
    @classmethod
    def validate_avatar_dir(cls, value: str | None) -> str:
        if value is None:
            raise ValueError("avatar_dir must be a string.")
        cleaned = value.strip().strip('"')
        if not cleaned:
            return ""
        candidate = Path(cleaned).expanduser()
        if not candidate.is_dir():
            raise ValueError(f"Avatar directory does not exist: {cleaned}")
        return cleaned

    @field_validator("avatar_idle_path")
    @classmethod
    def validate_avatar_idle_path(cls, value: str | None) -> str:
        return _validate_avatar_file_setting(value, "Idle avatar")

    @field_validator("avatar_typing_path")
    @classmethod
    def validate_avatar_typing_path(cls, value: str | None) -> str:
        return _validate_avatar_file_setting(value, "Typing avatar")

    @field_validator("backend_mode")
    @classmethod
    def validate_backend_mode(cls, value: str | None) -> str:
        if not isinstance(value, str):
            raise ValueError("backend_mode must be 'local' or 'cloud'.")
        normalized = value.strip().lower()
        if normalized not in BACKEND_MODES:
            raise ValueError("backend_mode must be 'local' or 'cloud'.")
        return normalized

    @field_validator("api_base_url")
    @classmethod
    def validate_api_base_url(cls, value: str | None) -> str:
        if value is None:
            raise ValueError("api_base_url must be a string.")
        cleaned = value.strip().rstrip("/")
        if not cleaned:
            return ""
        parsed = urlparse(cleaned)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError(
                "api_base_url must start with http:// or https://."
            )
        return cleaned

    @field_validator("api_key")
    @classmethod
    def validate_api_key(cls, value: str | None) -> str:
        if value is None:
            return ""
        if not isinstance(value, str):
            raise ValueError("api_key must be a string.")
        return value.strip()

    @field_validator("api_model")
    @classmethod
    def validate_api_model(cls, value: str | None) -> str:
        if value is None:
            raise ValueError("api_model must be a string.")
        if not isinstance(value, str):
            raise ValueError("api_model must be a string.")
        return value.strip()


class BrowseFileRequest(BaseModel):
    type: str = "gguf"

    @field_validator("type")
    @classmethod
    def validate_type(cls, value: str) -> str:
        cleaned = str(value).strip().lower()
        if cleaned not in BROWSE_FILE_FILTERS:
            raise ValueError("type must be one of: gguf, exe, onnx.")
        return cleaned


def _reminder_payload(
    store: Any, reminder: Any, now: datetime
) -> dict[str, Any]:
    completed = reminder.completed_at is not None
    overdue = (
        not completed
        and reminder.status != "cancelled"
        and reminder.due_at <= now
    )
    if completed:
        display_status = "completed"
    elif overdue:
        display_status = "overdue"
    else:
        display_status = reminder.status
    return {
        "id": reminder.id,
        "message": reminder.message,
        "due_at": store.format_local(reminder.due_at),
        "status": display_status,
        "db_status": reminder.status,
        "completed": completed,
        "overdue": overdue,
        "completed_at": (
            store.format_local(reminder.completed_at)
            if reminder.completed_at is not None
            else None
        ),
    }


def create_app(
    *,
    client: Any = None,
    services: Any = None,
    history: list[Message] | None = None,
    lock: Any = None,
    voice: Any = None,
    health_checker: Callable[[], bool] | None = None,
    voice_loop_factory: Callable[[], Any] | None = None,
    upload_dir: Path | None = None,
    dictation_thread_factory: Callable[..., Any] | None = None,
    enable_reminder_poller: bool = False,
    reminder_poller_factory: Callable[[Any], Any] | None = None,
) -> FastAPI:
    """Build a Shrewdy FastAPI app, optionally with injected test doubles."""
    state = ServerState(
        client=client,
        services=services,
        history=history,
        lock=lock,
        voice=voice,
        health_checker=health_checker,
        voice_loop_factory=voice_loop_factory,
        upload_dir=upload_dir,
        dictation_thread_factory=dictation_thread_factory,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        reminder_poller: Any = None
        if enable_reminder_poller:
            try:
                _client, services_obj = state.ensure_ready()
                store = getattr(services_obj, "reminders", None)
                if store is not None:
                    if reminder_poller_factory is not None:
                        reminder_poller = reminder_poller_factory(store)
                    else:
                        worker = ReminderWorker(store, default_notifier())
                        reminder_poller = BackgroundReminderPoller(worker)
                    start = getattr(reminder_poller, "start", None)
                    if callable(start):
                        start()
            except Exception:
                reminder_poller = None
        try:
            yield
        finally:
            if reminder_poller is not None:
                stop = getattr(reminder_poller, "stop", None)
                if callable(stop):
                    try:
                        stop()
                    except Exception:
                        pass
            state.stop_voice()

    app = FastAPI(title="Shrewdy", version="0.1.0", lifespan=lifespan)
    app.state.shrewdy = state
    app.state.server_state = state

    @app.get("/health")
    def health() -> dict[str, Any]:
        backend_mode = "local"
        api_model = ""
        cloud_ready = False
        try:
            store = state.settings_store()
            backend_mode = store.backend_mode()
            if backend_mode == "cloud":
                api_model = store.api_model()
                cloud_ready = bool(
                    store.api_base_url() and store.api_key() and api_model
                )
        except Exception:
            backend_mode = "local"
            api_model = ""
            cloud_ready = False
        voice_payload = _voice_status_payload(state.voice, state.wake_word())
        if backend_mode == "cloud":
            return {
                "status": "ok",
                "backend_mode": "cloud",
                "api_model": api_model,
                "cloud_ready": cloud_ready,
                "llama_server": False,
                "llama_reachable": False,
                "llama_url": get_base_url(),
                "llama_status": "disabled",
                "voice_active": voice_payload["active"],
            }
        reachable = state.llama_reachable()
        return {
            "status": "ok",
            "backend_mode": "local",
            "api_model": "",
            "cloud_ready": False,
            "llama_server": reachable,
            "llama_reachable": reachable,
            "llama_url": get_base_url(),
            "llama_status": "online" if reachable else "offline",
            "voice_active": voice_payload["active"],
        }

    @app.post("/chat/stream")
    def chat_stream(payload: ChatRequest) -> StreamingResponse:
        message = payload.message.strip()
        if not message:
            raise HTTPException(status_code=400, detail="Message must not be empty.")
        enable_thinking = resolve_enable_thinking(message, payload.think)
        try:
            client_obj, services_obj = state.ensure_ready()
        except Exception as exc:
            raise HTTPException(
                status_code=500, detail=f"Could not initialize Shrewdy: {exc}"
            ) from exc

        shared_history = state.history
        shared_lock = state.lock

        def event_stream() -> Iterator[str]:
            events: queue.Queue[str | None] = queue.Queue()
            events.put(_sse({"type": "meta", "thinking": enable_thinking}))

            def on_token(chunk: Any) -> None:
                if not isinstance(chunk, str):
                    return
                cleaned = strip_markdown(chunk)
                if cleaned:
                    events.put(_sse({"token": cleaned}))

            def on_tool(line: Any) -> None:
                if isinstance(line, str) and line:
                    events.put(_sse({"tool": line}))

            def worker() -> None:
                try:
                    with shared_lock:
                        turn_runner = _resolve_run_turn()
                        started_at = time.monotonic()
                        result = turn_runner(
                            client_obj,
                            shared_history,
                            message,
                            services=services_obj,
                            enable_thinking=enable_thinking,
                            on_token=on_token,
                            on_tool=on_tool,
                        )
                        elapsed = time.monotonic() - started_at
                        reply = strip_markdown(result.reply)
                        shared_history.extend(
                            [
                                {"role": "user", "content": message},
                                {"role": "assistant", "content": reply},
                            ]
                        )
                    metrics = _compute_turn_metrics(client_obj, reply, elapsed)
                    if metrics is not None:
                        events.put(_sse({"type": "metrics", **metrics}))
                    events.put(_sse({"done": True, "reply": reply}))
                except Exception as exc:
                    events.put(
                        _sse({"done": True, "reply": "", "error": str(exc)})
                    )
                finally:
                    events.put(None)

            thread = threading.Thread(
                target=worker,
                daemon=True,
                name="shrewdy-chat-stream",
            )
            thread.start()
            try:
                while True:
                    item = events.get()
                    if item is None:
                        break
                    yield item
            finally:
                join = getattr(thread, "join", None)
                if callable(join):
                    try:
                        join(timeout=1.0)
                    except (RuntimeError, TypeError):
                        pass

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @app.post("/chat/upload")
    def chat_upload(
        message: str = Form(default=""),
        think: str | None = Form(default=None),
        files: list[UploadFile] = File(default=[]),
    ) -> dict[str, Any]:
        try:
            think_override = normalize_think_mode(think)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        uploads = list(files or [])
        message_text = (message or "").strip()
        if not uploads and not message_text:
            raise HTTPException(
                status_code=400,
                detail="Provide a message or at least one file to upload.",
            )
        try:
            client_obj, services_obj = state.ensure_ready()
        except Exception as exc:
            raise HTTPException(
                status_code=500, detail=f"Could not initialize Shrewdy: {exc}"
            ) from exc

        attachment_records: list[dict[str, str]] = []
        contexts: list[str] = []
        for upload in uploads:
            original_name, saved_path = _save_upload_file(upload, state.upload_dir)
            attachment_records.append(
                {
                    "filename": original_name,
                    "saved_path": str(saved_path),
                }
            )
            contexts.append(_build_attachment_context(original_name, saved_path))

        visible_message = message_text or "Please review the attached file(s)."
        if attachment_records:
            history_message = (
                f"{visible_message}\n"
                f"[Attached: {', '.join(item['filename'] for item in attachment_records)}]"
            )
        else:
            history_message = visible_message
        if contexts:
            turn_input = (
                f"{visible_message}\n\nAttached file context:\n\n"
                + "\n\n".join(contexts)
            )
        else:
            turn_input = visible_message
        enable_thinking = resolve_enable_thinking(visible_message, think_override)

        shared_history = state.history
        shared_lock = state.lock
        tool_events: list[str] = []

        def on_tool(line: Any) -> None:
            if isinstance(line, str) and line:
                tool_events.append(line)

        try:
            with shared_lock:
                turn_runner = _resolve_run_turn()
                started_at = time.monotonic()
                result = turn_runner(
                    client_obj,
                    shared_history,
                    turn_input,
                    services=services_obj,
                    enable_thinking=enable_thinking,
                    on_tool=on_tool,
                )
                elapsed = time.monotonic() - started_at
                reply = strip_markdown(result.reply)
                shared_history.extend(
                    [
                        {"role": "user", "content": history_message},
                        {"role": "assistant", "content": reply},
                    ]
                )
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(
                status_code=500, detail=f"Upload turn failed: {exc}"
            ) from exc
        metrics = _compute_turn_metrics(client_obj, reply, elapsed)
        return {
            "reply": reply,
            "attachments": attachment_records,
            "tools": tool_events,
            "meta": {"thinking": enable_thinking},
            "metrics": metrics,
        }

    def _restart_paused_wake_listener() -> None:
        if not state._dictation_wake_paused:
            return
        state._dictation_wake_paused = False
        start_fn = getattr(state.voice, "start", None)
        if callable(start_fn):
            try:
                start_fn()
            except Exception:
                pass

    @app.post("/voice/dictate/start")
    def voice_dictate_start() -> dict[str, Any]:
        with state.dictation_lifecycle_lock:
            if state.dictation.recording:
                return {"recording": True}
            was_listening = bool(
                _voice_status_payload(state.voice, state.wake_word()).get("active")
            )
            if was_listening:
                state.stop_voice()
            try:
                state.dictation.start()
            except VoiceError as exc:
                if was_listening:
                    start_fn = getattr(state.voice, "start", None)
                    if callable(start_fn):
                        try:
                            start_fn()
                        except Exception:
                            pass
                raise HTTPException(status_code=500, detail=str(exc)) from exc
            except Exception as exc:
                if was_listening:
                    start_fn = getattr(state.voice, "start", None)
                    if callable(start_fn):
                        try:
                            start_fn()
                        except Exception:
                            pass
                raise HTTPException(
                    status_code=500,
                    detail=f"Could not start dictation: {exc}",
                ) from exc
            state._dictation_wake_paused = was_listening
        return {"recording": True}

    @app.post("/voice/dictate/stop")
    def voice_dictate_stop() -> dict[str, Any]:
        with state.dictation_lifecycle_lock:
            if not state.dictation.recording:
                raise HTTPException(
                    status_code=400,
                    detail="Dictation is not currently recording.",
                )
            try:
                try:
                    pcm = state.dictation.stop()
                except VoiceError as exc:
                    raise HTTPException(status_code=500, detail=str(exc)) from exc
                except Exception as exc:
                    raise HTTPException(
                        status_code=500,
                        detail=f"Could not stop dictation: {exc}",
                    ) from exc

                transcript = ""
                if pcm is not None and len(pcm) > 0:
                    try:
                        transcriber = WhisperTranscriber(get_stt_model())
                        transcript = (
                            transcriber.transcribe(
                                pcm, sample_rate=SAMPLE_RATE
                            )
                            or ""
                        ).strip()
                    except VoiceError as exc:
                        raise HTTPException(
                            status_code=500, detail=str(exc)
                        ) from exc
                    except Exception as exc:
                        raise HTTPException(
                            status_code=500,
                            detail=f"Speech-to-text failed: {exc}",
                        ) from exc
                return {"transcript": transcript}
            finally:
                _restart_paused_wake_listener()

    @app.get("/voice/status")
    def voice_status() -> dict[str, Any]:
        return _voice_status_payload(state.voice, state.wake_word())

    @app.post("/voice/toggle")
    def voice_toggle(
        payload: VoiceToggleRequest | None = None,
    ) -> dict[str, Any]:
        current = _voice_status_payload(state.voice, state.wake_word())
        if payload is not None and payload.enabled is not None:
            if bool(payload.enabled) == bool(current["active"]):
                return current
        toggle = getattr(state.voice, "toggle", None)
        if not callable(toggle):
            return {
                **_voice_status_payload(state.voice, state.wake_word()),
                "error": "Voice controller does not support toggling.",
            }
        try:
            result = toggle()
        except Exception as exc:
            return {
                **_voice_status_payload(state.voice, state.wake_word()),
                "active": False,
                "enabled": False,
                "running": False,
                "status": "error",
                "error": str(exc),
            }
        updated = _voice_status_payload(state.voice, state.wake_word())
        if isinstance(result, bool):
            updated["active"] = result
            updated["enabled"] = result
            updated["running"] = result
            if result:
                updated["status"] = "listening"
                updated["error"] = None
            elif updated.get("error"):
                updated["status"] = "error"
            else:
                updated["status"] = "stopped"
        return updated

    @app.get("/api/settings")
    def get_api_settings() -> dict[str, Any]:
        try:
            store = state.settings_store()
        except Exception as exc:
            raise HTTPException(
                status_code=500,
                detail=f"Could not load settings: {exc}",
            ) from exc
        return _settings_payload(store)

    @app.post("/api/settings")
    def update_api_settings(payload: SettingsUpdate) -> dict[str, Any]:
        updates = payload.model_dump(exclude_unset=True)
        try:
            store = state.settings_store()
        except Exception as exc:
            raise HTTPException(
                status_code=500,
                detail=f"Could not open settings: {exc}",
            ) from exc
        before = _settings_payload(store)
        for key, value in updates.items():
            if key == "wake_word_threshold":
                value = str(float(value))
            elif key == "setup_completed":
                value = "true" if value else "false"
            elif key == "api_key":
                if is_masked_api_key(value):
                    continue
                value = str(value).strip()
            store.set_setting(key, value)
        restart_required = any(
            key in updates and updates[key] != before.get(key)
            for key in ("model_path", "llama_server_path")
        )
        if "wake_word_model" in updates or "wake_word_threshold" in updates:
            state.reload_voice_if_active()
        result = _settings_payload(store)
        if restart_required:
            result["restart_required"] = True
        return result

    @app.get("/assets/custom-avatar")
    def custom_avatar(kind: str = "idle") -> FileResponse:
        normalized = kind.strip().lower() if isinstance(kind, str) else ""
        if normalized not in {"idle", "typing"}:
            raise HTTPException(
                status_code=400,
                detail="kind must be 'idle' or 'typing'.",
            )
        try:
            store = state.settings_store()
            path = resolve_avatar_asset(
                normalized,
                mode=store.avatar_mode(),
                idle_path=store.avatar_idle_path(),
                typing_path=store.avatar_typing_path(),
                avatar_dir=store.avatar_dir(),
            )
        except Exception:
            path = None
        if (
            path is None
            or not path.is_file()
            or path.suffix.lower() not in AVATAR_EXTENSIONS
        ):
            raise HTTPException(
                status_code=404, detail="Custom avatar asset not found."
            )
        return FileResponse(path)

    @app.get("/assets/custom-icon")
    def custom_icon() -> FileResponse:
        try:
            store = state.settings_store()
            path = resolve_icon_file(store.window_icon_path())
        except Exception:
            path = None
        if (
            path is None
            or not path.is_file()
            or path.suffix.lower() not in ICON_EXTENSIONS
        ):
            raise HTTPException(
                status_code=404, detail="Custom icon not found."
            )
        return FileResponse(path)

    @app.post("/api/browse-file")
    def browse_file(payload: BrowseFileRequest) -> dict[str, Any]:
        try:
            selected = _browse_file_dialog(payload.type)
        except Exception:
            selected = None
        return {"path": selected}

    @app.get("/reminders")
    def reminders() -> dict[str, Any]:
        try:
            _client, services_obj = state.ensure_ready()
        except Exception as exc:
            raise HTTPException(
                status_code=500, detail=f"Could not open Shrewdy database: {exc}"
            ) from exc
        store = services_obj.reminders
        now = store.now()
        store.mark_overdue_missed(now)
        items = [
            _reminder_payload(store, reminder, now)
            for reminder in store.list_all()
        ]
        return {"reminders": items}

    @app.post("/reminders/{reminder_id}/complete")
    def complete_reminder(
        reminder_id: int,
        payload: ReminderCompleteRequest | None = None,
    ) -> dict[str, Any]:
        try:
            _client, services_obj = state.ensure_ready()
        except Exception as exc:
            raise HTTPException(
                status_code=500, detail=f"Could not open Shrewdy database: {exc}"
            ) from exc
        store = services_obj.reminders
        requested = None if payload is None else payload.completed
        reminder = store.set_completed(reminder_id, requested)
        if reminder is None:
            raise HTTPException(
                status_code=404,
                detail=f"No reminder with id {reminder_id}.",
            )
        now = store.now()
        store.mark_overdue_missed(now)
        refreshed = store.get(reminder_id) or reminder
        return {"reminder": _reminder_payload(store, refreshed, now)}

    if UI_DIR.is_dir():
        app.mount("/", StaticFiles(directory=str(UI_DIR), html=True), name="ui")

    return app


app = create_app(enable_reminder_poller=True)


__all__ = [
    "BrowseFileRequest",
    "ChatRequest",
    "ReminderCompleteRequest",
    "ServerState",
    "SettingsUpdate",
    "VoiceController",
    "VoiceToggleRequest",
    "app",
    "create_app",
    "is_llama_reachable",
]
