"""FastAPI backend for the local Jarvis desktop GUI.

The server wraps the existing CLI tool loop, SQLite services, and optional
UnifiedVoiceLoop wake-word listener. Chat turns and voice turns share one
history, services, client, and lock so they never interleave.
"""

from __future__ import annotations

import json
import queue
import sys
import threading
from collections.abc import Callable, Iterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import requests
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .. import cli as cli_module
from ..cli import run_turn as _imported_run_turn
from ..cli import strip_markdown
from ..client import JarvisClient
from ..config import (
    get_base_url,
    get_db_path,
    get_model,
    get_piper_voice_path,
    get_stt_model,
    get_timeout,
    get_wake_threshold,
    get_wake_word,
)
from ..prompt import Message
from ..services import JarvisServices
from ..storage import Database
from ..thinking import should_enable_thinking
from ..voice import loop as voice_loop_module
from ..voice.loop import create_voice_loop as _imported_create_voice_loop

run_turn = _imported_run_turn
create_voice_loop = _imported_create_voice_loop

UI_DIR = Path(__file__).resolve().parent.parent / "ui"


def _resolve_run_turn() -> Callable[..., Any]:
    if run_turn is not _imported_run_turn:
        return run_turn
    return getattr(cli_module, "run_turn", run_turn)


def _resolve_create_voice_loop() -> Callable[..., Any]:
    if create_voice_loop is not _imported_create_voice_loop:
        return create_voice_loop
    return getattr(voice_loop_module, "create_voice_loop", create_voice_loop)


def is_llama_reachable(base_url: str | None = None, *, timeout: float = 1.0) -> bool:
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
    ) -> None:
        self._injected_client = client is not None
        self._injected_services = services is not None
        self.client = client
        self.services = services
        self.history: list[Message] = [] if history is None else history
        self.lock = threading.Lock() if lock is None else lock
        self._health_checker = health_checker
        self._voice_loop_factory = voice_loop_factory
        self._init_lock = threading.Lock()
        self._db_path: Path | None = None
        self._client_config: tuple[str, str, float] | None = None
        if voice is not None:
            self.voice = voice
        else:
            self.voice = VoiceController(self._build_voice_loop)

    def ensure_ready(self) -> tuple[Any, Any]:
        with self._init_lock:
            if not self._injected_services:
                db_path = get_db_path()
                if self.services is None or self._db_path != db_path:
                    db = Database(db_path)
                    db.initialize()
                    self.services = JarvisServices.from_database(db)
                    self._db_path = db_path
            if not self._injected_client:
                config = (get_base_url(), get_model(), get_timeout())
                if self.client is None or self._client_config != config:
                    self.client = JarvisClient(
                        base_url=config[0],
                        model=config[1],
                        timeout=config[2],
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

    def _build_voice_loop(self) -> Any:
        if self._voice_loop_factory is not None:
            return self._voice_loop_factory()
        client, services = self.ensure_ready()

        def voice_output(message: str) -> None:
            print(message, flush=True)

        def voice_error(message: str) -> None:
            print(message, file=sys.stderr, flush=True)

        voice_loop_factory = _resolve_create_voice_loop()
        return voice_loop_factory(
            client,
            services=services,
            wake_word=get_wake_word(),
            wake_threshold=get_wake_threshold(),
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


def _voice_status_payload(voice: Any) -> dict[str, Any]:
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
        "wake_word": get_wake_word(),
        "error": error,
    }


def _sse(payload: dict[str, Any]) -> str:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


class ChatRequest(BaseModel):
    message: str
    think: bool | None = None


class VoiceToggleRequest(BaseModel):
    enabled: bool | None = None


def create_app(
    *,
    client: Any = None,
    services: Any = None,
    history: list[Message] | None = None,
    lock: Any = None,
    voice: Any = None,
    health_checker: Callable[[], bool] | None = None,
    voice_loop_factory: Callable[[], Any] | None = None,
) -> FastAPI:
    """Build a Jarvis FastAPI app, optionally with injected test doubles."""
    state = ServerState(
        client=client,
        services=services,
        history=history,
        lock=lock,
        voice=voice,
        health_checker=health_checker,
        voice_loop_factory=voice_loop_factory,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        yield
        state.stop_voice()

    app = FastAPI(title="Jarvis", version="0.1.0", lifespan=lifespan)
    app.state.jarvis = state
    app.state.server_state = state

    @app.get("/health")
    def health() -> dict[str, Any]:
        reachable = state.llama_reachable()
        voice_payload = _voice_status_payload(state.voice)
        return {
            "status": "ok",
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
        if payload.think is None:
            enable_thinking = should_enable_thinking(message)
        else:
            enable_thinking = bool(payload.think)
        try:
            client_obj, services_obj = state.ensure_ready()
        except Exception as exc:
            raise HTTPException(
                status_code=500, detail=f"Could not initialize Jarvis: {exc}"
            ) from exc

        shared_history = state.history
        shared_lock = state.lock

        def event_stream() -> Iterator[str]:
            events: queue.Queue[str | None] = queue.Queue()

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
                        result = turn_runner(
                            client_obj,
                            shared_history,
                            message,
                            services=services_obj,
                            enable_thinking=enable_thinking,
                            on_token=on_token,
                            on_tool=on_tool,
                        )
                        reply = strip_markdown(result.reply)
                        shared_history.extend(
                            [
                                {"role": "user", "content": message},
                                {"role": "assistant", "content": reply},
                            ]
                        )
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
                name="jarvis-chat-stream",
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

    @app.get("/voice/status")
    def voice_status() -> dict[str, Any]:
        return _voice_status_payload(state.voice)

    @app.post("/voice/toggle")
    def voice_toggle(
        payload: VoiceToggleRequest | None = None,
    ) -> dict[str, Any]:
        current = _voice_status_payload(state.voice)
        if payload is not None and payload.enabled is not None:
            if bool(payload.enabled) == bool(current["active"]):
                return current
        toggle = getattr(state.voice, "toggle", None)
        if not callable(toggle):
            return {
                **_voice_status_payload(state.voice),
                "error": "Voice controller does not support toggling.",
            }
        try:
            result = toggle()
        except Exception as exc:
            return {
                **_voice_status_payload(state.voice),
                "active": False,
                "enabled": False,
                "running": False,
                "status": "error",
                "error": str(exc),
            }
        updated = _voice_status_payload(state.voice)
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

    @app.get("/reminders")
    def reminders() -> dict[str, Any]:
        try:
            _client, services_obj = state.ensure_ready()
        except Exception as exc:
            raise HTTPException(
                status_code=500, detail=f"Could not open Jarvis database: {exc}"
            ) from exc
        store = services_obj.reminders
        items = []
        for reminder in store.list_pending():
            items.append(
                {
                    "id": reminder.id,
                    "message": reminder.message,
                    "due_at": store.format_local(reminder.due_at),
                    "status": reminder.status,
                }
            )
        return {"reminders": items}

    if UI_DIR.is_dir():
        app.mount("/", StaticFiles(directory=str(UI_DIR), html=True), name="ui")

    return app


app = create_app()


__all__ = [
    "ChatRequest",
    "ServerState",
    "VoiceController",
    "VoiceToggleRequest",
    "app",
    "create_app",
    "is_llama_reachable",
]
