from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from .client import JarvisClient, JarvisError
from .config import (
    get_base_url,
    get_db_path,
    get_model,
    get_piper_voice_path,
    get_stt_model,
    get_timeout,
    get_wake_threshold,
    get_wake_word,
)
from .notify import TerminalReminderNotifier
from .poller import BackgroundReminderPoller
from .prompt import DEFAULT_ASSISTANT_NAME, Message, build_messages
from .reminders import ReminderWorker
from .services import JarvisServices
from .storage import Database
from .thinking import should_enable_thinking
from .tools.registry import ToolOutcome, execute_tool, tool_definitions

EXIT_COMMANDS = {"exit", "quit", "/exit", "/quit"}
CLEAR_COMMANDS = {"/clear"}
MAX_TOOL_STEPS = 5
MAX_TOOL_ROUNDS = MAX_TOOL_STEPS
TOOL_SELECTION_TEMPERATURE = 0.15
GAME_SIGNOFF = (
    "Very well, sir — the GPU is all yours. Jarvis signing off; enjoy the game."
)


@dataclass(frozen=True)
class TurnResult:
    reply: str
    offline: bool = False


def _stderr(message: str) -> None:
    print(message, file=sys.stderr)


def _print_stream_chunk(chunk: str) -> None:
    print(chunk, end="", flush=True)


def strip_markdown(text: str) -> str:
    """Remove raw Markdown emphasis markers from plain-text replies."""
    if not isinstance(text, str):
        return text
    return text.replace("**", "").replace("*", "")


def _complete_model(
    client: JarvisClient,
    messages: list[dict[str, Any]],
    *,
    tools: list[dict[str, Any]] | None = None,
    temperature: float = 0.7,
    enable_thinking: bool = False,
    on_token: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    if on_token is not None:
        stream_complete = getattr(client, "stream_complete", None)
        if callable(stream_complete):
            kwargs: dict[str, Any] = {
                "temperature": temperature,
                "enable_thinking": enable_thinking,
                "on_token": on_token,
            }
            if tools is not None:
                kwargs["tools"] = tools
            return stream_complete(messages, **kwargs)
    kwargs = {"temperature": temperature, "enable_thinking": enable_thinking}
    if tools is not None:
        kwargs["tools"] = tools
    return client.complete(messages, **kwargs)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="jarvis",
        description=(
            "Chat with your local Jarvis assistant. Use /think <question> for a "
            "single reasoning turn, or /think alone to toggle thinking mode."
        ),
    )
    parser.add_argument(
        "--base-url",
        default=get_base_url(),
        help="Base URL of llama-server (default: %(default)s; env: JARVIS_BASE_URL)",
    )
    parser.add_argument(
        "--model",
        default=get_model(),
        help="Model name sent to llama-server (default: %(default)s; env: JARVIS_MODEL)",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=get_timeout(),
        help="Request timeout in seconds (default: %(default)s; env: JARVIS_TIMEOUT)",
    )
    parser.add_argument(
        "--voice",
        action="store_true",
        help=(
            "Launch the unified CPU-only text + hands-free voice interface: type at "
            "the You: prompt or say the wake word at any time. Voice packages are "
            "imported lazily."
        ),
    )
    parser.add_argument(
        "--wake-word",
        default=get_wake_word(),
        help="openWakeWord wake phrase (default: %(default)s; env: JARVIS_WAKE_WORD)",
    )
    parser.add_argument(
        "--wake-threshold",
        type=float,
        default=get_wake_threshold(),
        help="Wake-word confidence threshold (default: %(default)s; env: JARVIS_WAKE_THRESHOLD)",
    )
    parser.add_argument(
        "--stt-model",
        default=get_stt_model(),
        help="faster-whisper model name on CPU (default: %(default)s; env: JARVIS_STT_MODEL)",
    )
    parser.add_argument(
        "--piper-voice",
        default=str(get_piper_voice_path()),
        help="Path to Piper .onnx voice model (default: %(default)s; env: JARVIS_PIPER_VOICE)",
    )
    return parser.parse_args(argv)


def _parse_tool_call(raw_call: Any, index: int) -> tuple[str, str | None, Any]:
    if not isinstance(raw_call, dict):
        return f"call_{index}", None, None
    call_id = raw_call.get("id")
    if not isinstance(call_id, str) or not call_id:
        call_id = f"call_{index}"
    function = raw_call.get("function")
    if not isinstance(function, dict):
        return call_id, None, None
    name = function.get("name")
    arguments = function.get("arguments", "{}")
    if not isinstance(name, str) or not name:
        return call_id, None, arguments
    return call_id, name, arguments


def _assistant_name_from_services(services: Any) -> str:
    settings_store = getattr(services, "settings", None)
    if settings_store is None:
        return DEFAULT_ASSISTANT_NAME
    getter = getattr(settings_store, "assistant_name", None)
    if callable(getter):
        try:
            value = getter()
        except Exception:
            return DEFAULT_ASSISTANT_NAME
    else:
        get_setting = getattr(settings_store, "get_setting", None)
        if not callable(get_setting):
            return DEFAULT_ASSISTANT_NAME
        try:
            value = get_setting("assistant_name", DEFAULT_ASSISTANT_NAME)
        except Exception:
            return DEFAULT_ASSISTANT_NAME
    if isinstance(value, str) and value.strip():
        return value.strip()
    return DEFAULT_ASSISTANT_NAME


def run_turn(
    client: JarvisClient,
    history: list[Message],
    user_message: str,
    *,
    max_tool_rounds: int = MAX_TOOL_ROUNDS,
    max_steps: int | None = None,
    services: Any = None,
    enable_thinking: bool = False,
    on_token: Callable[[str], None] | None = None,
    on_tool: Callable[[str], None] | None = None,
) -> TurnResult:
    facts_store = getattr(services, "facts", None)
    facts = facts_store.prompt_lines() if facts_store is not None else []
    assistant_name = _assistant_name_from_services(services)
    messages: list[dict[str, Any]] = list(
        build_messages(
            history,
            user_message,
            facts=facts,
            assistant_name=assistant_name,
        )
    )
    tools = tool_definitions()
    step_limit = max_tool_rounds if max_steps is None else max_steps
    steps = 0

    while steps < step_limit:
        steps += 1
        assistant = _complete_model(
            client,
            messages,
            tools=tools,
            temperature=TOOL_SELECTION_TEMPERATURE,
            enable_thinking=enable_thinking,
            on_token=on_token,
        )
        tool_calls = assistant.get("tool_calls")
        if not tool_calls:
            reply = assistant.get("content")
            if not isinstance(reply, str):
                raise JarvisError("llama-server returned an empty reply.")
            return TurnResult(reply=strip_markdown(reply))

        assistant_message = dict(assistant)
        assistant_message.setdefault("role", "assistant")
        messages.append(assistant_message)
        for index, raw_call in enumerate(tool_calls):
            call_id, name, arguments = _parse_tool_call(raw_call, index)
            if name is None:
                outcome = ToolOutcome(
                    content=json.dumps(
                        {"error": "Malformed tool call: missing function name."}
                    ),
                    ok=False,
                )
            else:
                tool_line = f"[tool: {name}]"
                if on_tool is not None:
                    on_tool(tool_line)
                else:
                    print(tool_line, flush=True)
                if services is None:
                    outcome = execute_tool(name, arguments)
                else:
                    outcome = execute_tool(name, arguments, services=services)
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call_id,
                    "name": name or "",
                    "content": outcome.content,
                }
            )
            if outcome.stops_server:
                return TurnResult(reply=GAME_SIGNOFF, offline=True)

    final = _complete_model(
        client,
        messages,
        enable_thinking=enable_thinking,
        on_token=on_token,
    )
    reply = final.get("content")
    if not isinstance(reply, str):
        raise JarvisError(
            f"Tool call limit reached ({step_limit} rounds); stopping this turn."
        )
    return TurnResult(reply=strip_markdown(reply))


def _default_poller(store: Any) -> BackgroundReminderPoller:
    worker = ReminderWorker(store, TerminalReminderNotifier())
    return BackgroundReminderPoller(worker)


def run_cli(
    client: JarvisClient,
    *,
    input_fn: Callable[[str], str] | None = None,
    output_fn: Callable[[str], None] | None = None,
    error_fn: Callable[[str], None] | None = None,
    stream_fn: Callable[[str], None] | None = None,
    services: Any = None,
    poller_factory: Callable[[Any], Any] | None = None,
) -> int:
    input_fn = input if input_fn is None else input_fn
    output_fn = print if output_fn is None else output_fn
    error_fn = _stderr if error_fn is None else error_fn
    stream_fn = _print_stream_chunk if stream_fn is None else stream_fn

    history: list[Message] = []
    thinking_mode = False

    poller = None
    reminders = getattr(services, "reminders", None) if services is not None else None
    if reminders is not None:
        factory = poller_factory if poller_factory is not None else _default_poller
        poller = factory(reminders)
        poller.start()

    try:
        output_fn(
            "Jarvis ready. Type 'exit' to quit, '/clear' to reset the conversation, "
            "'/think <question>' to reason once, or '/think' to toggle thinking mode."
        )

        while True:
            try:
                raw = input_fn("You: ")
            except (EOFError, KeyboardInterrupt):
                output_fn("")
                return 0

            text = raw.strip()
            if not text:
                continue

            command = text.lower()
            if command in EXIT_COMMANDS:
                return 0
            if command in CLEAR_COMMANDS:
                history.clear()
                output_fn("Conversation cleared.")
                continue
            if command == "/think":
                thinking_mode = not thinking_mode
                output_fn(f"Thinking mode: {'ON' if thinking_mode else 'OFF'}")
                continue

            enable_thinking = thinking_mode
            auto_thinking = False
            user_message = text
            if (
                command.startswith("/think")
                and len(text) > len("/think")
                and text[len("/think")].isspace()
            ):
                user_message = text[len("/think") :].strip()
                enable_thinking = True
            elif not thinking_mode:
                enable_thinking = should_enable_thinking(user_message)
                auto_thinking = enable_thinking

            if auto_thinking:
                output_fn("[auto-think]")

            printed_prefix = False

            def on_token(chunk: str) -> None:
                nonlocal printed_prefix
                cleaned = strip_markdown(chunk)
                if not cleaned:
                    return
                if not printed_prefix:
                    stream_fn("Jarvis: ")
                    printed_prefix = True
                stream_fn(cleaned)

            try:
                result = run_turn(
                    client,
                    history,
                    user_message,
                    services=services,
                    enable_thinking=enable_thinking,
                    on_token=on_token,
                    on_tool=output_fn,
                )
            except JarvisError as exc:
                if printed_prefix:
                    stream_fn("\n")
                error_fn(f"Error: {exc}")
                continue

            if printed_prefix:
                stream_fn("\n")
                if result.offline or output_fn is not print:
                    output_fn(f"Jarvis: {result.reply}")
            else:
                output_fn(f"Jarvis: {result.reply}")
            if result.offline:
                return 0

            history.extend(
                [
                    {"role": "user", "content": user_message},
                    {"role": "assistant", "content": result.reply},
                ]
            )
    finally:
        stop = getattr(poller, "stop", None)
        if callable(stop):
            stop()


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    db = Database(get_db_path())
    try:
        db.initialize()
    except (OSError, sqlite3.Error, RuntimeError) as exc:
        print(
            f"Error: Could not open Jarvis database at {db.path}: {exc}",
            file=sys.stderr,
        )
        return 1
    services = JarvisServices.from_database(db)
    client = JarvisClient(base_url=args.base_url, model=args.model, timeout=args.timeout)
    if args.voice:
        # Imported lazily so text mode and tests never require audio packages.
        from .voice.loop import run_voice_cli

        return run_voice_cli(
            client,
            services=services,
            wake_word=args.wake_word,
            wake_threshold=args.wake_threshold,
            stt_model=args.stt_model,
            piper_voice_path=args.piper_voice,
        )
    return run_cli(client, services=services)
