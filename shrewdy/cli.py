from __future__ import annotations

import argparse
import json
import re
import sqlite3
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from .client import ShrewdyClient, ShrewdyError, resolve_backend_config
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
from .services import ShrewdyServices
from .storage import Database
from .thinking import should_enable_thinking
from .tools.registry import ToolOutcome, execute_tool, tool_definitions

EXIT_COMMANDS = {"exit", "quit", "/exit", "/quit"}
CLEAR_COMMANDS = {"/clear"}
MAX_TOOL_STEPS = 5
MAX_TOOL_ROUNDS = MAX_TOOL_STEPS
TOOL_SELECTION_TEMPERATURE = 0.15
GAME_SIGNOFF = (
    "Very well, sir — the GPU is all yours. Shrewdy signing off; enjoy the game."
)


@dataclass(frozen=True)
class TurnResult:
    reply: str
    offline: bool = False


_PENDING_REMINDER_KEY = "pending_reminder_clarification"
_MERIDIEM_CHOICE_RE = re.compile(r"^\s*([ap])\.?\s*m\.?\s*$", re.IGNORECASE)
_WEEKDAY_PATTERN = (
    r"mon(?:day)?|tue(?:s(?:day)?)?|wed(?:nesday)?|"
    r"thu(?:r(?:s(?:day)?)?)?|fri(?:day)?|sat(?:urday)?|sun(?:day)?"
)
_REMINDER_CUE_RE = re.compile(
    r"^\s*(?:(?:please|hey\s+shrewdy)\s+)?"
    r"(?:(?:can|could|would)\s+you\s+(?:please\s+)?)?"
    r"(?:"
    r"(?:set|create|add|make)\s+(?:a\s+|an\s+|the\s+)?reminder"
    r"|remind\s+me"
    r")\b(?P<body>.*)$",
    re.IGNORECASE | re.DOTALL,
)
_CLOCK_CANDIDATE_RE = re.compile(
    r"(?<![A-Za-z0-9])(?P<hour>\d{1,2})"
    r"(?:[\s:](?P<minute>\d{2}))?"
    r"(?![A-Za-z0-9])"
)
_DATE_TAIL_RE = re.compile(
    r"(?:(?P<prefix>next|on|for)\s+)?"
    r"(?P<day>today|tomorrow|(?:" + _WEEKDAY_PATTERN + r"))\s*$",
    re.IGNORECASE,
)
_AT_FOR_TAIL_RE = re.compile(r"\b(?:at|for)\s*$", re.IGNORECASE)
_MERIDIEM_TAIL_RE = re.compile(r"^(?:a\.?m\.?|p\.?m\.?)\b", re.IGNORECASE)
_DURATION_UNIT_RE = re.compile(
    r"^(?:hours?|hrs?|minutes?|mins?|days?|weeks?|months?|seconds?|secs?)\b",
    re.IGNORECASE,
)


def _session_state(services: Any) -> dict[str, Any] | None:
    if services is None:
        return None
    state = getattr(services, "session_state", None)
    if isinstance(state, dict):
        return state
    state = getattr(services, "_shrewdy_session_state", None)
    if isinstance(state, dict):
        return state
    try:
        setattr(services, "_shrewdy_session_state", {})
    except Exception:
        return None
    state = getattr(services, "_shrewdy_session_state", None)
    return state if isinstance(state, dict) else None


def _get_pending_reminder(services: Any) -> dict[str, Any] | None:
    state = _session_state(services)
    if state is None:
        return None
    pending = state.get(_PENDING_REMINDER_KEY)
    return pending if isinstance(pending, dict) else None


def _set_pending_reminder(services: Any, pending: dict[str, Any]) -> None:
    state = _session_state(services)
    if state is not None:
        state[_PENDING_REMINDER_KEY] = pending


def _clear_pending_reminder(services: Any) -> None:
    state = _session_state(services)
    if state is not None:
        state.pop(_PENDING_REMINDER_KEY, None)


def _parse_meridiem_choice(text: Any) -> str | None:
    if not isinstance(text, str):
        return None
    match = _MERIDIEM_CHOICE_RE.fullmatch(text)
    if match is None:
        return None
    return "AM" if match.group(1).lower() == "a" else "PM"


def _tool_arguments_dict(arguments: Any) -> dict[str, Any]:
    if isinstance(arguments, dict):
        return arguments
    if not isinstance(arguments, str):
        return {}
    try:
        parsed = json.loads(arguments)
    except (TypeError, ValueError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _json_payload(content: Any) -> dict[str, Any] | None:
    if isinstance(content, dict):
        return content
    if not isinstance(content, str):
        return None
    try:
        parsed = json.loads(content)
    except (TypeError, ValueError):
        return None
    return parsed if isinstance(parsed, dict) else None


def _record_reminder_tool_outcome(
    services: Any,
    name: Any,
    arguments: Any,
    outcome: ToolOutcome,
) -> None:
    if services is None or name != "set_reminder":
        return
    payload = _json_payload(outcome.content)
    if not isinstance(payload, dict):
        return
    status = payload.get("status")
    if status == "scheduled":
        _clear_pending_reminder(services)
        return
    if status != "needs_clarification":
        return
    args = _tool_arguments_dict(arguments)
    message = payload.get("message", args.get("message"))
    when = payload.get("when", args.get("when"))
    if not isinstance(message, str) or not message.strip():
        return
    if not isinstance(when, str) or not when.strip():
        return
    _set_pending_reminder(
        services,
        {
            "message": " ".join(message.split()),
            "when": when.strip(),
            "field": payload.get("field", "when"),
            "options": payload.get("options", []),
        },
    )


def _format_reminder_due(due_at: Any) -> str:
    if not isinstance(due_at, str) or not due_at.strip():
        return ""
    try:
        parsed = datetime.fromisoformat(due_at)
    except ValueError:
        return due_at
    hour12 = parsed.hour % 12 or 12
    meridiem = "AM" if parsed.hour < 12 else "PM"
    return (
        f"{parsed.strftime('%a %d %b %Y')}, "
        f"{hour12}:{parsed.minute:02d} {meridiem}"
    )


def _clean_reminder_fragment(fragment: str) -> str:
    cleaned = fragment.strip().strip(",;:.!? ")
    cleaned = re.sub(
        r"^(?:that\s+|to\s+|about\s+|for\s+)", "", cleaned, flags=re.IGNORECASE
    )
    cleaned = re.sub(
        r"\s+(?:please|thanks|thank you)$", "", cleaned, flags=re.IGNORECASE
    )
    cleaned = " ".join(cleaned.split())
    if cleaned.lower() in {"please", "thanks", "thank you"}:
        return ""
    return cleaned


def _parse_deterministic_bare_reminder(
    services: Any, user_message: str
) -> tuple[str, str] | None:
    """Extract (message, when) for obvious bare-time reminder requests."""
    if services is None or getattr(services, "reminders", None) is None:
        return None
    text = user_message.strip()
    if not text:
        return None
    cue = _REMINDER_CUE_RE.match(text)
    if cue is None:
        return None
    body = cue.group("body")
    for candidate in _CLOCK_CANDIDATE_RE.finditer(body):
        hour = int(candidate.group("hour"))
        minute = int(candidate.group("minute") or "0")
        if not 1 <= hour <= 12 or not 0 <= minute <= 59:
            continue
        before = body[: candidate.start()]
        indicator = _AT_FOR_TAIL_RE.search(before)
        if indicator is None:
            continue
        after = body[candidate.end() :]
        stripped_after = after.lstrip()
        if _MERIDIEM_TAIL_RE.match(stripped_after):
            continue
        if _DURATION_UNIT_RE.match(stripped_after):
            continue
        if stripped_after.startswith(":") or stripped_after[:1].isdigit():
            continue
        clock_text = candidate.group(0).strip()
        before_indicator = before[: indicator.start()].rstrip()
        date_match = _DATE_TAIL_RE.search(before_indicator)
        if date_match is not None:
            prefix_word = (date_match.group("prefix") or "").lower()
            day = date_match.group("day")
            date_phrase = f"next {day}" if prefix_word == "next" else day
            when = f"{date_phrase} {clock_text}"
            clause_start = date_match.start()
        else:
            when = clock_text
            clause_start = indicator.start()
        prefix = _clean_reminder_fragment(body[:clause_start])
        suffix = _clean_reminder_fragment(body[candidate.end() :])
        message = prefix or suffix or "Reminder"
        return message, when
    return None


def _resolve_deterministic_bare_reminder(
    services: Any,
    user_message: str,
    *,
    on_tool: Callable[[str], None] | None = None,
) -> TurnResult | None:
    parsed = _parse_deterministic_bare_reminder(services, user_message)
    if parsed is None:
        return None
    message, when = parsed
    tool_line = "[tool: set_reminder]"
    if on_tool is not None:
        on_tool(tool_line)
    else:
        print(tool_line, flush=True)
    arguments = {"message": message, "when": when}
    outcome = execute_tool("set_reminder", arguments, services=services)
    _record_reminder_tool_outcome(services, "set_reminder", arguments, outcome)
    payload = _json_payload(outcome.content)
    if outcome.ok and isinstance(payload, dict):
        if payload.get("status") == "needs_clarification":
            question = payload.get("question")
            if isinstance(question, str) and question.strip():
                return TurnResult(reply=strip_markdown(question.strip()))
            return TurnResult(
                reply="Please clarify AM or PM for that reminder time."
            )
        if payload.get("status") == "scheduled":
            saved_message = payload.get("message", message)
            due_text = _format_reminder_due(payload.get("due_at"))
            if due_text:
                reply = f"Reminder set for {due_text}: {saved_message}."
            else:
                reply = f"Reminder set: {saved_message}."
            return TurnResult(reply=strip_markdown(reply))
    error = payload.get("error") if isinstance(payload, dict) else None
    return TurnResult(
        reply=f"I couldn't set that reminder: {error or 'unknown error'}."
    )


def _resolve_pending_reminder_clarification(
    services: Any,
    user_message: str,
    *,
    on_tool: Callable[[str], None] | None = None,
) -> TurnResult | None:
    pending = _get_pending_reminder(services)
    if pending is None:
        return None
    choice = _parse_meridiem_choice(user_message)
    if choice is None:
        # The user moved on to another request; do not apply a stale AM/PM later.
        _clear_pending_reminder(services)
        return None
    message = pending.get("message")
    when = pending.get("when")
    if (
        not isinstance(message, str)
        or not message.strip()
        or not isinstance(when, str)
        or not when.strip()
    ):
        _clear_pending_reminder(services)
        return None
    resolved_when = f"{when.strip()} {choice}"
    tool_line = "[tool: set_reminder]"
    if on_tool is not None:
        on_tool(tool_line)
    else:
        print(tool_line, flush=True)
    outcome = execute_tool(
        "set_reminder",
        {"message": message, "when": resolved_when},
        services=services,
    )
    _clear_pending_reminder(services)
    payload = _json_payload(outcome.content)
    if outcome.ok and isinstance(payload, dict) and payload.get("status") == "scheduled":
        saved_message = payload.get("message", message)
        due_text = _format_reminder_due(payload.get("due_at"))
        if due_text:
            reply = f"Reminder set for {due_text}: {saved_message}."
        else:
            reply = f"Reminder set: {saved_message}."
        return TurnResult(reply=strip_markdown(reply))
    error = payload.get("error") if isinstance(payload, dict) else None
    return TurnResult(
        reply=f"I couldn't set that reminder: {error or 'unknown error'}."
    )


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
    client: ShrewdyClient,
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
        prog="shrewdy",
        description=(
            "Chat with your local Shrewdy assistant. Use /think <question> for a "
            "single reasoning turn, or /think alone to toggle thinking mode."
        ),
    )
    parser.add_argument(
        "--base-url",
        default=get_base_url(),
        help="Base URL of llama-server (default: %(default)s; env: SHREWDY_BASE_URL)",
    )
    parser.add_argument(
        "--model",
        default=get_model(),
        help="Model name sent to llama-server (default: %(default)s; env: SHREWDY_MODEL)",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=get_timeout(),
        help="Request timeout in seconds (default: %(default)s; env: SHREWDY_TIMEOUT)",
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
        help="openWakeWord wake phrase (default: %(default)s; env: SHREWDY_WAKE_WORD)",
    )
    parser.add_argument(
        "--wake-threshold",
        type=float,
        default=get_wake_threshold(),
        help="Wake-word confidence threshold (default: %(default)s; env: SHREWDY_WAKE_THRESHOLD)",
    )
    parser.add_argument(
        "--stt-model",
        default=get_stt_model(),
        help="faster-whisper model name on CPU (default: %(default)s; env: SHREWDY_STT_MODEL)",
    )
    parser.add_argument(
        "--piper-voice",
        default=str(get_piper_voice_path()),
        help="Path to Piper .onnx voice model (default: %(default)s; env: SHREWDY_PIPER_VOICE)",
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
    client: ShrewdyClient,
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
    pending_result = _resolve_pending_reminder_clarification(
        services, user_message, on_tool=on_tool
    )
    if pending_result is not None:
        return pending_result
    deterministic_result = _resolve_deterministic_bare_reminder(
        services, user_message, on_tool=on_tool
    )
    if deterministic_result is not None:
        return deterministic_result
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
                raise ShrewdyError("llama-server returned an empty reply.")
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
                _record_reminder_tool_outcome(
                    services, name, arguments, outcome
                )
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
        raise ShrewdyError(
            f"Tool call limit reached ({step_limit} rounds); stopping this turn."
        )
    return TurnResult(reply=strip_markdown(reply))


def _default_poller(store: Any) -> BackgroundReminderPoller:
    worker = ReminderWorker(store, TerminalReminderNotifier())
    return BackgroundReminderPoller(worker)


def run_cli(
    client: ShrewdyClient,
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
            "Shrewdy ready. Type 'exit' to quit, '/clear' to reset the conversation, "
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
                    stream_fn("Shrewdy: ")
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
            except ShrewdyError as exc:
                if printed_prefix:
                    stream_fn("\n")
                error_fn(f"Error: {exc}")
                continue

            if printed_prefix:
                stream_fn("\n")
                if result.offline or output_fn is not print:
                    output_fn(f"Shrewdy: {result.reply}")
            else:
                output_fn(f"Shrewdy: {result.reply}")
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
            f"Error: Could not open Shrewdy database at {db.path}: {exc}",
            file=sys.stderr,
        )
        return 1
    services = ShrewdyServices.from_database(db)
    backend_config = resolve_backend_config(
        services.settings,
        timeout=args.timeout,
        fallback_base_url=args.base_url,
        fallback_model=args.model,
    )
    client = ShrewdyClient(
        base_url=backend_config["base_url"],
        model=backend_config["model"],
        timeout=backend_config["timeout"],
        backend_mode=backend_config["backend_mode"],
        api_key=backend_config["api_key"],
    )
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
