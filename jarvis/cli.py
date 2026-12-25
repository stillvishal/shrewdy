from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from .client import JarvisClient, JarvisError
from .config import get_base_url, get_db_path, get_model, get_timeout
from .prompt import Message, build_messages
from .services import JarvisServices
from .storage import Database
from .tools.registry import ToolOutcome, execute_tool, tool_definitions

EXIT_COMMANDS = {"exit", "quit", "/exit", "/quit"}
CLEAR_COMMANDS = {"/clear"}
MAX_TOOL_ROUNDS = 5
GAME_SIGNOFF = (
    "Very well, sir — the GPU is all yours. Jarvis signing off; enjoy the game."
)


@dataclass(frozen=True)
class TurnResult:
    reply: str
    offline: bool = False


def _stderr(message: str) -> None:
    print(message, file=sys.stderr)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="jarvis",
        description="Chat with your local Jarvis assistant.",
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


def run_turn(
    client: JarvisClient,
    history: list[Message],
    user_message: str,
    *,
    max_tool_rounds: int = MAX_TOOL_ROUNDS,
    services: Any = None,
) -> TurnResult:
    facts_store = getattr(services, "facts", None)
    facts = facts_store.prompt_lines() if facts_store is not None else []
    messages: list[dict[str, Any]] = list(
        build_messages(history, user_message, facts=facts)
    )
    tools = tool_definitions()

    for _ in range(max_tool_rounds):
        assistant = client.complete(messages, tools=tools)
        tool_calls = assistant.get("tool_calls")
        if not tool_calls:
            reply = assistant.get("content")
            if not isinstance(reply, str):
                raise JarvisError("llama-server returned an empty reply.")
            return TurnResult(reply=reply)

        messages.append(assistant)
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

    final = client.complete(messages)
    reply = final.get("content")
    if not isinstance(reply, str):
        raise JarvisError(
            f"Tool call limit reached ({max_tool_rounds} rounds); stopping this turn."
        )
    return TurnResult(reply=reply)


def run_cli(
    client: JarvisClient,
    *,
    input_fn: Callable[[str], str] | None = None,
    output_fn: Callable[[str], None] | None = None,
    error_fn: Callable[[str], None] | None = None,
    services: Any = None,
) -> int:
    input_fn = input if input_fn is None else input_fn
    output_fn = print if output_fn is None else output_fn
    error_fn = _stderr if error_fn is None else error_fn

    history: list[Message] = []
    output_fn("Jarvis ready. Type 'exit' to quit, '/clear' to reset the conversation.")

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

        try:
            result = run_turn(client, history, text, services=services)
        except JarvisError as exc:
            error_fn(f"Error: {exc}")
            continue

        output_fn(f"Jarvis: {result.reply}")
        if result.offline:
            return 0

        history.extend(
            [
                {"role": "user", "content": text},
                {"role": "assistant", "content": result.reply},
            ]
        )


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
    return run_cli(client, services=services)
