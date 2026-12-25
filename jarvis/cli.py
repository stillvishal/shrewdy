from __future__ import annotations

import argparse
import sys
from collections.abc import Callable, Sequence

from .client import JarvisClient, JarvisError
from .config import get_base_url, get_model, get_timeout
from .prompt import Message, build_messages

EXIT_COMMANDS = {"exit", "quit", "/exit", "/quit"}
CLEAR_COMMANDS = {"/clear"}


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


def run_cli(
    client: JarvisClient,
    *,
    input_fn: Callable[[str], str] | None = None,
    output_fn: Callable[[str], None] | None = None,
    error_fn: Callable[[str], None] | None = None,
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
            reply = client.chat(build_messages(history, text))
        except JarvisError as exc:
            error_fn(f"Error: {exc}")
            continue

        history.extend(
            [
                {"role": "user", "content": text},
                {"role": "assistant", "content": reply},
            ]
        )
        output_fn(f"Jarvis: {reply}")


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    client = JarvisClient(base_url=args.base_url, model=args.model, timeout=args.timeout)
    return run_cli(client)
