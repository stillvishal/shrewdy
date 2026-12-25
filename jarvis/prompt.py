from __future__ import annotations

from collections.abc import Iterable
from datetime import datetime

from .tools.registry import tool_prompt

PERSONA = (
    "You are Jarvis, the user's sharp, witty, loyal personal assistant, "
    "running locally on their PC. Be concise, direct, and a little playful, "
    "with dry British wit. Stay in character as Jarvis and never mention "
    "being an AI language model. Use the current date and time below when relevant."
)

Message = dict[str, str]


def build_system_prompt(now: datetime | None = None) -> str:
    current = now if now is not None else datetime.now()
    timestamp = current.strftime("%A, %d %B %Y, %H:%M")
    return f"{PERSONA}\n\n{tool_prompt()}\n\nCurrent date and time: {timestamp}."


def build_messages(
    history: Iterable[Message],
    user_message: str,
    now: datetime | None = None,
) -> list[Message]:
    """Build a request payload with a fresh system prompt for every turn."""
    return [
        {"role": "system", "content": build_system_prompt(now)},
        *[dict(message) for message in history],
        {"role": "user", "content": user_message},
    ]
