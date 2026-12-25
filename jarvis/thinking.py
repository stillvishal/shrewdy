from __future__ import annotations

import re

THINKING_KEYWORDS = (
    "solve",
    "prove",
    "derive",
    "explain",
    "debug",
    "why",
    "how does",
    "how do",
    "compare",
    "tradeoff",
    "trade off",
    "plan",
    "design",
    "architecture",
    "algorithm",
    "complexity",
    "integral",
    "equation",
    "step by step",
    "write code",
    "python",
    "sql",
    "refactor",
)

SIMPLE_PHRASES = {
    "hi",
    "hello",
    "hey",
    "bye",
    "goodbye",
    "thanks",
    "thank you",
    "what time is it",
    "what is the time",
    "what's the time",
}

DIRECT_COMMAND_PREFIXES = (
    "open",
    "launch",
    "remind me",
    "list reminders",
    "cancel reminder",
    "remember",
    "forget",
)

_LONG_PROMPT_WORDS = 18
_WORD_RE = re.compile(r"[a-z0-9']+")


def _normalize(text: str) -> str:
    return " ".join(_WORD_RE.findall(text.lower()))


def should_enable_thinking(text: str) -> bool:
    """Return True when a prompt likely benefits from Qwen3 reasoning."""
    if not isinstance(text, str):
        return False
    normalized = _normalize(text)
    if not normalized:
        return False
    if normalized in SIMPLE_PHRASES:
        return False
    for prefix in DIRECT_COMMAND_PREFIXES:
        if normalized == prefix or normalized.startswith(f"{prefix} "):
            return False
    if len(text.split()) >= _LONG_PROMPT_WORDS:
        return True

    padded = f" {normalized} "
    return any(f" {keyword} " in padded for keyword in THINKING_KEYWORDS)
