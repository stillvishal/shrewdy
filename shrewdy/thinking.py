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
    "list reminders",
    "cancel reminder",
    "remember",
    "forget",
)

REMINDER_COMMAND_PREFIXES = (
    "remind me",
    "remind",
    "set a reminder",
    "set reminder",
    "schedule a reminder",
    "schedule reminder",
    "create a reminder",
    "create reminder",
    "make a reminder",
    "add a reminder",
)

ACTION_KEYWORDS = (
    "pdf",
    "save",
    "open",
    "launch",
    "remind",
    "create",
    "make",
    "read",
    "write",
)

_SECONDARY_ACTION_KEYWORDS = (
    *ACTION_KEYWORDS,
    "remember",
    "forget",
    "cancel",
    "list",
    "copy",
)

_CHAIN_SPLIT_RE = re.compile(r"\s+(?:and|then|also|plus)\s+")

_PATH_PATTERNS = (
    re.compile(r"[A-Za-z]:[\\/]"),
    re.compile(r"[A-Za-z0-9_.-]+\\[A-Za-z0-9_.\\-]+"),
    re.compile(r"(?:^|[\s\"'(])(?:~|\.{1,2})?/[^\s\"')]+"),
)

# Bare technical/concept queries (e.g. "btree", "quicksort", "CAP theorem")
# should get a concise explanation even without words like "explain".
TECHNICAL_CONCEPT_TERMS = {
    "acid",
    "api",
    "attention",
    "b tree",
    "bayes theorem",
    "big o",
    "binary search",
    "btree",
    "cap theorem",
    "central limit theorem",
    "consensus",
    "deadlock",
    "dijkstra",
    "dns",
    "docker",
    "dynamic programming",
    "encapsulation",
    "entropy",
    "equilibrium",
    "fourier",
    "graphql",
    "greedy algorithm",
    "hash map",
    "hash table",
    "http",
    "https",
    "inheritance",
    "jwt",
    "kubernetes",
    "linked list",
    "microservice",
    "mutex",
    "neural network",
    "nosql",
    "oauth",
    "oop",
    "overfitting",
    "paxos",
    "photosynthesis",
    "polymorphism",
    "pythagorean theorem",
    "quicksort",
    "race condition",
    "raft",
    "recursion",
    "relativity",
    "rest",
    "semaphore",
    "sharding",
    "solid",
    "tcp",
    "tls",
    "transaction",
    "transformer",
    "udp",
    "websocket",
}

_TECHNICAL_CONCEPT_SUFFIXES = (
    "algorithm",
    "architecture",
    "authentication",
    "availability",
    "complexity",
    "consistency",
    "database",
    "durability",
    "encryption",
    "equilibrium",
    "heapsort",
    "isolation",
    "meiosis",
    "mergesort",
    "mitosis",
    "network",
    "normalization",
    "osmosis",
    "partition",
    "polymorphism",
    "protocol",
    "quicksort",
    "recursion",
    "relativity",
    "replication",
    "serialization",
    "sort",
    "theorem",
    "topology",
    "transaction",
    "tree",
)

_LONG_PROMPT_WORDS = 18
_WORD_RE = re.compile(r"[a-z0-9']+")
THINK_MODES = ("auto", "on", "off")


def _normalize(text: str) -> str:
    return " ".join(_WORD_RE.findall(text.lower()))


def normalize_think_mode(value: object) -> bool | None:
    """Normalize a UI/API think setting to None (auto), True (on), or False (off)."""
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"", "auto", "none", "null"}:
            return None
        if normalized in {"on", "true", "1"}:
            return True
        if normalized in {"off", "false", "0"}:
            return False
    raise ValueError("think must be 'auto', 'on', or 'off'")


def resolve_enable_thinking(text: str, think: bool | None = None) -> bool:
    """Apply an explicit force-on/off override, otherwise auto-detect complexity."""
    if think is None:
        return should_enable_thinking(text)
    return bool(think)


def _has_chained_reminder_action(normalized: str) -> bool:
    """Return True when a reminder command chains another action/reasoning ask."""
    parts = _CHAIN_SPLIT_RE.split(normalized)
    if len(parts) < 2:
        return False
    for part in parts[1:]:
        segment = f" {part} "
        if any(
            f" {keyword} " in segment for keyword in _SECONDARY_ACTION_KEYWORDS
        ):
            return True
        if any(f" {keyword} " in segment for keyword in THINKING_KEYWORDS):
            return True
    return False


def should_enable_thinking(text: str) -> bool:
    """Return True when a prompt likely benefits from Qwen3 reasoning."""
    if not isinstance(text, str):
        return False
    normalized = _normalize(text)
    if not normalized:
        return False
    if normalized in SIMPLE_PHRASES:
        return False
    padded = f" {normalized} "
    direct_command = any(
        normalized == prefix or normalized.startswith(f"{prefix} ")
        for prefix in DIRECT_COMMAND_PREFIXES
    )
    if direct_command:
        # Simple "remember ..." / "list reminders" commands stay fast, but a
        # chained request that also asks for another tool action should reason.
        has_secondary_action = any(
            f" {keyword} " in padded for keyword in ACTION_KEYWORDS
        )
        if not has_secondary_action:
            return False
    reminder_command = any(
        normalized == prefix or normalized.startswith(f"{prefix} ")
        for prefix in REMINDER_COMMAND_PREFIXES
    )
    if reminder_command:
        # Deterministic reminder parsing handles weekday/relative times, so a
        # single-tool reminder stays in fast non-thinking mode unless it chains
        # another action or asks for actual reasoning.
        if _has_chained_reminder_action(normalized):
            return True
        if any(f" {keyword} " in padded for keyword in THINKING_KEYWORDS):
            return True
        return False
    if any(pattern.search(text) for pattern in _PATH_PATTERNS):
        return True
    if any(f" {keyword} " in padded for keyword in ACTION_KEYWORDS):
        return True
    if len(text.split()) >= _LONG_PROMPT_WORDS:
        return True
    if any(f" {keyword} " in padded for keyword in THINKING_KEYWORDS):
        return True
    return _is_bare_technical_query(normalized)


def _is_bare_technical_query(normalized: str) -> bool:
    padded = f" {normalized} "
    if any(f" {term} " in padded for term in TECHNICAL_CONCEPT_TERMS):
        return True
    words = normalized.split()
    if not words or len(words) > 6:
        return False
    return any(
        word.endswith(suffix) for word in words for suffix in _TECHNICAL_CONCEPT_SUFFIXES
    )
