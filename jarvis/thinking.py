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

    padded = f" {normalized} "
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
