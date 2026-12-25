from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime

from .clock import Clock, local_now, parse_utc_text, utc_text
from .storage import Database

MAX_FACT_KEY_CHARS = 64
MAX_FACT_VALUE_CHARS = 300
MAX_FACT_COUNT = 50
PROMPT_FACT_LIMIT = 50
PROMPT_FACT_CHAR_LIMIT = 3000


class FactError(ValueError):
    """Raised when a fact cannot be stored or removed."""


@dataclass(frozen=True)
class Fact:
    key: str
    value: str
    updated_at: datetime


def normalize_fact_key(key: object) -> str:
    if not isinstance(key, str):
        raise FactError("Fact key must be a non-empty string.")
    normalized = " ".join(key.split()).lower()
    if not normalized:
        raise FactError("Fact key must be a non-empty string.")
    if len(normalized) > MAX_FACT_KEY_CHARS:
        raise FactError(
            f"Fact key is too long (maximum {MAX_FACT_KEY_CHARS} characters)."
        )
    return normalized


def normalize_fact_value(value: object) -> str:
    if not isinstance(value, str):
        raise FactError("Fact value must be a non-empty string.")
    normalized = " ".join(value.split())
    if not normalized:
        raise FactError("Fact value must be a non-empty string.")
    if len(normalized) > MAX_FACT_VALUE_CHARS:
        raise FactError(
            f"Fact value is too long (maximum {MAX_FACT_VALUE_CHARS} characters)."
        )
    return normalized


def _fact_from_row(row: object) -> Fact:
    return Fact(
        key=row["key"],
        value=row["value"],
        updated_at=parse_utc_text(row["updated_at"]),
    )


class FactStore:
    def __init__(self, db: Database, *, clock: Clock = local_now) -> None:
        self._db = db
        self._clock = clock

    def remember(self, key: object, value: object) -> Fact:
        fact_key = normalize_fact_key(key)
        fact_value = normalize_fact_value(value)
        updated_at = utc_text(self._clock())

        with self._db.transaction() as connection:
            existing = connection.execute(
                "SELECT 1 FROM facts WHERE key = ?", (fact_key,)
            ).fetchone()
            if existing is None:
                count = connection.execute("SELECT COUNT(*) FROM facts").fetchone()[0]
                if count >= MAX_FACT_COUNT:
                    raise FactError(
                        f"Fact storage is full (maximum {MAX_FACT_COUNT} facts); "
                        "forget something first."
                    )
                connection.execute(
                    "INSERT INTO facts (key, value, updated_at) VALUES (?, ?, ?)",
                    (fact_key, fact_value, updated_at),
                )
            else:
                connection.execute(
                    "UPDATE facts SET value = ?, updated_at = ? WHERE key = ?",
                    (fact_value, updated_at, fact_key),
                )

        return Fact(
            key=fact_key,
            value=fact_value,
            updated_at=parse_utc_text(updated_at),
        )

    def forget(self, key: object) -> str | None:
        fact_key = normalize_fact_key(key)
        with self._db.transaction() as connection:
            cursor = connection.execute("DELETE FROM facts WHERE key = ?", (fact_key,))
            return fact_key if cursor.rowcount else None

    def all(self) -> list[Fact]:
        with self._db.connection() as connection:
            rows = connection.execute(
                "SELECT key, value, updated_at FROM facts ORDER BY key"
            ).fetchall()
        return [_fact_from_row(row) for row in rows]

    def prompt_lines(
        self,
        *,
        max_items: int = PROMPT_FACT_LIMIT,
        max_chars: int = PROMPT_FACT_CHAR_LIMIT,
    ) -> list[str]:
        facts = self.all()
        lines: list[str] = []
        used = 0
        omitted = 0

        for index, fact in enumerate(facts):
            if len(lines) >= max_items:
                omitted = len(facts) - index
                break
            line = f"{fact.key}: {fact.value}"
            extra = len(line) + (2 if lines else 0)
            if used + extra > max_chars:
                omitted = len(facts) - index
                break
            lines.append(line)
            used += extra

        if omitted:
            lines.append(
                f"{omitted} more fact(s) omitted from the prompt because of the "
                "size limit."
            )
        return lines


def format_facts(facts: Iterable[Fact]) -> list[str]:
    """Format facts for prompt injection in stable key order."""
    return [f"{fact.key}: {fact.value}" for fact in sorted(facts, key=lambda f: f.key)]
