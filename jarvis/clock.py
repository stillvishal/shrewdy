from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timezone

Clock = Callable[[], datetime]


def local_now() -> datetime:
    """Return the current time as an aware local datetime, to whole seconds."""
    return datetime.now().astimezone().replace(microsecond=0)


def as_aware(value: datetime) -> datetime:
    """Interpret a naive datetime in the system local timezone."""
    if value.tzinfo is None:
        return value.astimezone()
    return value


def to_utc(value: datetime) -> datetime:
    return as_aware(value).astimezone(timezone.utc)


def utc_text(value: datetime) -> str:
    """Serialize a datetime as a sortable UTC ISO-8601 string."""
    return to_utc(value).isoformat(timespec="seconds")


def parse_utc_text(value: str) -> datetime:
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)
