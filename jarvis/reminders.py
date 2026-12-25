from __future__ import annotations

import logging
import re
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timedelta, tzinfo

from .clock import (
    Clock,
    as_aware,
    local_now,
    parse_utc_text,
    to_utc,
    utc_text,
)
from .notify import Notifier
from .storage import Database

MAX_REMINDER_MESSAGE_CHARS = 500
MAX_NOTIFICATION_ATTEMPTS = 3
MISSED_REMINDER_AGE = timedelta(hours=24)
STALE_CLAIM_AGE = timedelta(minutes=5)
NOTIFICATION_TITLE = "Jarvis reminder"

_RELATIVE_WHEN = re.compile(r"^\+(\d+)\s*([mhd])$", re.IGNORECASE)
_RELATIVE_UNITS = {
    "m": "minutes",
    "h": "hours",
    "d": "days",
}

logger = logging.getLogger(__name__)


class ReminderError(ValueError):
    """Raised when reminder input or an operation is invalid."""


@dataclass(frozen=True)
class Reminder:
    id: int
    message: str
    due_at: datetime
    status: str
    created_at: datetime
    claimed_at: datetime | None
    fired_at: datetime | None
    attempts: int
    last_error: str | None


def normalize_reminder_message(message: object) -> str:
    if not isinstance(message, str):
        raise ReminderError("Reminder message must be a non-empty string.")
    normalized = " ".join(message.split())
    if not normalized:
        raise ReminderError("Reminder message must be a non-empty string.")
    if len(normalized) > MAX_REMINDER_MESSAGE_CHARS:
        raise ReminderError(
            "Reminder message is too long "
            f"(maximum {MAX_REMINDER_MESSAGE_CHARS} characters)."
        )
    return normalized


def parse_when(when: object, *, now: datetime | None = None) -> datetime:
    """Parse a local ISO timestamp or +Nm/+Nh/+Nd delay into a UTC datetime."""
    if not isinstance(when, str) or not when.strip():
        raise ReminderError(
            "when must be a local ISO date/time like 2026-12-25T18:30 "
            "or a relative delay like +15m, +2h, or +1d."
        )

    current = as_aware(now if now is not None else local_now()).replace(
        microsecond=0
    )
    text = when.strip()

    relative = _RELATIVE_WHEN.fullmatch(text)
    if relative is not None:
        amount = int(relative.group(1))
        if amount <= 0:
            raise ReminderError("Relative reminder delays must be greater than zero.")
        unit = _RELATIVE_UNITS[relative.group(2).lower()]
        try:
            due = current + timedelta(**{unit: amount})
        except OverflowError as exc:
            raise ReminderError("Reminder time is out of range.") from exc
    else:
        iso_text = text
        if iso_text.endswith(("Z", "z")):
            iso_text = f"{iso_text[:-1]}+00:00"
        try:
            due = datetime.fromisoformat(iso_text)
        except ValueError as exc:
            raise ReminderError(
                "when must be a local ISO date/time like 2026-12-25T18:30 "
                "or a relative delay like +15m, +2h, or +1d."
            ) from exc
        if due.tzinfo is None:
            due = due.replace(tzinfo=current.tzinfo)
        due = due.replace(microsecond=0)

    due_utc = to_utc(due)
    if due_utc <= to_utc(current):
        raise ReminderError("Reminder time must be in the future.")
    return due_utc


def _reminder_from_row(row: sqlite3.Row) -> Reminder:
    return Reminder(
        id=row["id"],
        message=row["message"],
        due_at=parse_utc_text(row["due_at"]),
        status=row["status"],
        created_at=parse_utc_text(row["created_at"]),
        claimed_at=(
            parse_utc_text(row["claimed_at"]) if row["claimed_at"] is not None else None
        ),
        fired_at=(
            parse_utc_text(row["fired_at"]) if row["fired_at"] is not None else None
        ),
        attempts=row["attempts"],
        last_error=row["last_error"],
    )


class ReminderStore:
    def __init__(self, db: Database, *, clock: Clock = local_now) -> None:
        self._db = db
        self._clock = clock

    def _now(self) -> datetime:
        return as_aware(self._clock()).replace(microsecond=0)

    def local_timezone(self) -> tzinfo:
        return self._now().tzinfo

    def format_local(self, value: datetime) -> str:
        return (
            to_utc(value)
            .astimezone(self.local_timezone())
            .isoformat(timespec="seconds")
        )

    def create(self, message: object, when: object) -> Reminder:
        normalized = normalize_reminder_message(message)
        now = self._now()
        due_at = parse_when(when, now=now)
        return self.add(normalized, due_at, created_at=now)

    def add(
        self,
        message: object,
        due_at: datetime,
        *,
        created_at: datetime | None = None,
    ) -> Reminder:
        normalized = normalize_reminder_message(message)
        due = to_utc(due_at).replace(microsecond=0)
        created = to_utc(created_at if created_at is not None else self._now())

        with self._db.transaction() as connection:
            cursor = connection.execute(
                """
                INSERT INTO reminders (message, due_at, status, created_at)
                VALUES (?, ?, 'pending', ?)
                """,
                (normalized, utc_text(due), utc_text(created)),
            )
            reminder_id = int(cursor.lastrowid)

        return Reminder(
            id=reminder_id,
            message=normalized,
            due_at=parse_utc_text(utc_text(due)),
            status="pending",
            created_at=parse_utc_text(utc_text(created)),
            claimed_at=None,
            fired_at=None,
            attempts=0,
            last_error=None,
        )

    def get(self, reminder_id: int) -> Reminder | None:
        with self._db.connection() as connection:
            row = connection.execute(
                "SELECT * FROM reminders WHERE id = ?", (reminder_id,)
            ).fetchone()
        return _reminder_from_row(row) if row is not None else None

    def list_pending(self) -> list[Reminder]:
        with self._db.connection() as connection:
            rows = connection.execute(
                """
                SELECT * FROM reminders
                WHERE status = 'pending'
                ORDER BY due_at, id
                """
            ).fetchall()
        return [_reminder_from_row(row) for row in rows]

    def cancel(self, reminder_id: object) -> bool:
        if (
            not isinstance(reminder_id, int)
            or isinstance(reminder_id, bool)
            or reminder_id <= 0
        ):
            return False
        with self._db.transaction() as connection:
            cursor = connection.execute(
                """
                UPDATE reminders
                SET status = 'cancelled', claimed_at = NULL
                WHERE id = ? AND status = 'pending'
                """,
                (reminder_id,),
            )
            return cursor.rowcount > 0

    def claim_due(
        self,
        now: datetime,
        *,
        limit: int = 20,
    ) -> list[Reminder]:
        """Move due pending reminders to firing and return them.

        BEGIN IMMEDIATE makes the select-and-claim sequence atomic across the
        CLI and daemon processes.
        """
        now_text = utc_text(now)
        claimed: list[Reminder] = []
        with self._db.transaction() as connection:
            rows = connection.execute(
                """
                SELECT * FROM reminders
                WHERE status = 'pending' AND due_at <= ?
                ORDER BY due_at, id
                LIMIT ?
                """,
                (now_text, max(1, int(limit))),
            ).fetchall()
            for row in rows:
                cursor = connection.execute(
                    """
                    UPDATE reminders
                    SET status = 'firing', claimed_at = ?
                    WHERE id = ? AND status = 'pending'
                    """,
                    (now_text, row["id"]),
                )
                if cursor.rowcount:
                    updated = connection.execute(
                        "SELECT * FROM reminders WHERE id = ?", (row["id"],)
                    ).fetchone()
                    claimed.append(_reminder_from_row(updated))
        return claimed

    def mark_overdue_missed(
        self,
        now: datetime,
        *,
        max_age: timedelta = MISSED_REMINDER_AGE,
    ) -> int:
        cutoff = to_utc(now) - max_age
        with self._db.transaction() as connection:
            cursor = connection.execute(
                """
                UPDATE reminders
                SET status = 'missed',
                    claimed_at = NULL,
                    last_error = 'Missed: more than the overdue cutoff elapsed.'
                WHERE status = 'pending' AND due_at < ?
                """,
                (utc_text(cutoff),),
            )
            return cursor.rowcount

    def recover_stale_claims(
        self,
        now: datetime,
        *,
        stale_after: timedelta = STALE_CLAIM_AGE,
    ) -> int:
        cutoff = to_utc(now) - stale_after
        with self._db.transaction() as connection:
            cursor = connection.execute(
                """
                UPDATE reminders
                SET status = 'pending', claimed_at = NULL
                WHERE status = 'firing'
                  AND (claimed_at IS NULL OR claimed_at < ?)
                """,
                (utc_text(cutoff),),
            )
            return cursor.rowcount

    def mark_fired(self, reminder_id: int, fired_at: datetime) -> bool:
        with self._db.transaction() as connection:
            cursor = connection.execute(
                """
                UPDATE reminders
                SET status = 'fired',
                    fired_at = ?,
                    claimed_at = NULL,
                    last_error = NULL
                WHERE id = ? AND status = 'firing'
                """,
                (utc_text(fired_at), reminder_id),
            )
            return cursor.rowcount > 0

    def mark_failed_attempt(
        self,
        reminder_id: int,
        error: str,
        *,
        max_attempts: int = MAX_NOTIFICATION_ATTEMPTS,
    ) -> str | None:
        with self._db.transaction() as connection:
            row = connection.execute(
                "SELECT status, attempts FROM reminders WHERE id = ?",
                (reminder_id,),
            ).fetchone()
            if row is None or row["status"] != "firing":
                return None
            attempts = int(row["attempts"]) + 1
            status = "failed" if attempts >= max_attempts else "pending"
            connection.execute(
                """
                UPDATE reminders
                SET status = ?,
                    attempts = ?,
                    claimed_at = NULL,
                    last_error = ?
                WHERE id = ?
                """,
                (status, attempts, error[:500], reminder_id),
            )
            return status


class ReminderWorker:
    """Deliver due reminders once per tick using any Notifier implementation."""

    def __init__(
        self,
        store: ReminderStore,
        notifier: Notifier,
        *,
        clock: Clock = local_now,
        max_age: timedelta = MISSED_REMINDER_AGE,
        batch_size: int = 20,
        max_attempts: int = MAX_NOTIFICATION_ATTEMPTS,
    ) -> None:
        self._store = store
        self._notifier = notifier
        self._clock = clock
        self._max_age = max_age
        self._batch_size = batch_size
        self._max_attempts = max_attempts

    def run_once(self) -> int:
        now = as_aware(self._clock()).replace(microsecond=0)

        recovered = self._store.recover_stale_claims(now)
        if recovered:
            logger.info("Recovered %d stale reminder claim(s).", recovered)

        missed = self._store.mark_overdue_missed(now, max_age=self._max_age)
        if missed:
            logger.info("Marked %d overdue reminder(s) as missed.", missed)

        delivered = 0
        for reminder in self._store.claim_due(now, limit=self._batch_size):
            try:
                self._notifier.notify(NOTIFICATION_TITLE, reminder.message)
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
                status = self._store.mark_failed_attempt(
                    reminder.id, error, max_attempts=self._max_attempts
                )
                logger.warning(
                    "Reminder %d notification failed (%s); status=%s.",
                    reminder.id,
                    error,
                    status,
                )
            else:
                self._store.mark_fired(reminder.id, now)
                delivered += 1

        return delivered
