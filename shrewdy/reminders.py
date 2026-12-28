from __future__ import annotations

import logging
import re
import sqlite3
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, tzinfo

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
NOTIFICATION_TITLE = "Shrewdy reminder"

_RELATIVE_WHEN = re.compile(r"^\+(\d+)\s*([mhd])$", re.IGNORECASE)
_RELATIVE_UNITS = {
    "m": "minutes",
    "h": "hours",
    "d": "days",
}
_WEEKDAY_NAMES = (
    "monday",
    "tuesday",
    "wednesday",
    "thursday",
    "friday",
    "saturday",
    "sunday",
)
_WEEKDAY_ALIASES = {
    "monday": "monday",
    "mon": "monday",
    "tuesday": "tuesday",
    "tues": "tuesday",
    "tue": "tuesday",
    "wednesday": "wednesday",
    "wed": "wednesday",
    "thursday": "thursday",
    "thurs": "thursday",
    "thur": "thursday",
    "thu": "thursday",
    "friday": "friday",
    "fri": "friday",
    "saturday": "saturday",
    "sat": "saturday",
    "sunday": "sunday",
    "sun": "sunday",
}
_WEEKDAY_PATTERN = "|".join(
    sorted(_WEEKDAY_ALIASES, key=len, reverse=True)
)
_DATE_PREFIX = re.compile(
    r"^(?P<date>today|tomorrow|next\s+(?P<next_weekday>"
    + _WEEKDAY_PATTERN
    + r")|(?:on\s+)?(?P<weekday>"
    + _WEEKDAY_PATTERN
    + r"))(?=$|[,\s])",
    re.IGNORECASE,
)
_TIME_PHRASE = re.compile(
    r"^(?:(?P<hour_colon>\d{1,2}):(?P<minute_colon>\d{2})"
    r"|(?P<hour_space>\d{1,2})\s+(?P<minute_space>\d{2})"
    r"|(?P<hour_only>\d{1,2}))"
    r"\s*(?P<meridiem>a\.?m\.?|p\.?m\.?)?$",
    re.IGNORECASE,
)
_WHEN_HELP = (
    "when must be a valid reminder time: a local ISO date/time like "
    "2026-12-25T18:30, a relative delay like +15m, +2h, or +1d, or a date "
    "phrase like today, tomorrow, saturday, or friday (optionally with a "
    "time such as tomorrow 18:42 or friday 7pm). Do not calculate dates "
    "yourself or ask for confirmation; retry set_reminder once with a "
    "corrected valid when value such as saturday, tomorrow 18:42, or an "
    "ISO timestamp."
)
_DEFAULT_DATE_ONLY_HOUR = 9

logger = logging.getLogger(__name__)


class ReminderError(ValueError):
    """Raised when reminder input or an operation is invalid."""


class ReminderClarificationRequired(ReminderError):
    """Raised when a bare clock time needs an explicit AM/PM answer."""

    def __init__(self, message: str, *, options: list[str] | None = None) -> None:
        super().__init__(message)
        self.options = list(options or [])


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
    completed_at: datetime | None = None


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


def _format_clock(hour24: int, minute: int) -> str:
    suffix = "AM" if hour24 < 12 else "PM"
    hour12 = hour24 % 12 or 12
    return f"{hour12}:{minute:02d} {suffix}"


def _parse_time_phrase(phrase: str) -> tuple[int, int, bool]:
    """Return ``(hour24, minute, is_ambiguous)`` for a time phrase.

    Only 24-hour values (0 or 13-23) or explicit AM/PM values are accepted as
    unambiguous. Clock times in the 1-12 range without AM/PM are ambiguous.
    """
    match = _TIME_PHRASE.fullmatch(phrase.strip())
    if match is None:
        raise ReminderError(_WHEN_HELP)
    hour = int(
        match.group("hour_colon")
        or match.group("hour_space")
        or match.group("hour_only")
    )
    minute = int(
        match.group("minute_colon") or match.group("minute_space") or "0"
    )
    if not 0 <= minute <= 59:
        raise ReminderError("Reminder minute must be between 0 and 59.")

    meridiem = match.group("meridiem")
    if meridiem:
        normalized_meridiem = meridiem.lower().replace(".", "")
        if not 1 <= hour <= 12:
            raise ReminderError(
                "Hour must be between 1 and 12 when AM/PM is specified."
            )
        if normalized_meridiem == "am":
            hour24 = 0 if hour == 12 else hour
        else:
            hour24 = 12 if hour == 12 else hour + 12
        return hour24, minute, False

    if hour > 23:
        raise ReminderError("Reminder hour must be between 0 and 23.")
    ambiguous = 1 <= hour <= 12
    return hour, minute, ambiguous


def _clarification_for_bare_time(hour: int, minute: int) -> ReminderClarificationRequired:
    am_hour = 0 if hour == 12 else hour
    pm_hour = 12 if hour == 12 else hour + 12
    am_label = _format_clock(am_hour, minute)
    pm_label = _format_clock(pm_hour, minute)
    display_time = f"{hour}:{minute:02d}"
    return ReminderClarificationRequired(
        f"Please clarify AM or PM for {display_time}: "
        f"is it {am_label} or {pm_label}?",
        options=[am_label, pm_label],
    )


def _resolve_date_phrase(match: re.Match[str], current: datetime) -> date:
    token = match.group("date").lower().strip()
    if token == "today":
        return current.date()
    if token == "tomorrow":
        return current.date() + timedelta(days=1)
    weekday_token = (
        match.group("next_weekday") or match.group("weekday")
    ).lower()
    weekday_name = _WEEKDAY_ALIASES[weekday_token]
    target_weekday = _WEEKDAY_NAMES.index(weekday_name)
    days_ahead = (target_weekday - current.weekday()) % 7
    if days_ahead == 0:
        days_ahead = 7
    return current.date() + timedelta(days=days_ahead)


def parse_when(when: object, *, now: datetime | None = None) -> datetime:
    """Parse local ISO, relative delay, or natural date/time phrases.

    Natural date phrases include ``today``, ``tomorrow``, bare weekday names
    and short aliases (``friday``, ``sat``), and ``next friday``, optionally
    followed by a time such as ``7pm``. Bare 1-12 clock times without AM/PM
    raise
    :class:`ReminderClarificationRequired` instead of guessing.
    """
    if not isinstance(when, str) or not when.strip():
        raise ReminderError(_WHEN_HELP)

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
        due_utc = to_utc(due)
        if due_utc <= to_utc(current):
            raise ReminderError("Reminder time must be in the future.")
        return due_utc

    iso_text = text
    if iso_text.endswith(("Z", "z")):
        iso_text = f"{iso_text[:-1]}+00:00"
    try:
        due = datetime.fromisoformat(iso_text)
    except ValueError:
        due = None
    if due is not None:
        if due.tzinfo is None:
            due = due.replace(tzinfo=current.tzinfo)
        due = due.replace(microsecond=0)
        due_utc = to_utc(due)
        if due_utc <= to_utc(current):
            raise ReminderError("Reminder time must be in the future.")
        return due_utc

    date_match = _DATE_PREFIX.match(text)
    if date_match is not None:
        target_date = _resolve_date_phrase(date_match, current)
        remainder = text[date_match.end() :].strip()
        if remainder.startswith(","):
            remainder = remainder[1:].strip()
        if remainder.lower() == "at":
            remainder = ""
        elif remainder.lower().startswith("at "):
            remainder = remainder[3:].strip()
        if not remainder:
            due_local = datetime.combine(
                target_date,
                time(_DEFAULT_DATE_ONLY_HOUR, 0),
                tzinfo=current.tzinfo,
            )
        else:
            hour, minute, ambiguous = _parse_time_phrase(remainder)
            if ambiguous:
                raise _clarification_for_bare_time(hour, minute)
            due_local = datetime.combine(
                target_date,
                time(hour, minute),
                tzinfo=current.tzinfo,
            )
    else:
        hour, minute, ambiguous = _parse_time_phrase(text)
        if ambiguous:
            raise _clarification_for_bare_time(hour, minute)
        due_local = datetime.combine(
            current.date(),
            time(hour, minute),
            tzinfo=current.tzinfo,
        )
        if to_utc(due_local) <= to_utc(current):
            due_local = due_local + timedelta(days=1)

    due_utc = to_utc(due_local)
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
        completed_at=(
            parse_utc_text(row["completed_at"])
            if row["completed_at"] is not None
            else None
        ),
    )


class ReminderStore:
    def __init__(self, db: Database, *, clock: Clock = local_now) -> None:
        self._db = db
        self._clock = clock

    def _now(self) -> datetime:
        return as_aware(self._clock()).replace(microsecond=0)

    def now(self) -> datetime:
        return self._now()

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
            completed_at=None,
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
                WHERE status = 'pending' AND completed_at IS NULL
                ORDER BY due_at, id
                """
            ).fetchall()
        return [_reminder_from_row(row) for row in rows]

    def list_all(self) -> list[Reminder]:
        """Return all non-cancelled reminders, including completed/overdue ones."""
        with self._db.connection() as connection:
            rows = connection.execute(
                """
                SELECT * FROM reminders
                WHERE status != 'cancelled'
                ORDER BY due_at, id
                """
            ).fetchall()
        return [_reminder_from_row(row) for row in rows]

    def is_overdue(self, reminder: Reminder, *, now: datetime | None = None) -> bool:
        current = as_aware(now if now is not None else self._now())
        return (
            reminder.completed_at is None
            and reminder.status != "cancelled"
            and to_utc(reminder.due_at) <= to_utc(current)
        )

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
                WHERE id = ? AND status = 'pending' AND completed_at IS NULL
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
                WHERE status = 'pending' AND completed_at IS NULL AND due_at <= ?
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
                WHERE status = 'pending' AND completed_at IS NULL AND due_at < ?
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

    def set_completed(
        self,
        reminder_id: object,
        completed: bool | None = None,
        *,
        now: datetime | None = None,
    ) -> Reminder | None:
        """Persist a manual completion checkbox state for a reminder."""
        if (
            not isinstance(reminder_id, int)
            or isinstance(reminder_id, bool)
            or reminder_id <= 0
        ):
            return None
        current = as_aware(now if now is not None else self._now()).replace(
            microsecond=0
        )
        with self._db.transaction() as connection:
            row = connection.execute(
                "SELECT * FROM reminders WHERE id = ? AND status != 'cancelled'",
                (reminder_id,),
            ).fetchone()
            if row is None:
                return None
            currently_completed = row["completed_at"] is not None
            target_completed = (
                not currently_completed if completed is None else bool(completed)
            )
            completed_text = utc_text(current) if target_completed else None
            connection.execute(
                "UPDATE reminders SET completed_at = ? WHERE id = ?",
                (completed_text, reminder_id),
            )
            updated = connection.execute(
                "SELECT * FROM reminders WHERE id = ?", (reminder_id,)
            ).fetchone()
        return _reminder_from_row(updated)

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
