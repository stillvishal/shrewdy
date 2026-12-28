from __future__ import annotations

from typing import Any

from ..reminders import (
    ReminderClarificationRequired,
    ReminderError,
    ReminderStore,
)
from .desktop import ToolError


def set_reminder(
    store: ReminderStore, *, message: object, when: object
) -> dict[str, Any]:
    try:
        reminder = store.create(message, when)
    except ReminderClarificationRequired as exc:
        return {
            "status": "needs_clarification",
            "field": "when",
            "question": str(exc),
            "options": exc.options,
            "message": " ".join(message.split())
            if isinstance(message, str)
            else message,
            "when": when.strip() if isinstance(when, str) else when,
        }
    except ReminderError as exc:
        raise ToolError(str(exc)) from exc
    return {
        "status": "scheduled",
        "id": reminder.id,
        "message": reminder.message,
        "due_at": store.format_local(reminder.due_at),
    }


def list_reminders(store: ReminderStore) -> dict[str, Any]:
    return {
        "reminders": [
            {
                "id": reminder.id,
                "message": reminder.message,
                "due_at": store.format_local(reminder.due_at),
            }
            for reminder in store.list_pending()
        ]
    }


def cancel_reminder(store: ReminderStore, *, id: object) -> dict[str, Any]:
    if not isinstance(id, int) or isinstance(id, bool) or id <= 0:
        raise ToolError("Reminder id must be a positive integer.")
    if not store.cancel(id):
        raise ToolError(f"No pending reminder with id {id}.")
    return {"status": "cancelled", "id": id}
