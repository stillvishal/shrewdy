from __future__ import annotations

from dataclasses import dataclass

from .clock import Clock, local_now
from .facts import FactStore
from .reminders import ReminderStore
from .settings import SettingsStore
from .storage import Database


@dataclass(frozen=True)
class JarvisServices:
    """Stores shared by the CLI tool loop and tests."""

    facts: FactStore
    reminders: ReminderStore
    settings: SettingsStore | None = None

    @classmethod
    def from_database(
        cls, db: Database, *, clock: Clock = local_now
    ) -> "JarvisServices":
        return cls(
            facts=FactStore(db, clock=clock),
            reminders=ReminderStore(db, clock=clock),
            settings=SettingsStore(db),
        )
