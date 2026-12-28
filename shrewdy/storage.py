from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

SCHEMA_VERSION = 3

DEFAULT_SETTINGS = {
    "assistant_name": "Shrewdy",
    "wake_word_model": "hey_shrewdy",
    "wake_word_threshold": "0.5",
    "model_path": "",
    "llama_server_path": "",
    "setup_completed": "false",
    "window_icon_path": "",
    "avatar_mode": "animated",
    "avatar_dir": "",
    "avatar_idle_path": "",
    "avatar_typing_path": "",
    "backend_mode": "local",
    "api_base_url": "",
    "api_key": "",
    "api_model": "",
}

SETTINGS_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS settings (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS facts (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS reminders (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    message TEXT NOT NULL,
    due_at TEXT NOT NULL,
    status TEXT NOT NULL CHECK (
        status IN ('pending', 'firing', 'fired', 'cancelled', 'failed', 'missed')
    ),
    created_at TEXT NOT NULL,
    claimed_at TEXT,
    fired_at TEXT,
    attempts INTEGER NOT NULL DEFAULT 0,
    last_error TEXT,
    completed_at TEXT
);

CREATE INDEX IF NOT EXISTS idx_reminders_status_due
    ON reminders(status, due_at);
""" + SETTINGS_SCHEMA_SQL


def _normalize_setting_key(key: object) -> str:
    if not isinstance(key, str):
        raise ValueError("Setting key must be a non-empty string.")
    normalized = key.strip()
    if not normalized:
        raise ValueError("Setting key must be a non-empty string.")
    return normalized


def _normalize_setting_value(value: object) -> str:
    if value is None:
        raise ValueError("Setting value must not be None.")
    return value if isinstance(value, str) else str(value)


class Database:
    """Small SQLite wrapper that opens a fresh connection per operation.

    Short-lived connections make it safe for the CLI and reminder daemon to
    share the same database file without passing connections across threads.
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    @contextmanager
    def connection(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(str(self.path), timeout=5.0)
        connection.row_factory = sqlite3.Row
        try:
            connection.execute("PRAGMA foreign_keys = ON")
            connection.execute("PRAGMA busy_timeout = 5000")
            yield connection
        finally:
            connection.close()

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        with self.connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            try:
                yield connection
            except BaseException:
                connection.rollback()
                raise
            else:
                connection.commit()

    def initialize(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connection() as connection:
            version = int(connection.execute("PRAGMA user_version").fetchone()[0])
            if version > SCHEMA_VERSION:
                raise RuntimeError(
                    f"Database schema version {version} is newer than supported "
                    f"version {SCHEMA_VERSION}."
                )
            connection.execute("PRAGMA journal_mode = WAL")
            if version < 1:
                connection.executescript(SCHEMA_SQL)
                version = 1
            if version < 2:
                connection.executescript(SETTINGS_SCHEMA_SQL)
                version = 2
            if version < 3:
                reminder_columns = {
                    row["name"]
                    for row in connection.execute(
                        "PRAGMA table_info(reminders)"
                    ).fetchall()
                }
                if "completed_at" not in reminder_columns:
                    connection.execute(
                        "ALTER TABLE reminders ADD COLUMN completed_at TEXT"
                    )
                version = 3
            # Always ensure the settings table exists for older databases, then
            # seed defaults only when a key is missing.
            connection.executescript(SETTINGS_SCHEMA_SQL)
            for key, value in DEFAULT_SETTINGS.items():
                connection.execute(
                    "INSERT OR IGNORE INTO settings (key, value) VALUES (?, ?)",
                    (key, value),
                )
            connection.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
            connection.commit()

    def get_setting(self, key: str, default: str | None = None) -> str | None:
        normalized_key = _normalize_setting_key(key)
        with self.connection() as connection:
            row = connection.execute(
                "SELECT value FROM settings WHERE key = ?", (normalized_key,)
            ).fetchone()
        return default if row is None else row["value"]

    def set_setting(self, key: str, value: object) -> str:
        normalized_key = _normalize_setting_key(key)
        normalized_value = _normalize_setting_value(value)
        with self.transaction() as connection:
            connection.execute(
                """
                INSERT INTO settings (key, value) VALUES (?, ?)
                ON CONFLICT(key) DO UPDATE SET value = excluded.value
                """,
                (normalized_key, normalized_value),
            )
        return normalized_value

    def get_all_settings(self) -> dict[str, str]:
        with self.connection() as connection:
            rows = connection.execute(
                "SELECT key, value FROM settings ORDER BY key"
            ).fetchall()
        return {row["key"]: row["value"] for row in rows}

    def seed_default_settings(self) -> None:
        with self.transaction() as connection:
            for key, value in DEFAULT_SETTINGS.items():
                connection.execute(
                    "INSERT OR IGNORE INTO settings (key, value) VALUES (?, ?)",
                    (key, value),
                )


def _default_database() -> Database:
    from .config import get_db_path

    database = Database(get_db_path())
    database.initialize()
    return database


def get_setting(
    key: str,
    default: str | None = None,
    *,
    db: Database | None = None,
) -> str | None:
    """Read one setting from ``shrewdy.db`` (or an explicit Database)."""
    target = db if db is not None else _default_database()
    return target.get_setting(key, default)


def set_setting(
    key: str,
    value: object,
    *,
    db: Database | None = None,
) -> str:
    """Write one setting to ``shrewdy.db`` (or an explicit Database)."""
    target = db if db is not None else _default_database()
    return target.set_setting(key, value)


def get_all_settings(*, db: Database | None = None) -> dict[str, str]:
    """Return every setting from ``shrewdy.db`` (or an explicit Database)."""
    target = db if db is not None else _default_database()
    return target.get_all_settings()
