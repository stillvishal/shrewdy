import sqlite3

import pytest

from shrewdy.storage import SCHEMA_VERSION, Database


def test_initialize_creates_schema_and_is_idempotent(tmp_path):
    db = Database(tmp_path / "nested" / "shrewdy.db")
    db.initialize()
    db.initialize()

    with db.connection() as connection:
        version = connection.execute("PRAGMA user_version").fetchone()[0]
        tables = {
            row["name"]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            ).fetchall()
        }
        journal_mode = connection.execute("PRAGMA journal_mode").fetchone()[0]

    assert version == SCHEMA_VERSION
    assert {"facts", "reminders"} <= tables
    assert journal_mode.lower() == "wal"


def test_reopening_database_preserves_rows(tmp_path):
    path = tmp_path / "shrewdy.db"
    db = Database(path)
    db.initialize()
    with db.transaction() as connection:
        connection.execute(
            "INSERT INTO facts (key, value, updated_at) VALUES (?, ?, ?)",
            ("role", "engineer", "2026-12-25T15:00:00+00:00"),
        )

    reopened = Database(path)
    reopened.initialize()
    with reopened.connection() as connection:
        rows = connection.execute("SELECT key, value FROM facts").fetchall()

    assert [(row["key"], row["value"]) for row in rows] == [("role", "engineer")]


def test_transaction_rolls_back_on_error(tmp_path):
    db = Database(tmp_path / "shrewdy.db")
    db.initialize()

    with pytest.raises(RuntimeError, match="abort"):
        with db.transaction() as connection:
            connection.execute(
                "INSERT INTO facts (key, value, updated_at) VALUES (?, ?, ?)",
                ("role", "engineer", "2026-12-25T15:00:00+00:00"),
            )
            raise RuntimeError("abort")

    with db.connection() as connection:
        count = connection.execute("SELECT COUNT(*) FROM facts").fetchone()[0]
    assert count == 0


def test_reminder_status_constraint_rejects_unknown_status(tmp_path):
    db = Database(tmp_path / "shrewdy.db")
    db.initialize()

    with pytest.raises(sqlite3.IntegrityError):
        with db.transaction() as connection:
            connection.execute(
                """
                INSERT INTO reminders (message, due_at, status, created_at)
                VALUES ('x', '2026-12-25T16:00:00+00:00', 'bogus',
                        '2026-12-25T15:00:00+00:00')
                """
            )


def test_initialize_rejects_newer_schema_version(tmp_path):
    db = Database(tmp_path / "shrewdy.db")
    db.initialize()
    with db.transaction() as connection:
        connection.execute(f"PRAGMA user_version = {SCHEMA_VERSION + 1}")

    with pytest.raises(RuntimeError, match="newer than supported"):
        db.initialize()
