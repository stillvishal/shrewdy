import json
from datetime import datetime, timezone

from shrewdy.services import ShrewdyServices
from shrewdy.storage import Database
from shrewdy.tools import registry

NOW = datetime(2026, 12, 25, 15, 0, tzinfo=timezone.utc)


def make_services(tmp_path):
    db = Database(tmp_path / "shrewdy.db")
    db.initialize()
    return ShrewdyServices.from_database(db, clock=lambda: NOW)


def payload(outcome):
    return json.loads(outcome.content)


def test_remember_and_forget_fact_tools_use_services(tmp_path):
    services = make_services(tmp_path)

    remembered = registry.execute_tool(
        "remember_fact",
        {"key": " Favorite Color ", "value": " blue "},
        services=services,
    )
    updated = registry.execute_tool(
        "remember_fact",
        '{"key": "favorite color", "value": "green"}',
        services=services,
    )
    forgotten = registry.execute_tool(
        "forget_fact", {"key": "FAVORITE COLOR"}, services=services
    )
    missing = registry.execute_tool(
        "forget_fact", {"key": "favorite color"}, services=services
    )

    assert remembered.ok is True
    assert payload(remembered) == {
        "status": "remembered",
        "key": "favorite color",
        "value": "blue",
    }
    assert payload(updated) == {
        "status": "remembered",
        "key": "favorite color",
        "value": "green",
    }
    assert forgotten.ok is True
    assert payload(forgotten) == {"status": "forgotten", "key": "favorite color"}
    assert missing.ok is False
    assert "No fact is stored" in payload(missing)["error"]


def test_fact_tool_validation_errors_become_error_outcomes(tmp_path):
    services = make_services(tmp_path)

    invalid = registry.execute_tool(
        "remember_fact", {"key": "role", "value": "   "}, services=services
    )
    extra = registry.execute_tool(
        "remember_fact",
        {"key": "role", "value": "engineer", "extra": 1},
        services=services,
    )

    assert invalid.ok is False
    assert "non-empty" in payload(invalid)["error"]
    assert extra.ok is False
    assert "Unexpected argument" in payload(extra)["error"]
    assert services.facts.all() == []


def test_set_list_cancel_reminder_tools(tmp_path):
    services = make_services(tmp_path)

    scheduled = registry.execute_tool(
        "set_reminder",
        {"message": "Stretch", "when": "+15m"},
        services=services,
    )
    listed = registry.execute_tool("list_reminders", {}, services=services)
    cancelled = registry.execute_tool(
        "cancel_reminder", {"id": 1}, services=services
    )
    listed_after = registry.execute_tool("list_reminders", {}, services=services)
    cancel_again = registry.execute_tool(
        "cancel_reminder", {"id": 1}, services=services
    )

    assert scheduled.ok is True
    assert payload(scheduled) == {
        "status": "scheduled",
        "id": 1,
        "message": "Stretch",
        "due_at": "2026-12-25T15:15:00+00:00",
    }
    assert payload(listed) == {
        "reminders": [
            {
                "id": 1,
                "message": "Stretch",
                "due_at": "2026-12-25T15:15:00+00:00",
            }
        ]
    }
    assert cancelled.ok is True
    assert payload(cancelled) == {"status": "cancelled", "id": 1}
    assert payload(listed_after) == {"reminders": []}
    assert cancel_again.ok is False
    assert "No pending reminder" in payload(cancel_again)["error"]


def test_set_reminder_tool_reports_parse_and_future_errors(tmp_path):
    services = make_services(tmp_path)

    bad_time = registry.execute_tool(
        "set_reminder", {"message": "Stretch", "when": "someday"}, services=services
    )
    past = registry.execute_tool(
        "set_reminder",
        {"message": "Stretch", "when": "2026-12-25T14:00"},
        services=services,
    )
    bad_message = registry.execute_tool(
        "set_reminder", {"message": " ", "when": "+15m"}, services=services
    )

    assert bad_time.ok is False
    error = payload(bad_time)["error"]
    assert "local ISO" in error
    assert "tomorrow 18:42" in error
    assert "saturday" in error
    assert "retry set_reminder" in error
    assert past.ok is False
    assert "future" in payload(past)["error"]
    assert bad_message.ok is False
    assert "non-empty" in payload(bad_message)["error"]
    assert services.reminders.list_pending() == []


def test_cancel_reminder_tool_rejects_invalid_ids(tmp_path):
    services = make_services(tmp_path)

    for value in (0, -2, "1", True):
        outcome = registry.execute_tool(
            "cancel_reminder", {"id": value}, services=services
        )
        assert outcome.ok is False
        assert "positive integer" in payload(outcome)["error"]


def test_reminder_tools_require_services_context():
    scheduled = registry.execute_tool(
        "set_reminder", {"message": "Stretch", "when": "+15m"}
    )
    listed = registry.execute_tool("list_reminders", {})

    assert scheduled.ok is False
    assert listed.ok is False
    assert payload(scheduled) == {"error": "Reminder storage is not available."}
    assert payload(listed) == {"error": "Reminder storage is not available."}


def test_set_reminder_resolves_weekday_and_returns_structured_ampm_clarification(
    tmp_path,
):
    db = Database(tmp_path / "shrewdy.db")
    db.initialize()
    monday = datetime(2026, 12, 28, 10, 0, tzinfo=timezone.utc)
    services = ShrewdyServices.from_database(db, clock=lambda: monday)

    scheduled = registry.execute_tool(
        "set_reminder",
        {"message": "Do the DSA question", "when": "Friday"},
        services=services,
    )
    ambiguous = registry.execute_tool(
        "set_reminder",
        {"message": "Stretch", "when": "12 30"},
        services=services,
    )
    ambiguous_two = registry.execute_tool(
        "set_reminder",
        {"message": "Stretch", "when": "7 15"},
        services=services,
    )

    assert scheduled.ok is True
    assert payload(scheduled) == {
        "status": "scheduled",
        "id": 1,
        "message": "Do the DSA question",
        "due_at": "2027-01-01T09:00:00+00:00",
    }
    assert ambiguous.ok is True
    clarification = payload(ambiguous)
    assert clarification["status"] == "needs_clarification"
    assert clarification["field"] == "when"
    assert "AM" in clarification["question"]
    assert "PM" in clarification["question"]
    assert clarification["options"] == ["12:30 AM", "12:30 PM"]
    assert clarification["message"] == "Stretch"
    assert clarification["when"] == "12 30"
    assert payload(ambiguous_two)["options"] == ["7:15 AM", "7:15 PM"]
    assert [item.message for item in services.reminders.list_pending()] == [
        "Do the DSA question"
    ]


def test_set_reminder_accepts_short_weekday_alias_immediately(tmp_path):
    db = Database(tmp_path / "shrewdy.db")
    db.initialize()
    monday = datetime(2026, 12, 28, 18, 42, tzinfo=timezone.utc)
    services = ShrewdyServices.from_database(db, clock=lambda: monday)

    outcome = registry.execute_tool(
        "set_reminder",
        {"message": "install deadpool", "when": "sat"},
        services=services,
    )

    assert outcome.ok is True
    assert payload(outcome) == {
        "status": "scheduled",
        "id": 1,
        "message": "install deadpool",
        "due_at": "2027-01-02T09:00:00+00:00",
    }
