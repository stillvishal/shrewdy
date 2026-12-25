import json
from datetime import datetime, timezone

from jarvis.services import JarvisServices
from jarvis.storage import Database
from jarvis.tools import registry

NOW = datetime(2026, 12, 25, 15, 0, tzinfo=timezone.utc)


def make_services(tmp_path):
    db = Database(tmp_path / "jarvis.db")
    db.initialize()
    return JarvisServices.from_database(db, clock=lambda: NOW)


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
        "set_reminder", {"message": "Stretch", "when": "tomorrow"}, services=services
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
    assert "local ISO" in payload(bad_time)["error"]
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
