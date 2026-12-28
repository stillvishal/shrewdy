from datetime import datetime, timedelta, timezone

import pytest

import shrewdy.reminders as reminders_module
from shrewdy.reminders import (
    NOTIFICATION_TITLE,
    ReminderClarificationRequired,
    ReminderError,
    ReminderStore,
    ReminderWorker,
    normalize_reminder_message,
    parse_when,
)
from shrewdy.storage import Database

NOW = datetime(2026, 12, 25, 15, 0, tzinfo=timezone.utc)
IST = timezone(timedelta(hours=5, minutes=30))


def make_store(tmp_path, now=NOW):
    db = Database(tmp_path / "shrewdy.db")
    db.initialize()
    return ReminderStore(db, clock=lambda: now)


class RecordingNotifier:
    def __init__(self, fail_times=0):
        self.calls = []
        self.fail_times = fail_times

    def notify(self, title, message):
        self.calls.append((title, message))
        if self.fail_times > 0:
            self.fail_times -= 1
            raise RuntimeError("toast unavailable")


def test_parse_when_relative_delays_from_local_timezone():
    local_now = datetime(2026, 12, 25, 10, 0, tzinfo=IST)

    assert parse_when("+15m", now=local_now) == datetime(
        2026, 12, 25, 4, 45, tzinfo=timezone.utc
    )
    assert parse_when(" +2h ", now=local_now) == datetime(
        2026, 12, 25, 6, 30, tzinfo=timezone.utc
    )
    assert parse_when("+1d", now=local_now) == datetime(
        2026, 12, 26, 4, 30, tzinfo=timezone.utc
    )


def test_parse_when_local_iso_and_explicit_offsets():
    local_now = datetime(2026, 12, 25, 10, 0, tzinfo=IST)

    assert parse_when("2026-12-25T10:30", now=local_now) == datetime(
        2026, 12, 25, 5, 0, tzinfo=timezone.utc
    )
    assert parse_when("2026-12-25T05:30:00Z", now=local_now) == datetime(
        2026, 12, 25, 5, 30, tzinfo=timezone.utc
    )
    assert parse_when("2026-12-25T12:00:00+02:00", now=local_now) == datetime(
        2026, 12, 25, 10, 0, tzinfo=timezone.utc
    )


@pytest.mark.parametrize(
    "value",
    ["", "   ", None, 5, "someday", "+0m", "+m", "+15s", "2026-12-25T09:59", "2026-12-25T10:00"],
)
def test_parse_when_rejects_invalid_or_past_values(value):
    local_now = datetime(2026, 12, 25, 10, 0, tzinfo=IST)

    with pytest.raises(ReminderError):
        parse_when(value, now=local_now)


def test_parse_when_resolves_relative_date_words_and_weekdays():
    monday = datetime(2026, 12, 28, 10, 0, tzinfo=timezone.utc)

    assert parse_when("Friday", now=monday) == datetime(
        2027, 1, 1, 9, 0, tzinfo=timezone.utc
    )
    assert parse_when("next Friday", now=monday) == datetime(
        2027, 1, 1, 9, 0, tzinfo=timezone.utc
    )
    assert parse_when("tomorrow", now=monday) == datetime(
        2026, 12, 29, 9, 0, tzinfo=timezone.utc
    )
    assert parse_when("today at 9pm", now=monday) == datetime(
        2026, 12, 28, 21, 0, tzinfo=timezone.utc
    )
    assert parse_when("friday at 7:15 pm", now=monday) == datetime(
        2027, 1, 1, 19, 15, tzinfo=timezone.utc
    )
    assert parse_when("tomorrow at 12 30 pm", now=monday) == datetime(
        2026, 12, 29, 12, 30, tzinfo=timezone.utc
    )
    assert parse_when("Wednesday", now=datetime(2026, 12, 30, 10, 0, tzinfo=timezone.utc)) == datetime(
        2027, 1, 6, 9, 0, tzinfo=timezone.utc
    )


@pytest.mark.parametrize(
    "alias",
    ["mon", "tue", "tues", "wed", "thu", "thur", "thurs", "fri", "sat", "sun"],
)
def test_parse_when_accepts_short_weekday_aliases(alias):
    monday = datetime(2026, 12, 28, 10, 0, tzinfo=timezone.utc)
    full = {
        "mon": "monday",
        "tue": "tuesday",
        "tues": "tuesday",
        "wed": "wednesday",
        "thu": "thursday",
        "thur": "thursday",
        "thurs": "thursday",
        "fri": "friday",
        "sat": "saturday",
        "sun": "sunday",
    }[alias]
    assert parse_when(alias, now=monday) == parse_when(full, now=monday)
    assert parse_when(f"on {alias}", now=monday) == parse_when(full, now=monday)
    assert parse_when(f"next {alias}", now=monday) == parse_when(full, now=monday)


def test_parse_when_malformed_when_error_instructs_valid_format():
    monday = datetime(2026, 12, 28, 10, 0, tzinfo=timezone.utc)
    with pytest.raises(ReminderError) as excinfo:
        parse_when("tomorrow, 3 days from now", now=monday)
    message = str(excinfo.value)
    assert "tomorrow 18:42" in message
    assert "saturday" in message
    assert "ISO" in message
    assert "retry set_reminder" in message


@pytest.mark.parametrize(
    ("value", "options"),
    [
        ("12 30", ["12:30 AM", "12:30 PM"]),
        ("7 15", ["7:15 AM", "7:15 PM"]),
        ("tomorrow 7:15", ["7:15 AM", "7:15 PM"]),
        ("Friday at 12 30", ["12:30 AM", "12:30 PM"]),
    ],
)
def test_parse_when_bare_clock_times_ask_for_am_pm_clarification(
    value, options
):
    monday = datetime(2026, 12, 28, 10, 0, tzinfo=timezone.utc)

    with pytest.raises(ReminderClarificationRequired) as excinfo:
        parse_when(value, now=monday)

    assert excinfo.value.options == options
    assert "AM" in str(excinfo.value)
    assert "PM" in str(excinfo.value)


def test_parse_when_defaults_to_local_now(monkeypatch):
    fixed = datetime(2026, 12, 25, 10, 0, tzinfo=IST)
    monkeypatch.setattr(reminders_module, "local_now", lambda: fixed)

    assert parse_when("+1m") == datetime(2026, 12, 25, 4, 31, tzinfo=timezone.utc)


def test_parse_when_normalizes_seconds_and_rejects_overflow():
    local_now = datetime(2026, 12, 25, 10, 0, tzinfo=IST)

    assert parse_when("2026-12-25T10:30:45.987", now=local_now) == datetime(
        2026, 12, 25, 5, 0, 45, tzinfo=timezone.utc
    )
    with pytest.raises(ReminderError, match="out of range"):
        parse_when("+999999999999999999999d", now=local_now)


@pytest.mark.parametrize("message", ["", "   ", None, 3, "x" * 501])
def test_invalid_reminder_messages_are_rejected(message):
    with pytest.raises(ReminderError):
        normalize_reminder_message(message)


def test_create_list_cancel_and_get_reminder(tmp_path):
    local_time = datetime(2026, 12, 25, 10, 0, tzinfo=IST)
    store = make_store(tmp_path, local_time)

    first = store.create("  Stretch   your legs ", "+15m")
    second = store.create("Call home", "2026-12-25T10:30")

    assert first.due_at == datetime(2026, 12, 25, 4, 45, tzinfo=timezone.utc)
    assert first.created_at == datetime(2026, 12, 25, 4, 30, tzinfo=timezone.utc)
    assert first.status == "pending"
    assert second.due_at == datetime(2026, 12, 25, 5, 0, tzinfo=timezone.utc)
    assert store.format_local(first.due_at) == "2026-12-25T10:15:00+05:30"
    assert [reminder.id for reminder in store.list_pending()] == [1, 2]

    assert store.cancel(first.id) is True
    assert store.cancel(first.id) is False
    assert store.cancel("1") is False
    assert store.cancel(0) is False
    assert store.cancel(True) is False
    assert [reminder.message for reminder in store.list_pending()] == ["Call home"]
    assert store.get(first.id).status == "cancelled"
    assert store.get(999) is None


def test_claim_due_is_ordered_atomic_and_marks_firing(tmp_path):
    store = make_store(tmp_path)
    late = store.add("later", NOW + timedelta(minutes=5))
    due = store.add("due", NOW)
    also_due = store.add("also due", NOW)
    future = store.add("future", NOW + timedelta(minutes=30))

    claimed = store.claim_due(NOW, limit=2)

    assert [reminder.id for reminder in claimed] == [due.id, also_due.id]
    assert [reminder.status for reminder in claimed] == ["firing", "firing"]
    assert all(reminder.claimed_at == NOW for reminder in claimed)
    assert store.claim_due(NOW, limit=2) == []
    assert [reminder.id for reminder in store.list_pending()] == [
        late.id,
        future.id,
    ]


def test_mark_fired_removes_reminder_from_pending(tmp_path):
    store = make_store(tmp_path)
    reminder = store.add("ping", NOW)
    store.claim_due(NOW)

    fired_at = NOW + timedelta(seconds=10)
    assert store.mark_fired(reminder.id, fired_at) is True
    assert store.mark_fired(reminder.id, fired_at) is False

    stored = store.get(reminder.id)
    assert stored.status == "fired"
    assert stored.fired_at == fired_at
    assert stored.claimed_at is None
    assert store.claim_due(NOW + timedelta(hours=1)) == []


def test_failed_notification_retries_then_marks_failed(tmp_path):
    store = make_store(tmp_path)
    reminder = store.add("ping", NOW)

    for expected_attempt in (1, 2):
        assert store.claim_due(NOW)
        status = store.mark_failed_attempt(reminder.id, "first\nsecond")
        assert status == "pending"
        stored = store.get(reminder.id)
        assert stored.status == "pending"
        assert stored.attempts == expected_attempt
        assert stored.claimed_at is None
        assert stored.last_error == "first\nsecond"

    assert store.claim_due(NOW)
    assert store.mark_failed_attempt(reminder.id, "final") == "failed"
    stored = store.get(reminder.id)
    assert stored.status == "failed"
    assert stored.attempts == 3
    assert store.list_pending() == []
    assert store.claim_due(NOW) == []
    assert store.mark_failed_attempt(reminder.id, "ignored") is None


def test_overdue_reminders_older_than_cutoff_are_missed_not_fired(tmp_path):
    store = make_store(tmp_path)
    now = datetime(2026, 12, 26, 16, 0, tzinfo=timezone.utc)
    old = store.add("too old", now - timedelta(hours=24, seconds=1))
    edge = store.add("exactly 24h", now - timedelta(hours=24))
    recent = store.add("recent", now - timedelta(hours=1))

    missed = store.mark_overdue_missed(now)

    assert missed == 1
    assert store.get(old.id).status == "missed"
    assert "Missed" in store.get(old.id).last_error
    assert store.get(edge.id).status == "pending"
    assert [reminder.id for reminder in store.claim_due(now)] == [edge.id, recent.id]


def test_stale_firing_claims_are_recovered(tmp_path):
    store = make_store(tmp_path)
    reminder = store.add("ping", NOW)
    claim_time = NOW
    store.claim_due(claim_time)

    assert store.recover_stale_claims(claim_time + timedelta(minutes=4)) == 0
    assert store.get(reminder.id).status == "firing"

    recovered_at = claim_time + timedelta(minutes=6)
    assert store.recover_stale_claims(recovered_at) == 1
    stored = store.get(reminder.id)
    assert stored.status == "pending"
    assert stored.claimed_at is None
    assert [item.id for item in store.claim_due(recovered_at)] == [reminder.id]


def test_worker_notifies_due_reminders_once(tmp_path):
    now = datetime(2026, 12, 25, 15, 0, tzinfo=timezone.utc)
    store = make_store(tmp_path, now)
    due = store.add("Stretch", now)
    store.add("Future", now + timedelta(hours=1))
    notifier = RecordingNotifier()
    worker = ReminderWorker(store, notifier, clock=lambda: now)

    assert worker.run_once() == 1
    assert notifier.calls == [(NOTIFICATION_TITLE, "Stretch")]
    assert store.get(due.id).status == "fired"
    assert worker.run_once() == 0
    assert notifier.calls == [(NOTIFICATION_TITLE, "Stretch")]


def test_worker_retries_failed_notifications_and_records_error(tmp_path):
    store = make_store(tmp_path)
    reminder = store.add("Stretch", NOW)
    notifier = RecordingNotifier(fail_times=1)
    worker = ReminderWorker(store, notifier, clock=lambda: NOW)

    assert worker.run_once() == 0
    stored = store.get(reminder.id)
    assert stored.status == "pending"
    assert stored.attempts == 1
    assert "toast unavailable" in stored.last_error

    assert worker.run_once() == 1
    assert store.get(reminder.id).status == "fired"
    assert store.get(reminder.id).attempts == 1
    assert len(notifier.calls) == 2


def test_worker_gives_up_after_max_attempts(tmp_path):
    store = make_store(tmp_path)
    reminder = store.add("Stretch", NOW)
    notifier = RecordingNotifier(fail_times=10)
    worker = ReminderWorker(store, notifier, clock=lambda: NOW)

    for _ in range(3):
        assert worker.run_once() == 0

    stored = store.get(reminder.id)
    assert stored.status == "failed"
    assert stored.attempts == 3
    assert len(notifier.calls) == 3


def test_worker_skips_reminders_older_than_24_hours(tmp_path):
    now = datetime(2026, 12, 27, 15, 0, tzinfo=timezone.utc)
    store = make_store(tmp_path, now)
    old = store.add("Old", now - timedelta(hours=25))
    notifier = RecordingNotifier()
    worker = ReminderWorker(store, notifier, clock=lambda: now)

    assert worker.run_once() == 0
    assert notifier.calls == []
    assert store.get(old.id).status == "missed"


def test_worker_recovers_stale_claim_and_delivers(tmp_path):
    store = make_store(tmp_path, NOW)
    reminder = store.add("Recover me", NOW)
    assert len(store.claim_due(NOW)) == 1
    notifier = RecordingNotifier()
    later = NOW + timedelta(minutes=10)
    worker = ReminderWorker(store, notifier, clock=lambda: later)

    assert worker.run_once() == 1
    assert store.get(reminder.id).status == "fired"
    assert notifier.calls == [(NOTIFICATION_TITLE, "Recover me")]


def test_worker_fires_timezone_aware_ist_reminder_at_utc_due_instant(tmp_path):
    created_at = datetime(2026, 12, 25, 20, 0, tzinfo=timezone.utc)
    due = parse_when("2026-12-26T02:18:59+05:30", now=created_at)
    assert due == datetime(2026, 12, 25, 20, 48, 59, tzinfo=timezone.utc)

    store = make_store(tmp_path, created_at)
    reminder = store.add("Timezone aware ping", due)
    notifier = RecordingNotifier()

    one_second_before = datetime(2026, 12, 26, 2, 18, 58, tzinfo=IST)
    worker_before = ReminderWorker(
        store, notifier, clock=lambda: one_second_before
    )
    assert worker_before.run_once() == 0
    assert notifier.calls == []
    assert store.get(reminder.id).status == "pending"

    at_due_time = datetime(2026, 12, 26, 2, 18, 59, tzinfo=IST)
    worker_due = ReminderWorker(store, notifier, clock=lambda: at_due_time)
    assert worker_due.run_once() == 1
    assert notifier.calls == [(NOTIFICATION_TITLE, "Timezone aware ping")]
    assert store.get(reminder.id).status == "fired"


def test_reminders_persist_across_store_instances(tmp_path):
    store = make_store(tmp_path)
    created = store.add("Persisted", NOW + timedelta(minutes=5))

    reopened = make_store(tmp_path)

    pending = reopened.list_pending()
    assert [(reminder.id, reminder.message) for reminder in pending] == [
        (created.id, "Persisted")
    ]


def test_completion_toggle_persists_and_excludes_from_pending_claims(tmp_path):
    store = make_store(tmp_path)
    reminder = store.add("Finish task", NOW + timedelta(hours=1))

    completed = store.set_completed(reminder.id, True)

    assert completed is not None
    assert completed.completed_at == NOW
    assert store.get(reminder.id).completed_at == NOW
    assert store.list_pending() == []
    assert [item.id for item in store.list_all()] == [reminder.id]
    assert store.cancel(reminder.id) is False
    assert store.claim_due(NOW + timedelta(hours=2)) == []

    reopened = make_store(tmp_path)
    stored = reopened.get(reminder.id)
    assert stored.completed_at == NOW
    toggled = reopened.set_completed(reminder.id)
    assert toggled is not None and toggled.completed_at is None
    assert [item.id for item in reopened.list_pending()] == [reminder.id]
    assert reopened.set_completed(999) is None


def test_completed_overdue_reminder_is_not_marked_missed(tmp_path):
    store = make_store(tmp_path)
    reminder = store.add("Done already", NOW - timedelta(hours=30))
    store.set_completed(reminder.id, True)

    assert store.is_overdue(store.get(reminder.id)) is False
    assert store.mark_overdue_missed(NOW) == 0
    assert store.claim_due(NOW) == []
    stored = store.get(reminder.id)
    assert stored.status == "pending"
    assert stored.completed_at == NOW
