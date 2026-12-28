import pytest

from shrewdy.poller import BackgroundReminderPoller


class RecordingWorker:
    def __init__(self, errors=None):
        self.calls = 0
        self.errors = list(errors or [])

    def run_once(self):
        self.calls += 1
        if self.errors:
            raise self.errors.pop(0)
        return 0


class FakeStopEvent:
    def __init__(self):
        self.flag = False
        self.waits = []

    def is_set(self):
        return self.flag

    def set(self):
        self.flag = True

    def wait(self, timeout):
        self.waits.append(timeout)
        self.flag = True
        return True


class FakeThread:
    def __init__(self, *, target, name, daemon):
        self.target = target
        self.name = name
        self.daemon = daemon
        self.started = False
        self.joined = []

    def start(self):
        self.started = True
        self.target()

    def join(self, timeout=None):
        self.joined.append(timeout)


def test_background_poller_runs_worker_on_daemon_thread_and_stops():
    worker = RecordingWorker()
    threads = []
    events = []

    def make_thread(**kwargs):
        thread = FakeThread(**kwargs)
        threads.append(thread)
        return thread

    def make_event():
        event = FakeStopEvent()
        events.append(event)
        return event

    poller = BackgroundReminderPoller(
        worker,
        poll_seconds=2.5,
        thread_factory=make_thread,
        stop_event_factory=make_event,
    )

    poller.start()

    assert poller.poll_seconds == 2.5
    assert worker.calls == 1
    assert len(threads) == 1
    assert threads[0].started is True
    assert threads[0].daemon is True
    assert threads[0].name == "shrewdy-reminder-poller"
    assert events[0].waits == [2.5]

    with pytest.raises(RuntimeError, match="already running"):
        poller.start()

    poller.stop()
    assert threads[0].joined == [2.0]
    poller.stop()
    assert threads[0].joined == [2.0]


def test_background_poller_reports_errors_and_keeps_polling():
    worker = RecordingWorker(errors=[RuntimeError("db busy")])
    errors = []
    events = []

    def make_event():
        event = FakeStopEvent()
        events.append(event)
        return event

    poller = BackgroundReminderPoller(
        worker,
        poll_seconds=1,
        error_fn=errors.append,
        thread_factory=lambda **kwargs: FakeThread(**kwargs),
        stop_event_factory=make_event,
    )

    poller.start()

    assert worker.calls == 1
    assert errors == ["Reminder check failed: RuntimeError: db busy"]
    assert events[0].waits == [1.0]


@pytest.mark.parametrize("poll_seconds", [0, -1])
def test_background_poller_rejects_non_positive_poll_interval(poll_seconds):
    with pytest.raises(ValueError, match="greater than zero"):
        BackgroundReminderPoller(
            RecordingWorker(),
            poll_seconds=poll_seconds,
            thread_factory=lambda **kwargs: FakeThread(**kwargs),
            stop_event_factory=FakeStopEvent,
        )
