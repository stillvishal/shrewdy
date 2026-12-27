import json
from datetime import datetime, timedelta, timezone

from fastapi.testclient import TestClient

from jarvis.api import server
from jarvis.cli import TurnResult
from jarvis.client import JarvisError
from jarvis.services import JarvisServices
from jarvis.storage import Database


class TrackingLock:
    def __init__(self):
        self.depth = 0

    def __enter__(self):
        self.depth += 1
        return self

    def __exit__(self, exc_type, exc, tb):
        self.depth -= 1


class FakeVoice:
    def __init__(self):
        self.active = False
        self.toggle_calls = 0
        self.stop_calls = 0

    def status(self):
        return {
            "active": self.active,
            "status": "listening" if self.active else "stopped",
            "error": None,
        }

    def toggle(self):
        self.toggle_calls += 1
        self.active = not self.active
        return self.active

    def stop(self):
        self.stop_calls += 1
        self.active = False


class FakeLoop:
    def __init__(self):
        self.starts = 0
        self.stops = 0

    def start_listener(self):
        self.starts += 1

    def stop_listener(self):
        self.stops += 1


def parse_sse(text):
    events = []
    for block in text.strip().split("\n\n"):
        if not block.strip():
            continue
        for line in block.splitlines():
            if line.startswith("data:"):
                events.append(json.loads(line[5:].strip()))
    return events


def test_health_reports_server_status_and_llama_reachability():
    online_app = server.create_app(health_checker=lambda: True)
    offline_app = server.create_app(health_checker=lambda: False)

    with TestClient(online_app) as client:
        response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["llama_reachable"] is True
    assert data["llama_server"] is True
    assert data["llama_status"] == "online"

    with TestClient(offline_app) as client:
        response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["llama_reachable"] is False
    assert data["llama_server"] is False
    assert data["llama_status"] == "offline"


def test_is_llama_reachable_checks_configured_health_endpoint(monkeypatch):
    calls = []

    class FakeResponse:
        status_code = 200

    def fake_get(url, timeout):
        calls.append((url, timeout))
        return FakeResponse()

    monkeypatch.setattr(server.requests, "get", fake_get)

    assert server.is_llama_reachable("http://127.0.0.1:9931") is True
    assert calls == [("http://127.0.0.1:9931/health", 1.0)]

    def failing_get(url, timeout):
        raise OSError("connection refused")

    monkeypatch.setattr(server.requests, "get", failing_get)
    assert server.is_llama_reachable("http://127.0.0.1:9931") is False


def test_static_ui_is_served_from_jarvis_ui():
    app = server.create_app(client=object(), services=object())
    with TestClient(app) as client:
        index = client.get("/")
        styles = client.get("/styles.css")
        script = client.get("/app.js")

    assert index.status_code == 200
    assert "JARVIS" in index.text
    assert "styles.css" in index.text
    assert "app.js" in index.text
    assert styles.status_code == 200
    assert "color-scheme: dark" in styles.text
    assert script.status_code == 200
    assert "/chat/stream" in script.text


def test_chat_stream_emits_tool_token_and_done_events_and_updates_history(
    monkeypatch,
):
    calls = []
    lock = TrackingLock()
    history = []

    def fake_run_turn(
        client,
        shared_history,
        user_message,
        *,
        services=None,
        enable_thinking=False,
        on_token=None,
        on_tool=None,
    ):
        calls.append(
            {
                "client": client,
                "history": list(shared_history),
                "message": user_message,
                "services": services,
                "enable_thinking": enable_thinking,
                "lock_depth": lock.depth,
            }
        )
        if on_tool is not None:
            on_tool("[tool: list_reminders]")
        if on_token is not None:
            on_token("**Hello**")
            on_token(" there")
            on_token(".")
        return TurnResult(reply="Hello there.")

    monkeypatch.setattr(server, "run_turn", fake_run_turn)
    fake_client = object()
    fake_services = object()
    app = server.create_app(
        client=fake_client,
        services=fake_services,
        history=history,
        lock=lock,
    )

    with TestClient(app) as client:
        response = client.post(
            "/chat/stream",
            json={"message": "hi", "think": None},
        )
        second = client.post(
            "/chat/stream",
            json={"message": "hi again", "think": True},
        )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    events = parse_sse(response.text)
    assert events == [
        {"tool": "[tool: list_reminders]"},
        {"token": "Hello"},
        {"token": " there"},
        {"token": "."},
        {"done": True, "reply": "Hello there."},
    ]

    second_events = parse_sse(second.text)
    assert second_events[-1] == {"done": True, "reply": "Hello there."}

    assert len(calls) == 2
    assert calls[0]["client"] is fake_client
    assert calls[0]["services"] is fake_services
    assert calls[0]["message"] == "hi"
    assert calls[0]["enable_thinking"] is False
    assert calls[0]["history"] == []
    assert calls[0]["lock_depth"] == 1
    assert calls[1]["enable_thinking"] is True
    assert calls[1]["history"] == [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "Hello there."},
    ]
    assert history == [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "Hello there."},
        {"role": "user", "content": "hi again"},
        {"role": "assistant", "content": "Hello there."},
    ]


def test_chat_stream_auto_thinking_and_empty_message_validation(monkeypatch):
    calls = []

    def fake_run_turn(
        client,
        shared_history,
        user_message,
        *,
        services=None,
        enable_thinking=False,
        on_token=None,
        on_tool=None,
    ):
        calls.append(enable_thinking)
        return TurnResult(reply="Done.")

    monkeypatch.setattr(server, "run_turn", fake_run_turn)
    app = server.create_app(client=object(), services=object(), history=[])

    with TestClient(app) as client:
        empty = client.post("/chat/stream", json={"message": "   "})
        auto = client.post(
            "/chat/stream",
            json={"message": "explain how attention works", "think": None},
        )

    assert empty.status_code == 400
    assert auto.status_code == 200
    assert calls == [True]
    assert parse_sse(auto.text)[-1] == {"done": True, "reply": "Done."}


def test_chat_stream_reports_model_errors_as_done_event(monkeypatch):
    def failing_run_turn(*args, **kwargs):
        raise JarvisError("server down")

    monkeypatch.setattr(server, "run_turn", failing_run_turn)
    app = server.create_app(client=object(), services=object(), history=[])

    with TestClient(app) as client:
        response = client.post("/chat/stream", json={"message": "hello"})

    assert response.status_code == 200
    assert parse_sse(response.text) == [
        {"done": True, "reply": "", "error": "server down"}
    ]


def test_reminders_endpoint_lists_only_pending_reminders(tmp_path):
    db = Database(tmp_path / "jarvis.db")
    db.initialize()
    services = JarvisServices.from_database(db)
    now = datetime.now(timezone.utc)
    pending = services.reminders.add("Call mom", now + timedelta(hours=1))
    cancelled = services.reminders.add("Cancel me", now + timedelta(hours=2))
    services.reminders.cancel(cancelled.id)

    app = server.create_app(client=object(), services=services)
    with TestClient(app) as client:
        response = client.get("/reminders")

    assert response.status_code == 200
    data = response.json()
    assert len(data["reminders"]) == 1
    reminder = data["reminders"][0]
    assert reminder["id"] == pending.id
    assert reminder["message"] == "Call mom"
    assert reminder["status"] == "pending"
    assert "T" in reminder["due_at"]


def test_voice_status_and_toggle_with_mocked_voice_controller():
    voice = FakeVoice()
    app = server.create_app(client=object(), services=object(), voice=voice)

    with TestClient(app) as client:
        initial = client.get("/voice/status").json()
        first_toggle = client.post("/voice/toggle").json()
        active_status = client.get("/voice/status").json()
        second_toggle = client.post("/voice/toggle").json()

    assert initial["active"] is False
    assert initial["status"] == "stopped"
    assert first_toggle["active"] is True
    assert first_toggle["status"] == "listening"
    assert active_status["active"] is True
    assert second_toggle["active"] is False
    assert voice.toggle_calls == 2


def test_voice_toggle_starts_and_stops_unified_loop_listener_cleanly():
    loop = FakeLoop()
    app = server.create_app(
        client=object(),
        services=object(),
        voice_loop_factory=lambda: loop,
    )

    with TestClient(app) as client:
        started = client.post("/voice/toggle").json()
        assert started["active"] is True
        assert loop.starts == 1
        assert loop.stops == 0
        stopped = client.post("/voice/toggle").json()
        assert stopped["active"] is False
        assert loop.stops == 1
        restarted = client.post("/voice/toggle").json()
        assert restarted["active"] is True
        assert loop.starts == 2

    # Lifespan shutdown stops the listener cleanly.
    assert loop.stops == 2


def test_voice_toggle_reports_start_failure_without_crashing():
    class BrokenLoop:
        def start_listener(self):
            raise RuntimeError("Microphone capture requires sounddevice")

        def stop_listener(self):
            pass

    app = server.create_app(
        client=object(),
        services=object(),
        voice_loop_factory=lambda: BrokenLoop(),
    )

    with TestClient(app) as client:
        response = client.post("/voice/toggle")
        status = client.get("/voice/status")

    assert response.status_code == 200
    data = response.json()
    assert data["active"] is False
    assert data["status"] == "error"
    assert "sounddevice" in data["error"]
    assert status.json()["active"] is False
    assert status.json()["status"] == "error"


def test_voice_toggle_with_explicit_enabled_does_not_toggle_unnecessarily():
    voice = FakeVoice()
    app = server.create_app(client=object(), services=object(), voice=voice)

    with TestClient(app) as client:
        disabled = client.post("/voice/toggle", json={"enabled": False}).json()
        enabled = client.post("/voice/toggle", json={"enabled": True}).json()

    assert disabled["active"] is False
    assert enabled["active"] is True
    assert voice.toggle_calls == 1
