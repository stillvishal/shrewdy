import json
from datetime import datetime, timedelta, timezone

import pytest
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
        self.start_calls = 0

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

    def start(self):
        self.start_calls += 1
        self.active = True
        return True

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
    assert calls == [("http://127.0.0.1:9931/health", 0.5)]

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
        background = client.get("/bg.jpg")

    assert index.status_code == 200
    assert "JARVIS" in index.text
    assert "styles.css" in index.text
    assert "app.js" in index.text
    assert styles.status_code == 200
    assert "color-scheme: dark" in styles.text
    assert "background: url('/bg.jpg') center / cover no-repeat fixed;" in styles.text
    assert "body::before" not in styles.text
    assert "backdrop-filter: blur(8px)" in styles.text
    assert "backdrop-filter: blur(14px)" not in styles.text
    assert "rgba(0, 0, 0, 0.25)" in styles.text
    assert "rgba(255, 255, 255, 0.14)" in styles.text
    assert 'id="composer-avatar"' in index.text
    assert 'class="composer-avatar state-idle"' in index.text
    assert 'class="avatar-thought"' in index.text
    assert index.text.count('class="thought-dot"') == 3
    assert 'class="avatar-hand avatar-hand-left"' in index.text
    assert 'class="avatar-hand avatar-hand-right"' in index.text
    assert "pointer-events: none" in styles.text
    assert "prefers-reduced-motion: reduce" in styles.text
    assert ".composer-avatar.state-typing" in styles.text
    assert ".composer-avatar.state-thinking" in styles.text
    assert ".composer-avatar.state-listening" in styles.text
    assert ".composer-avatar.state-replying" in styles.text
    assert ".message-meta" in styles.text
    assert ".message-metrics" in styles.text
    assert ".thought-badge" in styles.text
    assert 'id="file-input"' in index.text
    assert 'accept="image/*,.pdf,.txt,.md,.py,.json,.csv"' in index.text
    assert 'id="mic-button"' in index.text
    assert script.status_code == 200
    assert "/chat/stream" in script.text
    assert "/chat/upload" in script.text
    assert "/voice/dictate/start" in script.text
    assert "/voice/dictate/stop" in script.text
    assert "/voice/record" not in script.text
    assert "composer-avatar" in script.text
    assert "setMessageThinking" in script.text
    assert "setMessageMetrics" in script.text
    assert "tok/s" in script.text
    assert 'badge.textContent = "Thought"' in script.text
    assert 'event.type === "meta"' in script.text
    assert 'event.type === "metrics"' in script.text
    for state in ("typing", "thinking", "listening", "replying", "idle"):
        assert f'"{state}"' in script.text
    send_section = script.text[
        script.text.index("async function sendMessage") : script.text.index(
            "function setRecordingUi"
        )
    ]
    assert send_section.index("clearPendingFiles();") < send_section.index(
        'fetch("/chat/upload"'
    )
    assert background.status_code == 200
    assert background.headers["content-type"].startswith("image/jpeg")
    assert len(background.content) > 1000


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

    class FakeMetricsClient:
        last_timings = {"predicted_per_second": 38.4, "predicted_n": 112}
        last_usage = {"completion_tokens": 112}

    monkeypatch.setattr(server, "run_turn", fake_run_turn)
    fake_client = FakeMetricsClient()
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
        {"type": "meta", "thinking": False},
        {"tool": "[tool: list_reminders]"},
        {"token": "Hello"},
        {"token": " there"},
        {"token": "."},
        {"type": "metrics", "tok_s": 38.4, "tokens": 112},
        {"done": True, "reply": "Hello there."},
    ]

    second_events = parse_sse(second.text)
    assert second_events[0] == {"type": "meta", "thinking": True}
    assert second_events[-2] == {
        "type": "metrics",
        "tok_s": 38.4,
        "tokens": 112,
    }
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
    auto_events = parse_sse(auto.text)
    assert auto_events[0] == {"type": "meta", "thinking": True}
    metrics_event = auto_events[-2]
    assert metrics_event["type"] == "metrics"
    assert metrics_event["tok_s"] > 0
    assert metrics_event["tokens"] >= 1
    assert auto_events[-1] == {"done": True, "reply": "Done."}


def test_compute_turn_metrics_prefers_llama_server_timings():
    class TimedClient:
        last_timings = {"predicted_per_second": 38.44, "predicted_n": 112}
        last_usage = {"completion_tokens": 999}

    metrics = server._compute_turn_metrics(TimedClient(), "Hi.", 99.0)

    assert metrics == {"tok_s": 38.4, "tokens": 112}


def test_compute_turn_metrics_uses_predicted_n_when_tokens_absent():
    class PartialClient:
        last_timings = {"predicted_per_second": 12.0}
        last_usage = {"completion_tokens": 45}

    metrics = server._compute_turn_metrics(PartialClient(), "Hi.", 99.0)

    assert metrics == {"tok_s": 12.0, "tokens": 45}


def test_compute_turn_metrics_falls_back_to_completion_tokens_per_elapsed():
    class UsageOnlyClient:
        last_timings = None
        last_usage = {"completion_tokens": 20}

    metrics = server._compute_turn_metrics(UsageOnlyClient(), "ignored", 2.0)

    assert metrics == {"tok_s": 10.0, "tokens": 20}


def test_compute_turn_metrics_estimates_tokens_without_timings_or_usage():
    metrics = server._compute_turn_metrics(object(), "abcd" * 10, 2.0)

    assert metrics == {"tok_s": 5.0, "tokens": 10}


def test_chat_stream_reports_model_errors_as_done_event(monkeypatch):
    def failing_run_turn(*args, **kwargs):
        raise JarvisError("server down")

    monkeypatch.setattr(server, "run_turn", failing_run_turn)
    app = server.create_app(client=object(), services=object(), history=[])

    with TestClient(app) as client:
        response = client.post("/chat/stream", json={"message": "hello"})

    assert response.status_code == 200
    assert parse_sse(response.text) == [
        {"type": "meta", "thinking": False},
        {"done": True, "reply": "", "error": "server down"},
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


class FakeDictationCapture:
    def __init__(self, chunks):
        self.chunks = [list(chunk) for chunk in chunks]
        self.opened = 0
        self.closed = 0

    def open(self):
        self.opened += 1
        return self

    def read_chunk(self):
        if self.chunks:
            return self.chunks.pop(0)
        raise RuntimeError("deterministic end of fake capture")

    def close(self):
        self.closed += 1


class FakeTranscriber:
    def __init__(self, model_size="base.en", *, text="draft message"):
        self.model_size = model_size
        self.text = text
        self.calls = []

    def transcribe(self, pcm, *, sample_rate=16000):
        self.calls.append((list(pcm), sample_rate))
        return self.text


class FakeImmediateThread:
    def __init__(self, target):
        self._target = target
        self.started = False
        self.joined = False

    def start(self):
        self.started = True
        self._target()

    def join(self, timeout=None):
        self.joined = True


def immediate_thread_factory(*, target, daemon=True, name=None):
    return FakeImmediateThread(target)


def test_voice_dictate_start_and_stop_transcribe_without_running_turn(monkeypatch):
    capture = FakeDictationCapture([[101, 202], [303]])
    transcriber = FakeTranscriber()
    lock = TrackingLock()
    history = []
    turn_calls = []

    def fail_run_turn(*args, **kwargs):
        turn_calls.append((args, kwargs))
        raise AssertionError("dictation stop must not run a chat turn")

    monkeypatch.setattr(server, "AudioCapture", lambda: capture)
    monkeypatch.setattr(server, "WhisperTranscriber", lambda model: transcriber)
    monkeypatch.setattr(server, "run_turn", fail_run_turn)

    voice = FakeVoice()
    voice.active = True
    app = server.create_app(
        client=object(),
        services=object(),
        history=history,
        lock=lock,
        voice=voice,
        dictation_thread_factory=immediate_thread_factory,
    )

    with TestClient(app) as client:
        started = client.post("/voice/dictate/start")
        started_again = client.post("/voice/dictate/start")
        stopped = client.post("/voice/dictate/stop")
        assert started.status_code == 200
        assert started.json() == {"recording": True}
        assert started_again.status_code == 200
        assert started_again.json() == {"recording": True}
        assert voice.stop_calls == 1
        assert voice.start_calls == 1
        assert voice.active is True
        assert stopped.status_code == 200
        assert stopped.json() == {"transcript": "draft message"}

    assert capture.opened == 1
    assert capture.closed == 1
    assert transcriber.calls == [([101, 202, 303], server.SAMPLE_RATE)]
    assert turn_calls == []
    assert history == []
    assert lock.depth == 0


def test_voice_dictate_stop_returns_empty_transcript_without_speech(monkeypatch):
    capture = FakeDictationCapture([[0, 0]])
    transcriber = FakeTranscriber(text="")

    monkeypatch.setattr(server, "AudioCapture", lambda: capture)
    monkeypatch.setattr(server, "WhisperTranscriber", lambda model: transcriber)

    app = server.create_app(
        client=object(),
        services=object(),
        history=[],
        dictation_thread_factory=immediate_thread_factory,
    )

    with TestClient(app) as client:
        assert client.post("/voice/dictate/start").json() == {"recording": True}
        stopped = client.post("/voice/dictate/stop")

    assert stopped.status_code == 200
    assert stopped.json() == {"transcript": ""}
    assert transcriber.calls == [([0, 0], server.SAMPLE_RATE)]
    assert capture.closed == 1


def test_voice_dictate_stop_without_start_is_rejected():
    app = server.create_app(client=object(), services=object(), history=[])

    with TestClient(app) as client:
        response = client.post("/voice/dictate/stop")

    assert response.status_code == 400
    assert "not currently recording" in response.json()["detail"]


def test_chat_upload_attaches_text_pdf_and_ocr_image_context(tmp_path, monkeypatch):
    lock = TrackingLock()
    history = []
    calls = []
    pdf_paths = []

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
                "message": user_message,
                "lock_depth": lock.depth,
                "history": list(shared_history),
            }
        )
        return TurnResult(reply="Summary ready.")

    class FakeReader:
        def readtext(self, path, detail=0):
            assert detail == 0
            assert tmp_path.joinpath("uploads").exists()
            return ["Visible", "OCR", "text"]

    def fake_extract_pdf(path):
        pdf_paths.append(path)
        return "PDF secret body"

    monkeypatch.setattr(server, "run_turn", fake_run_turn)
    monkeypatch.setattr(server, "_extract_pdf_text", fake_extract_pdf)
    monkeypatch.setattr(server, "_get_ocr_reader", lambda: FakeReader())

    app = server.create_app(
        client=object(),
        services=object(),
        history=history,
        lock=lock,
        upload_dir=tmp_path / "uploads",
    )

    with TestClient(app) as client:
        response = client.post(
            "/chat/upload",
            data={"message": "Summarize these files"},
            files=[
                ("files", ("notes.txt", b"Meeting at 5 PM", "text/plain")),
                ("files", ("report.pdf", b"%PDF-1.4 fake", "application/pdf")),
                (
                    "files",
                    ("../evil photo.png", b"\x89PNG fake image", "image/png"),
                ),
            ],
        )

    assert response.status_code == 200
    data = response.json()
    assert data["reply"] == "Summary ready."
    assert data["meta"] == {"thinking": False}
    assert data["metrics"]["tok_s"] > 0
    assert data["metrics"]["tokens"] >= 1
    saved_names = sorted(item["filename"] for item in data["attachments"])
    assert saved_names == ["../evil photo.png", "notes.txt", "report.pdf"]

    uploads = tmp_path / "uploads"
    saved_files = sorted(path.name for path in uploads.iterdir())
    assert saved_files == ["evil_photo.png", "notes.txt", "report.pdf"]
    assert pdf_paths and pdf_paths[0].name == "report.pdf"

    assert len(calls) == 1
    assert calls[0]["lock_depth"] == 1
    turn_message = calls[0]["message"]
    assert "Summarize these files" in turn_message
    assert "Meeting at 5 PM" in turn_message
    assert "PDF secret body" in turn_message
    assert "Visible OCR text" in turn_message
    assert "evil photo.png" in turn_message
    assert history == [
        {
            "role": "user",
            "content": "Summarize these files\n[Attached: notes.txt, report.pdf, ../evil photo.png]",
        },
        {"role": "assistant", "content": "Summary ready."},
    ]


def test_chat_upload_returns_meta_and_timings_metrics(tmp_path, monkeypatch):
    class TimedClient:
        last_timings = {"predicted_per_second": 42.0, "predicted_n": 64}
        last_usage = {"completion_tokens": 64}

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
        return TurnResult(reply="Explained.")

    monkeypatch.setattr(server, "run_turn", fake_run_turn)
    app = server.create_app(
        client=TimedClient(),
        services=object(),
        history=[],
        upload_dir=tmp_path / "uploads",
    )

    with TestClient(app) as client:
        response = client.post(
            "/chat/upload",
            data={"message": "explain how attention works"},
            files=[("files", ("notes.txt", b"context", "text/plain"))],
        )

    assert response.status_code == 200
    data = response.json()
    assert data["meta"] == {"thinking": True}
    assert data["metrics"] == {"tok_s": 42.0, "tokens": 64}


def test_ocr_reader_does_not_download_missing_models(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "_OCR_READER", None)
    monkeypatch.setenv("EASYOCR_MODULE_PATH", str(tmp_path))
    monkeypatch.delenv("MODULE_PATH", raising=False)
    monkeypatch.delenv("JARVIS_DISABLE_OCR", raising=False)

    with pytest.raises(RuntimeError) as excinfo:
        server._get_ocr_reader()

    assert "skipping OCR instead of downloading models" in str(excinfo.value)


def test_ocr_reader_can_be_disabled_by_environment(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "_OCR_READER", None)
    monkeypatch.setenv("EASYOCR_MODULE_PATH", str(tmp_path))
    monkeypatch.setenv("JARVIS_DISABLE_OCR", "1")

    with pytest.raises(RuntimeError) as excinfo:
        server._get_ocr_reader()

    assert "OCR is disabled" in str(excinfo.value)


def test_chat_upload_image_without_easyocr_gracefully_notes_saved_path(
    tmp_path, monkeypatch
):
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
        calls.append(user_message)
        return TurnResult(reply="Image noted.")

    def missing_ocr():
        raise ImportError("No module named 'easyocr'")

    monkeypatch.setattr(server, "run_turn", fake_run_turn)
    monkeypatch.setattr(server, "_get_ocr_reader", missing_ocr)

    upload_dir = tmp_path / "uploads"
    app = server.create_app(
        client=object(),
        services=object(),
        history=[],
        upload_dir=upload_dir,
    )

    with TestClient(app) as client:
        response = client.post(
            "/chat/upload",
            files=[("files", ("scan.png", b"fake-png-bytes", "image/png"))],
        )

    assert response.status_code == 200
    assert response.json()["reply"] == "Image noted."
    assert len(calls) == 1
    saved_path = str(upload_dir / "scan.png")
    assert saved_path in calls[0]
    assert "OCR is unavailable" in calls[0]
    assert "No module named 'easyocr'" in calls[0]


def test_chat_upload_requires_message_or_file(tmp_path):
    app = server.create_app(
        client=object(),
        services=object(),
        history=[],
        upload_dir=tmp_path / "uploads",
    )

    with TestClient(app) as client:
        response = client.post("/chat/upload", data={"message": "   "})

    assert response.status_code == 400
    assert "at least one file" in response.json()["detail"]
