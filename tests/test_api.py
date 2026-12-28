import json
from collections import deque
from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient

from shrewdy.api import server
from shrewdy.cli import TurnResult
from shrewdy.client import ShrewdyError
from shrewdy.services import ShrewdyServices
from shrewdy.storage import Database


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


def test_static_ui_is_served_from_shrewdy_ui():
    app = server.create_app(client=object(), services=object())
    with TestClient(app) as client:
        index = client.get("/")
        styles = client.get("/styles.css")
        script = client.get("/app.js")
        background = client.get("/bg.jpg")

    assert index.status_code == 200
    assert "SHREWDY" in index.text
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


def test_ui_tool_events_render_in_order_and_refresh_reminders():
    app = server.create_app(client=object(), services=object())
    with TestClient(app) as client:
        script = client.get("/app.js").text

    assert "const REMINDER_MUTATING_TOOLS = new Set([" in script
    for tool_name in (
        "set_reminder",
        "cancel_reminder",
        "delete_reminder",
        "complete_reminder",
        "update_reminder",
        "edit_reminder",
    ):
        assert f'"{tool_name}"' in script
    assert "message.toolLogs.push(toolText);" in script
    assert "logs.appendChild(chip);" in script
    assert "const toolEvents = Array.isArray(data.tools) ? data.tools : [];" in script
    assert "handleToolEvent(toolText);" in script
    assert "handleToolEvent(event.tool);" in script
    assert "if (toolRequiresReminderRefresh(toolText)) {" in script
    assert "remindersChanged = true;" in script
    assert script.count("fetchReminders();") >= 4
    # Tool events from a streamed turn must be collected before the final reply
    # handler can overwrite message content.
    assert script.index("handleToolEvent(event.tool);") < script.index(
        "if (event.done) {"
    )


def test_ui_think_button_supports_auto_on_and_off_states():
    app = server.create_app(client=object(), services=object())
    with TestClient(app) as client:
        index = client.get("/").text
        script = client.get("/app.js").text
        styles = client.get("/styles.css").text

    assert 'const THINK_MODES = ["auto", "on", "off"];' in script
    assert 'let thinkMode = "auto";' in script
    for label in ("Auto", "Think: ON", "Think: OFF"):
        assert f'label: "{label}"' in script
    assert 'dataset.mode = thinkMode;' in script
    assert 'setThinkMode(THINK_MODES[(index + 1) % THINK_MODES.length]);' in script
    assert 'function thinkPayloadForMode(mode)' in script
    assert 'think: thinkPayload,' in script
    assert 'form.append("think", thinkModeForTurn);' in script
    assert 'if (thinkModeForTurn !== "auto") {' in script
    assert 'setThinkMode("auto");' in script
    send_section = script[
        script.index("async function sendMessage") : script.index(
            "function setRecordingUi"
        )
    ]
    assert send_section.index("thinkPayloadForMode(thinkModeForTurn)") < (
        send_section.index('form.append("think", thinkModeForTurn);')
    )

    assert 'class="think-chip mode-auto"' in index
    assert 'data-mode="auto"' in index
    assert ">\n                Auto\n              </button>" in index
    assert ".think-chip.mode-auto" in styles
    assert ".think-chip.mode-on" in styles
    assert ".think-chip.mode-off" in styles


def test_ui_timing_breakdown_dropdown_renders_collapsed_with_llama_timings():
    app = server.create_app(client=object(), services=object())
    with TestClient(app) as client:
        script = client.get("/app.js").text
        styles = client.get("/styles.css").text

    assert "function setMessageTimingBreakdown(message, timings)" in script
    assert 'details.className = "message-timings";' in script
    assert "details.open = false;" in script
    assert 'summary.textContent = "Timings";' in script
    assert 'breakdown.className = "timing-breakdown";' in script
    assert '"Prompt eval"' in script
    assert '"Output eval"' in script
    assert '"Total turn"' in script
    for key in (
        "prompt_n",
        "prompt_ms",
        "prompt_per_second",
        "predicted_n",
        "predicted_ms",
        "predicted_per_second",
    ):
        assert f'"{key}"' in script
    assert "timings.total_seconds" in script
    assert "if (metrics.timings && typeof metrics.timings === \"object\")" in script
    assert "setMessageTimingBreakdown(message, metrics.timings);" in script
    assert ".message-timings" in styles
    assert ".message-timings summary" in styles
    assert ".timing-breakdown" in styles
    assert ".timing-row" in styles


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
        last_timings = {
            "prompt_n": 64,
            "prompt_ms": 80.0,
            "prompt_per_second": 800.0,
            "predicted_n": 112,
            "predicted_ms": 2916.7,
            "predicted_per_second": 38.4,
        }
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
    assert events[:5] == [
        {"type": "meta", "thinking": False},
        {"tool": "[tool: list_reminders]"},
        {"token": "Hello"},
        {"token": " there"},
        {"token": "."},
    ]
    metrics_event = events[-2]
    assert metrics_event["type"] == "metrics"
    assert metrics_event["tok_s"] == 38.4
    assert metrics_event["tokens"] == 112
    assert metrics_event["timings"] == {
        "prompt_n": 64,
        "prompt_ms": 80.0,
        "prompt_per_second": 800.0,
        "predicted_n": 112,
        "predicted_ms": 2916.7,
        "predicted_per_second": 38.4,
        "total_seconds": metrics_event["timings"]["total_seconds"],
    }
    assert metrics_event["timings"]["total_seconds"] >= 0
    assert events[-1] == {"done": True, "reply": "Hello there."}

    second_events = parse_sse(second.text)
    assert second_events[0] == {"type": "meta", "thinking": True}
    second_metrics = second_events[-2]
    assert second_metrics["type"] == "metrics"
    assert second_metrics["tok_s"] == 38.4
    assert second_metrics["tokens"] == 112
    assert second_metrics["timings"]["prompt_n"] == 64
    assert second_metrics["timings"]["prompt_per_second"] == 800.0
    assert second_metrics["timings"]["predicted_n"] == 112
    assert second_metrics["timings"]["predicted_ms"] == 2916.7
    assert second_metrics["timings"]["predicted_per_second"] == 38.4
    assert second_metrics["timings"]["total_seconds"] >= 0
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


class SequencedChatClient:
    def __init__(self, replies):
        self.replies = deque(replies)
        self.calls = []
        self.last_timings = None
        self.last_usage = None

    def complete(
        self,
        messages,
        *,
        tools=None,
        temperature=0.7,
        enable_thinking=False,
    ):
        self.calls.append(
            {
                "messages": [dict(message) for message in messages],
                "tools": tools,
                "temperature": temperature,
                "enable_thinking": enable_thinking,
            }
        )
        return self.replies.popleft()


def _assistant_tool_message(name, arguments, call_id):
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": call_id,
                "type": "function",
                "function": {
                    "name": name,
                    "arguments": json.dumps(arguments),
                },
            }
        ],
    }


def test_chat_stream_chains_tools_and_reloads_saved_facts_each_new_chat(tmp_path):
    db = Database(tmp_path / "shrewdy.db")
    db.initialize()
    fixed = datetime(2026, 12, 25, 15, 0, tzinfo=timezone.utc)
    services = ShrewdyServices.from_database(db, clock=lambda: fixed)
    chat_client = SequencedChatClient(
        [
            _assistant_tool_message(
                "remember_fact",
                {"key": "Favorite Color", "value": "blue"},
                "remember_1",
            ),
            _assistant_tool_message(
                "set_reminder",
                {"message": "stretch", "when": "+1h"},
                "remind_1",
            ),
            {"role": "assistant", "content": "Saved and reminder set, sir."},
            {"role": "assistant", "content": "Your favorite color is blue, sir."},
        ]
    )
    app = server.create_app(
        client=chat_client,
        services=services,
        history=[],
        lock=TrackingLock(),
    )

    with TestClient(app) as http:
        first = http.post(
            "/chat/stream",
            json={
                "message": (
                    "Remember that my favorite color is blue and remind me to "
                    "stretch in an hour"
                ),
                "think": False,
            },
        )
        second = http.post(
            "/chat/stream",
            json={"message": "What is my favorite color?", "think": False},
        )

    assert first.status_code == 200
    first_events = parse_sse(first.text)
    assert [
        event["tool"] for event in first_events if "tool" in event
    ] == ["[tool: remember_fact]", "[tool: set_reminder]"]
    assert first_events[-1] == {
        "done": True,
        "reply": "Saved and reminder set, sir.",
    }

    assert second.status_code == 200
    assert parse_sse(second.text)[-1] == {
        "done": True,
        "reply": "Your favorite color is blue, sir.",
    }

    facts = services.facts.all()
    assert [(fact.key, fact.value) for fact in facts] == [
        ("favorite color", "blue")
    ]
    pending = services.reminders.list_pending()
    assert [reminder.message for reminder in pending] == ["stretch"]

    # First turn used the real bounded multi-step loop: remember -> reminder -> reply.
    assert len(chat_client.calls) == 4
    first_turn_system = chat_client.calls[0]["messages"][0]["content"]
    assert "- favorite color: blue" not in first_turn_system
    second_turn_system = chat_client.calls[3]["messages"][0]["content"]
    assert "- favorite color: blue" in second_turn_system
    assert all(
        call["temperature"] == pytest.approx(0.15)
        and call["tools"] is not None
        for call in chat_client.calls[:3]
    )
    remember_result = chat_client.calls[1]["messages"][-1]
    assert remember_result["role"] == "tool"
    assert remember_result["tool_call_id"] == "remember_1"
    assert json.loads(remember_result["content"]) == {
        "status": "remembered",
        "key": "favorite color",
        "value": "blue",
    }


def test_chat_stream_bare_ampm_followup_executes_set_reminder(tmp_path):
    db = Database(tmp_path / "shrewdy.db")
    db.initialize()
    fixed = datetime(2026, 12, 28, 0, 0, tzinfo=timezone.utc)
    services = ShrewdyServices.from_database(db, clock=lambda: fixed)
    chat_client = SequencedChatClient(
        [
            _assistant_tool_message(
                "set_reminder",
                {"message": "for a present", "when": "12 30"},
                "remind_clarify",
            ),
            {
                "role": "assistant",
                "content": "Should that be 12:30 AM or 12:30 PM?",
            },
        ]
    )
    app = server.create_app(
        client=chat_client,
        services=services,
        history=[],
        lock=TrackingLock(),
    )

    with TestClient(app) as http:
        first = http.post(
            "/chat/stream",
            json={"message": "its about for a present", "think": False},
        )
        second = http.post(
            "/chat/stream",
            json={"message": "AM", "think": False},
        )
        reminders = http.get("/reminders")

    assert first.status_code == 200
    first_events = parse_sse(first.text)
    assert [event for event in first_events if "tool" in event] == [
        {"tool": "[tool: set_reminder]"}
    ]
    assert first_events[-1] == {
        "done": True,
        "reply": "Should that be 12:30 AM or 12:30 PM?",
    }

    assert second.status_code == 200
    second_events = parse_sse(second.text)
    assert [event for event in second_events if "tool" in event] == [
        {"tool": "[tool: set_reminder]"}
    ]
    assert "Reminder set for" in second_events[-1]["reply"]
    assert second_events[-1]["reply"].endswith("for a present.")
    # The deterministic follow-up saved the reminder without another model call.
    assert len(chat_client.calls) == 2

    pending = services.reminders.list_pending()
    assert len(pending) == 1
    assert pending[0].message == "for a present"
    assert services.reminders.format_local(pending[0].due_at) == (
        "2026-12-28T00:30:00+00:00"
    )
    assert reminders.status_code == 200
    assert [item["message"] for item in reminders.json()["reminders"]] == [
        "for a present"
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


@pytest.mark.parametrize(
    ("message", "think", "expected"),
    [
        ("hello", None, False),
        ("explain how attention works", None, True),
        ("hello", True, True),
        ("explain how attention works", False, False),
    ],
)
def test_chat_stream_think_modes_reach_model_call(message, think, expected):
    chat_client = SequencedChatClient([{"role": "assistant", "content": "Ok."}])
    app = server.create_app(client=chat_client, services=object(), history=[])

    with TestClient(app) as http:
        response = http.post(
            "/chat/stream",
            json={"message": message, "think": think},
        )

    assert response.status_code == 200
    events = parse_sse(response.text)
    assert events[0] == {"type": "meta", "thinking": expected}
    assert events[-1] == {"done": True, "reply": "Ok."}
    assert chat_client.calls[-1]["enable_thinking"] is expected


def test_chat_stream_accepts_think_mode_strings():
    chat_client = SequencedChatClient(
        [
            {"role": "assistant", "content": "First."},
            {"role": "assistant", "content": "Second."},
            {"role": "assistant", "content": "Third."},
        ]
    )
    app = server.create_app(client=chat_client, services=object(), history=[])

    with TestClient(app) as http:
        responses = [
            http.post(
                "/chat/stream", json={"message": "hello", "think": mode}
            )
            for mode in ("auto", "on", "off")
        ]

    assert [response.status_code for response in responses] == [200, 200, 200]
    assert [call["enable_thinking"] for call in chat_client.calls] == [
        False,
        True,
        False,
    ]
    assert [
        parse_sse(response.text)[0]["thinking"] for response in responses
    ] == [False, True, False]


@pytest.mark.parametrize(
    ("message", "think", "expected"),
    [
        ("hello", None, False),
        ("explain how attention works", "auto", True),
        ("hello", "on", True),
        ("explain how attention works", "off", False),
    ],
)
def test_chat_upload_think_modes_reach_model_call(
    tmp_path, message, think, expected
):
    chat_client = SequencedChatClient([{"role": "assistant", "content": "Ok."}])
    app = server.create_app(
        client=chat_client,
        services=object(),
        history=[],
        upload_dir=tmp_path / "uploads",
    )
    form = {"message": message}
    if think is not None:
        form["think"] = think

    with TestClient(app) as http:
        response = http.post("/chat/upload", data=form)

    assert response.status_code == 200
    data = response.json()
    assert data["reply"] == "Ok."
    assert data["tools"] == []
    assert data["meta"] == {"thinking": expected}
    assert chat_client.calls[-1]["enable_thinking"] is expected


def test_chat_upload_rejects_invalid_think_mode(tmp_path):
    chat_client = SequencedChatClient([{"role": "assistant", "content": "Ok."}])
    app = server.create_app(
        client=chat_client,
        services=object(),
        history=[],
        upload_dir=tmp_path / "uploads",
    )

    with TestClient(app) as http:
        response = http.post(
            "/chat/upload", data={"message": "hello", "think": "sometimes"}
        )

    assert response.status_code == 422
    assert "auto" in response.json()["detail"]
    assert chat_client.calls == []


def test_compute_turn_metrics_prefers_llama_server_timings():
    class TimedClient:
        last_timings = {
            "prompt_n": 32,
            "prompt_ms": 40.5,
            "prompt_per_second": 790.12,
            "predicted_n": 112,
            "predicted_ms": 2916.0,
            "predicted_per_second": 38.44,
        }
        last_usage = {"completion_tokens": 999}

    metrics = server._compute_turn_metrics(TimedClient(), "Hi.", 4.25)

    assert metrics == {
        "tok_s": 38.4,
        "tokens": 112,
        "timings": {
            "prompt_n": 32,
            "prompt_ms": 40.5,
            "prompt_per_second": 790.12,
            "predicted_n": 112,
            "predicted_ms": 2916.0,
            "predicted_per_second": 38.44,
            "total_seconds": 4.25,
        },
    }


def test_compute_turn_metrics_uses_predicted_n_when_tokens_absent():
    class PartialClient:
        last_timings = {"predicted_per_second": 12.0}
        last_usage = {"completion_tokens": 45}

    metrics = server._compute_turn_metrics(PartialClient(), "Hi.", 99.0)

    assert metrics == {
        "tok_s": 12.0,
        "tokens": 45,
        "timings": {
            "predicted_per_second": 12.0,
            "total_seconds": 99.0,
        },
    }


def test_compute_turn_metrics_falls_back_to_completion_tokens_per_elapsed():
    class UsageOnlyClient:
        last_timings = None
        last_usage = {"completion_tokens": 20}

    metrics = server._compute_turn_metrics(UsageOnlyClient(), "ignored", 2.0)

    assert metrics == {
        "tok_s": 10.0,
        "tokens": 20,
        "timings": {"total_seconds": 2.0},
    }


def test_compute_turn_metrics_estimates_tokens_without_timings_or_usage():
    metrics = server._compute_turn_metrics(object(), "abcd" * 10, 2.0)

    assert metrics == {
        "tok_s": 5.0,
        "tokens": 10,
        "timings": {"total_seconds": 2.0},
    }


def test_chat_stream_reports_model_errors_as_done_event(monkeypatch):
    def failing_run_turn(*args, **kwargs):
        raise ShrewdyError("server down")

    monkeypatch.setattr(server, "run_turn", failing_run_turn)
    app = server.create_app(client=object(), services=object(), history=[])

    with TestClient(app) as client:
        response = client.post("/chat/stream", json={"message": "hello"})

    assert response.status_code == 200
    assert parse_sse(response.text) == [
        {"type": "meta", "thinking": False},
        {"done": True, "reply": "", "error": "server down"},
    ]


def test_reminders_endpoint_excludes_cancelled_reminders(tmp_path):
    db = Database(tmp_path / "shrewdy.db")
    db.initialize()
    services = ShrewdyServices.from_database(db)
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


def test_reminders_endpoint_surfaces_overdue_and_completion_toggle_persists(
    tmp_path,
):
    db = Database(tmp_path / "shrewdy.db")
    db.initialize()
    now = datetime(2026, 12, 28, 12, 0, tzinfo=timezone.utc)
    services = ShrewdyServices.from_database(db, clock=lambda: now)
    fired = services.reminders.add("Already notified", now - timedelta(minutes=5))
    for claimed in services.reminders.claim_due(now):
        services.reminders.mark_fired(claimed.id, now)
    future = services.reminders.add("Call mom", now + timedelta(hours=1))
    recent_overdue = services.reminders.add(
        "Do the DSA question",
        datetime(2026, 12, 27, 14, 0, tzinfo=timezone.utc),
    )
    old_overdue = services.reminders.add("Old task", now - timedelta(hours=25))

    app = server.create_app(client=object(), services=services)
    with TestClient(app) as client:
        response = client.get("/reminders")
        assert response.status_code == 200
        by_id = {item["id"]: item for item in response.json()["reminders"]}

        assert by_id[future.id]["status"] == "pending"
        assert by_id[future.id]["completed"] is False
        assert by_id[future.id]["overdue"] is False

        assert by_id[recent_overdue.id]["status"] == "overdue"
        assert by_id[recent_overdue.id]["db_status"] == "pending"
        assert by_id[recent_overdue.id]["overdue"] is True

        assert by_id[old_overdue.id]["status"] == "overdue"
        assert by_id[old_overdue.id]["db_status"] == "missed"
        assert by_id[old_overdue.id]["overdue"] is True
        assert services.reminders.get(old_overdue.id).status == "missed"

        assert by_id[fired.id]["status"] == "overdue"
        assert by_id[fired.id]["db_status"] == "fired"
        assert services.reminders.get(fired.id).status == "fired"

        completed_response = client.post(
            f"/reminders/{recent_overdue.id}/complete",
            json={"completed": True},
        )
        assert completed_response.status_code == 200
        completed_payload = completed_response.json()["reminder"]
        assert completed_payload["id"] == recent_overdue.id
        assert completed_payload["completed"] is True
        assert completed_payload["status"] == "completed"
        assert completed_payload["overdue"] is False

        listed = client.get("/reminders").json()["reminders"]
        listed_by_id = {item["id"]: item for item in listed}
        assert listed_by_id[recent_overdue.id]["completed"] is True
        assert listed_by_id[recent_overdue.id]["status"] == "completed"

        toggled_off = client.post(
            f"/reminders/{recent_overdue.id}/complete"
        )
        assert toggled_off.status_code == 200
        assert toggled_off.json()["reminder"]["completed"] is False
        assert toggled_off.json()["reminder"]["status"] == "overdue"

        re_completed = client.post(
            f"/reminders/{recent_overdue.id}/complete",
            json={"completed": True},
        )
        assert re_completed.status_code == 200
        assert re_completed.json()["reminder"]["completed"] is True

        missing = client.post("/reminders/9999/complete", json={"completed": True})
        assert missing.status_code == 404

    assert services.reminders.get(recent_overdue.id).completed_at is not None
    with db.connection() as connection:
        row = connection.execute(
            "SELECT completed_at FROM reminders WHERE id = ?",
            (recent_overdue.id,),
        ).fetchone()
    assert row["completed_at"] is not None


def test_ui_reminders_drawer_renders_checkboxes_status_dots_and_completion(
):
    app = server.create_app(client=object(), services=object())
    with TestClient(app) as client:
        index = client.get("/").text
        script = client.get("/app.js").text
        styles = client.get("/styles.css").text

    assert "Pending, overdue, and completed" in index
    assert "function reminderStateFor(reminder, completedOverride)" in script
    assert "function applyReminderCardState(card, state)" in script
    assert "async function toggleReminderCompleted(reminder, checkbox)" in script
    assert "reminder-checkbox" in script
    assert "reminder-status-dot" in script
    assert "/reminders/${encodeURIComponent(reminder.id)}/complete" in script
    assert 'checkbox.checked = state === "completed";' in script
    assert 'completed ? "completed" : reminderStateFor(reminder, false)' in script
    assert 'card.className = `reminder-card ${state}`;' in script
    assert 'dot.className = `reminder-status-dot ${state}`;' in script
    assert "text-decoration: line-through;" in styles
    assert ".reminder-status-dot.pending" in styles
    assert ".reminder-status-dot.overdue" in styles
    assert ".reminder-status-dot.completed" in styles
    assert "#34d399" in styles
    assert "#f87171" in styles
    assert "#9ca3af" in styles
    assert ".reminder-card.completed .reminder-message" in styles


def test_create_app_lifespan_starts_and_stops_optional_reminder_poller(tmp_path):
    db = Database(tmp_path / "shrewdy.db")
    db.initialize()
    services = ShrewdyServices.from_database(db)
    events = []

    class FakePoller:
        def __init__(self, store):
            events.append(("created", store))

        def start(self):
            events.append(("start",))

        def stop(self):
            events.append(("stop",))

    app = server.create_app(
        client=object(),
        services=services,
        enable_reminder_poller=True,
        reminder_poller_factory=FakePoller,
    )

    with TestClient(app):
        pass

    assert events == [
        ("created", services.reminders),
        ("start",),
        ("stop",),
    ]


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


def test_chat_upload_preserves_chained_tool_events_and_updates_reminders(tmp_path):
    db = Database(tmp_path / "shrewdy.db")
    db.initialize()
    fixed = datetime(2026, 12, 25, 15, 0, tzinfo=timezone.utc)
    services = ShrewdyServices.from_database(db, clock=lambda: fixed)
    chat_client = SequencedChatClient(
        [
            _assistant_tool_message(
                "remember_fact",
                {"key": "Favorite Color", "value": "blue"},
                "remember_1",
            ),
            _assistant_tool_message(
                "set_reminder",
                {"message": "stretch", "when": "+1h"},
                "remind_1",
            ),
            {"role": "assistant", "content": "Noted and scheduled, sir."},
        ]
    )
    app = server.create_app(
        client=chat_client,
        services=services,
        history=[],
        lock=TrackingLock(),
        upload_dir=tmp_path / "uploads",
    )

    with TestClient(app) as http:
        response = http.post(
            "/chat/upload",
            data={"message": "Remember my favorite color and remind me to stretch"},
            files=[("files", ("notes.txt", b"stretch at 4pm", "text/plain"))],
        )
        reminders = http.get("/reminders")

    assert response.status_code == 200
    data = response.json()
    assert data["reply"] == "Noted and scheduled, sir."
    assert data["tools"] == ["[tool: remember_fact]", "[tool: set_reminder]"]
    assert reminders.status_code == 200
    pending = reminders.json()["reminders"]
    assert [reminder["message"] for reminder in pending] == ["stretch"]
    assert [(fact.key, fact.value) for fact in services.facts.all()] == [
        ("favorite color", "blue")
    ]


def test_chat_upload_returns_meta_and_timings_metrics(tmp_path, monkeypatch):
    class TimedClient:
        last_timings = {
            "prompt_n": 96,
            "prompt_ms": 150.0,
            "prompt_per_second": 640.0,
            "predicted_n": 64,
            "predicted_ms": 1523.8,
            "predicted_per_second": 42.0,
        }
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
    metrics = data["metrics"]
    assert metrics["tok_s"] == 42.0
    assert metrics["tokens"] == 64
    timings = metrics["timings"]
    assert timings["prompt_n"] == 96
    assert timings["prompt_ms"] == 150.0
    assert timings["prompt_per_second"] == 640.0
    assert timings["predicted_n"] == 64
    assert timings["predicted_ms"] == 1523.8
    assert timings["predicted_per_second"] == 42.0
    assert timings["total_seconds"] >= 0


def test_ocr_reader_does_not_download_missing_models(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "_OCR_READER", None)
    monkeypatch.setenv("EASYOCR_MODULE_PATH", str(tmp_path))
    monkeypatch.delenv("MODULE_PATH", raising=False)
    monkeypatch.delenv("SHREWDY_DISABLE_OCR", raising=False)

    with pytest.raises(RuntimeError) as excinfo:
        server._get_ocr_reader()

    assert "skipping OCR instead of downloading models" in str(excinfo.value)


def test_ocr_reader_can_be_disabled_by_environment(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "_OCR_READER", None)
    monkeypatch.setenv("EASYOCR_MODULE_PATH", str(tmp_path))
    monkeypatch.setenv("SHREWDY_DISABLE_OCR", "1")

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


def test_settings_ui_exposes_appearance_and_avatar_controls():
    app = server.create_app(client=object(), services=object())
    with TestClient(app) as client:
        index = client.get("/")
        styles = client.get("/styles.css")
        script = client.get("/app.js")

    assert index.status_code == 200
    assert "Appearance / Branding" in index.text
    for control_id in (
        "setting-window-icon-path",
        "setting-avatar-mode",
        "setting-avatar-dir",
        "setting-avatar-idle-path",
        "setting-avatar-typing-path",
        "avatar-custom-image",
        "avatar-settings-preview",
        "avatar-preview-idle",
        "avatar-preview-typing",
    ):
        assert f'id="{control_id}"' in index.text
    assert 'name="window_icon_path"' in index.text
    assert 'name="avatar_mode"' in index.text
    assert 'name="avatar_dir"' in index.text
    assert 'name="avatar_idle_path"' in index.text
    assert 'name="avatar_typing_path"' in index.text
    assert '<option value="animated">' in index.text
    assert '<option value="photo">' in index.text
    assert "avatar-preview-fallback" in index.text

    assert styles.status_code == 200
    assert ".avatar-custom-image" in styles.text
    assert ".composer-avatar.avatar-mode-photo" in styles.text
    assert ".avatar-settings-preview" in styles.text
    assert ".settings-section" in styles.text

    assert script.status_code == 200
    assert "/assets/custom-avatar" in script.text
    assert "applyAvatarAppearance" in script.text
    assert "avatar_mode" in script.text
    assert "avatar_idle_path" in script.text
    assert "avatar_typing_path" in script.text
    assert "avatar_dir" in script.text
    assert "avatar-mode-photo" in script.text


def _make_backend_services(tmp_path):
    db = Database(tmp_path / "shrewdy.db")
    db.initialize()
    return db, ShrewdyServices.from_database(db)


def test_health_reports_cloud_backend_without_probing_llama(tmp_path):
    _db, services = _make_backend_services(tmp_path)
    services.settings.set_setting("backend_mode", "cloud")
    services.settings.set_setting("api_base_url", "https://api.openai.com/v1")
    services.settings.set_setting("api_key", "sk-test")
    services.settings.set_setting("api_model", "gpt-4o-mini")

    def forbidden_health_check():
        raise AssertionError("cloud mode should not probe llama-server")

    app = server.create_app(
        client=object(),
        services=services,
        voice=None,
        health_checker=forbidden_health_check,
    )

    with TestClient(app) as client:
        response = client.get("/health")

    assert response.status_code == 200
    data = response.json()
    assert data["backend_mode"] == "cloud"
    assert data["api_model"] == "gpt-4o-mini"
    assert data["cloud_ready"] is True
    assert data["llama_server"] is False
    assert data["llama_reachable"] is False
    assert data["llama_status"] == "disabled"

    services.settings.set_setting("api_key", "")
    with TestClient(app) as client:
        unconfigured = client.get("/health").json()
    assert unconfigured["backend_mode"] == "cloud"
    assert unconfigured["cloud_ready"] is False


def test_server_rebuilds_client_after_switching_backend_settings(tmp_path):
    _db, services = _make_backend_services(tmp_path)
    app = server.create_app(services=services, voice=None)
    state = app.state.shrewdy

    local_client, _ = state.ensure_ready()
    assert local_client.backend_mode == "local"
    assert local_client.base_url == "http://127.0.0.1:9931"
    assert local_client.api_key == ""

    with TestClient(app) as client:
        response = client.post(
            "/api/settings",
            json={
                "backend_mode": "cloud",
                "api_base_url": "https://openrouter.ai/api/v1",
                "api_key": "sk-or-key",
                "api_model": "openai/gpt-4o-mini",
            },
        )
        assert response.status_code == 200
        cloud_client, _ = state.ensure_ready()
        assert cloud_client is not local_client
        assert cloud_client.backend_mode == "cloud"
        assert cloud_client.base_url == "https://openrouter.ai/api/v1"
        assert cloud_client.model == "openai/gpt-4o-mini"
        assert cloud_client.api_key == "sk-or-key"
        assert cloud_client.chat_url == (
            "https://openrouter.ai/api/v1/chat/completions"
        )

        switched_back = client.post(
            "/api/settings", json={"backend_mode": "local"}
        )
        assert switched_back.status_code == 200
        local_again, _ = state.ensure_ready()
        assert local_again is not cloud_client
        assert local_again.backend_mode == "local"
        assert local_again.base_url == "http://127.0.0.1:9931"
        assert local_again.model == "Qwen3-4B-Q4_K_M"


def test_compute_turn_metrics_cloud_usage_reports_total_wall_clock_seconds():
    class CloudClient:
        last_timings = None
        last_usage = {"completion_tokens": 8}

    metrics = server._compute_turn_metrics(
        CloudClient(), "A short cloud reply.", 4.0
    )

    assert metrics == {
        "tok_s": 2.0,
        "tokens": 8,
        "timings": {"total_seconds": 4.0},
    }


def test_compute_turn_metrics_cloud_without_usage_estimates_from_reply():
    class CloudClient:
        last_timings = None
        last_usage = None

    metrics = server._compute_turn_metrics(
        CloudClient(), "one two three four", 2.0
    )

    assert metrics["tokens"] > 0
    assert metrics["tok_s"] > 0
    assert metrics["timings"] == {"total_seconds": 2.0}


def test_settings_ui_exposes_ai_backend_provider_controls():
    app = server.create_app(client=object(), services=object())
    with TestClient(app) as client:
        index = client.get("/").text
        styles = client.get("/styles.css").text
        script = client.get("/app.js").text

    assert "AI Backend / Provider" in index
    for control_id in (
        "setting-backend-mode",
        "setting-local-backend-fields",
        "setting-cloud-backend-fields",
        "setting-provider-preset",
        "setting-api-base-url",
        "setting-api-key",
        "setting-api-model",
    ):
        assert f'id="{control_id}"' in index
    assert 'name="backend_mode"' in index
    assert '<option value="local" selected>Local (llama-server)</option>' in index
    assert '<option value="cloud">Cloud API (OpenAI-compatible)</option>' in index
    for preset in ("custom", "openrouter", "gemini", "claude", "openai"):
        assert f'<option value="{preset}"' in index
    assert 'name="api_base_url"' in index
    assert 'name="api_key"' in index
    assert 'name="api_model"' in index
    assert 'id="setting-api-key"' in index
    key_input = index[
        index.index('id="setting-api-key"') : index.index(
            'id="setting-api-model"'
        )
    ]
    assert 'type="password"' in key_input
    assert 'autocomplete="new-password"' in key_input

    assert "PROVIDER_PRESET_BASE_URLS" in script
    for url in (
        "https://openrouter.ai/api/v1",
        "https://generativelanguage.googleapis.com/v1beta/openai",
        "https://api.anthropic.com/v1",
        "https://api.openai.com/v1",
    ):
        assert url in script
    assert "function updateBackendFields()" in script
    assert "function setCloudStatus(" in script
    assert "backend_mode" in script
    assert "api_base_url" in script
    assert "api_key" in script
    assert "api_model" in script
    assert 'currentSettings = settingsFromPayload(' in script
    assert 'fetchHealth();' in script
    assert "Cloud API:" in script
    assert ".settings-subgroup" in styles
    assert ".settings-form [hidden]" in styles
