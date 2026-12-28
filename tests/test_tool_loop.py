import json
from collections import deque

import pytest

import shrewdy.desktop as desktop
from shrewdy.cli import run_turn
from shrewdy.client import ShrewdyClient, ShrewdyError
from shrewdy.tools import desktop as desktop_tools


class FakeResponse:
    def __init__(self, payload):
        self.payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self.payload


class FakeSession:
    def __init__(self, payloads):
        self.payloads = deque(payloads)
        self.calls = []

    def post(self, url, json=None, timeout=None, stream=False):
        self.calls.append(
            {
                "url": url,
                "json": json,
                "timeout": timeout,
                "stream": stream,
            }
        )
        if not self.payloads:
            raise AssertionError("Unexpected extra completion request")
        return FakeResponse(self.payloads.popleft())


def assistant_text(content):
    return {
        "choices": [
            {"finish_reason": "stop", "message": {"role": "assistant", "content": content}}
        ]
    }


def assistant_tool_call(name, arguments, call_id="call_1", *, raw_arguments=None):
    if raw_arguments is None:
        raw_arguments = json.dumps(arguments)
    return {
        "choices": [
            {
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": call_id,
                            "type": "function",
                            "function": {
                                "name": name,
                                "arguments": raw_arguments,
                            },
                        }
                    ],
                },
            }
        ]
    }


def make_client(payloads):
    session = FakeSession(payloads)
    return ShrewdyClient(session=session), session


def test_single_tool_call_then_final_text_reply(monkeypatch):
    launched = []
    monkeypatch.setattr(
        desktop_tools,
        "launch_app",
        lambda app: launched.append(app) or {"status": "launched", "app": app},
    )
    client, session = make_client(
        [
            assistant_tool_call("launch_app", {"app": "chrome"}),
            assistant_text("Chrome is up, sir."),
        ]
    )
    tool_logs = []

    result = run_turn(
        client,
        [],
        "open chrome",
        enable_thinking=False,
        on_tool=tool_logs.append,
    )

    assert result.reply == "Chrome is up, sir."
    assert result.offline is False
    assert launched == ["chrome"]
    assert tool_logs == ["[tool: launch_app]"]
    assert len(session.calls) == 2

    first = session.calls[0]["json"]
    assert first["tool_choice"] == "auto"
    assert first["parallel_tool_calls"] is False
    assert first["temperature"] == pytest.approx(0.15)
    assert any(tool["function"]["name"] == "launch_app" for tool in first["tools"])

    second_messages = session.calls[1]["json"]["messages"]
    assert [message["role"] for message in second_messages[-2:]] == [
        "assistant",
        "tool",
    ]
    assistant_message = second_messages[-2]
    assert assistant_message["tool_calls"][0]["id"] == "call_1"
    tool_message = second_messages[-1]
    assert tool_message["tool_call_id"] == "call_1"
    assert tool_message["name"] == "launch_app"
    assert json.loads(tool_message["content"]) == {
        "status": "launched",
        "app": "chrome",
    }


def test_multi_step_chained_tool_calls(monkeypatch):
    events = []
    monkeypatch.setattr(
        desktop_tools,
        "open_folder",
        lambda folder: events.append(("open_folder", folder))
        or {"status": "opened", "folder": folder},
    )
    monkeypatch.setattr(
        desktop_tools,
        "launch_app",
        lambda app: events.append(("launch_app", app))
        or {"status": "launched", "app": app},
    )
    client, session = make_client(
        [
            assistant_tool_call(
                "open_folder", {"folder": "downloads"}, call_id="call_a"
            ),
            assistant_tool_call("launch_app", {"app": "spotify"}, call_id="call_b"),
            assistant_text("Both steps are done, sir."),
        ]
    )
    tool_logs = []

    result = run_turn(
        client,
        [],
        "open downloads then launch spotify",
        on_tool=tool_logs.append,
    )

    assert result.reply == "Both steps are done, sir."
    assert events == [("open_folder", "downloads"), ("launch_app", "spotify")]
    assert tool_logs == ["[tool: open_folder]", "[tool: launch_app]"]
    assert len(session.calls) == 3
    final_messages = session.calls[2]["json"]["messages"]
    tool_messages = [m for m in final_messages if m["role"] == "tool"]
    assert [m["tool_call_id"] for m in tool_messages] == ["call_a", "call_b"]
    assert all(call["json"]["temperature"] == pytest.approx(0.15) for call in session.calls)


def test_max_steps_cap_prevents_infinite_tool_loops(monkeypatch):
    monkeypatch.setattr(
        desktop_tools,
        "open_folder",
        lambda folder: {"status": "opened", "folder": folder},
    )
    payloads = [
        assistant_tool_call(
            "open_folder", {"folder": "downloads"}, call_id=f"call_{index}"
        )
        for index in range(10)
    ]
    client, session = make_client(payloads)

    with pytest.raises(ShrewdyError, match="Tool call limit reached"):
        run_turn(client, [], "loop forever", max_steps=2)

    # Two tool-selection steps plus one final tool-less completion.
    assert len(session.calls) == 3
    assert "tools" in session.calls[0]["json"]
    assert "tools" in session.calls[1]["json"]
    assert "tools" not in session.calls[2]["json"]


def test_max_steps_cap_returns_final_text_after_last_tool_round(monkeypatch):
    monkeypatch.setattr(
        desktop_tools,
        "open_folder",
        lambda folder: {"status": "opened", "folder": folder},
    )
    client, session = make_client(
        [
            assistant_tool_call("open_folder", {"folder": "desktop"}, call_id="c1"),
            assistant_tool_call("open_folder", {"folder": "downloads"}, call_id="c2"),
            assistant_text("Stopping after the cap."),
        ]
    )

    result = run_turn(client, [], "use tools", max_steps=2)

    assert result.reply == "Stopping after the cap."
    assert len(session.calls) == 3
    assert "tools" not in session.calls[2]["json"]


def test_unknown_tool_and_invalid_arguments_become_safe_tool_messages(monkeypatch):
    called = []
    monkeypatch.setattr(
        desktop_tools,
        "launch_app",
        lambda app: called.append(app) or {"status": "launched", "app": app},
    )
    client, session = make_client(
        [
            assistant_tool_call("format_disk", {"drive": "C"}, call_id="unknown_1"),
            assistant_tool_call(
                "launch_app", None, call_id="bad_json_1", raw_arguments="{not json"
            ),
            assistant_tool_call(
                "launch_app", {"app": 123}, call_id="bad_type_1"
            ),
            assistant_tool_call(
                "launch_app", {"app": "chrome", "extra": True}, call_id="extra_1"
            ),
            assistant_text("Recovered without crashing."),
        ]
    )

    result = run_turn(client, [], "try invalid tools")

    assert result.reply == "Recovered without crashing."
    assert called == []
    assert len(session.calls) == 5
    tool_messages = [
        message
        for message in session.calls[-1]["json"]["messages"]
        if message["role"] == "tool"
    ]
    assert [message["tool_call_id"] for message in tool_messages] == [
        "unknown_1",
        "bad_json_1",
        "bad_type_1",
        "extra_1",
    ]
    errors = [json.loads(message["content"])["error"] for message in tool_messages]
    assert "Unknown tool 'format_disk'" in errors[0]
    assert "not valid JSON" in errors[1]
    assert "launch_app" in errors[2]
    assert "Unexpected argument" in errors[3]


def test_maybe_start_llama_server_passes_jinja_flag(tmp_path, monkeypatch):
    model = tmp_path / "model.gguf"
    model.write_bytes(b"gguf")
    llama = tmp_path / "llama-server.exe"
    llama.write_bytes(b"exe")
    spawned = []

    class FakeProcess:
        pid = 4321

    monkeypatch.setattr(desktop, "is_port_listening", lambda: False)
    monkeypatch.setattr(
        desktop.subprocess,
        "Popen",
        lambda args, **kwargs: spawned.append(list(args)) or FakeProcess(),
    )

    process = desktop.maybe_start_llama_server(
        log_path=tmp_path / "gui.log",
        settings={
            "model_path": str(model),
            "llama_server_path": str(llama),
        },
    )

    assert process is not None
    assert spawned
    args = spawned[0]
    assert "--jinja" in args
    assert "-ngl" in args and "99" in args
    assert "-fa" in args and "on" in args
    assert "-c" in args and "8192" in args
    assert "-m" in args and str(model) in args
