import copy
import json
from datetime import datetime, timezone

import pytest

import jarvis.cli as cli
from jarvis.client import JarvisError
from jarvis.services import JarvisServices
from jarvis.storage import Database
from jarvis.tools.registry import ToolOutcome


class FakeClient:
    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.calls = []

    def complete(self, messages, *, tools=None, temperature=0.7):
        self.calls.append(
            {
                "messages": copy.deepcopy(messages),
                "tools": tools,
                "temperature": temperature,
            }
        )
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def assistant(content):
    return {"role": "assistant", "content": content}


def tool_call(name, arguments, call_id="call_1"):
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": call_id,
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(arguments)},
            }
        ],
    }


def run_cli(client, inputs, **kwargs):
    outputs = []
    errors = []
    iterator = iter(inputs)

    def fake_input(_prompt):
        try:
            return next(iterator)
        except StopIteration as exc:
            raise EOFError from exc

    code = cli.run_cli(
        client,
        input_fn=fake_input,
        output_fn=outputs.append,
        error_fn=errors.append,
        **kwargs,
    )
    return code, outputs, errors


def test_single_turn_sends_system_prompt_and_user_message():
    client = FakeClient([assistant("At your service.")])

    code, outputs, errors = run_cli(client, ["Hello", "exit"])

    assert code == 0
    assert errors == []
    assert "Jarvis: At your service." in outputs
    assert len(client.calls) == 1
    messages = client.calls[0]["messages"]
    assert [message["role"] for message in messages] == ["system", "user"]
    assert "Jarvis" in messages[0]["content"]
    assert messages[1]["content"] == "Hello"
    assert [tool["function"]["name"] for tool in client.calls[0]["tools"]] == [
        "open_folder",
        "launch_app",
        "launch_game",
        "remember_fact",
        "forget_fact",
        "set_reminder",
        "list_reminders",
        "cancel_reminder",
    ]


def test_history_is_kept_between_turns():
    client = FakeClient([assistant("reply one"), assistant("reply two")])

    code, outputs, errors = run_cli(client, ["one", "two", "quit"])

    assert code == 0
    assert errors == []
    assert len(client.calls) == 2
    second_turn = client.calls[1]["messages"]
    assert [message["role"] for message in second_turn] == [
        "system",
        "user",
        "assistant",
        "user",
    ]
    assert [message["content"] for message in second_turn[1:]] == [
        "one",
        "reply one",
        "two",
    ]
    assert "Jarvis: reply two" in outputs


def test_clear_resets_history():
    client = FakeClient([assistant("r1"), assistant("r2")])

    code, outputs, errors = run_cli(client, ["one", "/clear", "two", "/exit"])

    assert code == 0
    assert "Conversation cleared." in outputs
    assert len(client.calls) == 2
    assert [message["role"] for message in client.calls[1]["messages"]] == [
        "system",
        "user",
    ]
    assert client.calls[1]["messages"][-1]["content"] == "two"


def test_errors_are_reported_and_session_continues():
    client = FakeClient([JarvisError("boom"), assistant("recovered")])

    code, outputs, errors = run_cli(client, ["bad", "good", "exit"])

    assert code == 0
    assert errors == ["Error: boom"]
    assert "Jarvis: recovered" in outputs
    assert len(client.calls) == 2
    assert [message["role"] for message in client.calls[1]["messages"]] == [
        "system",
        "user",
    ]
    assert client.calls[1]["messages"][-1]["content"] == "good"


def test_blank_input_is_skipped():
    client = FakeClient([])

    code, outputs, errors = run_cli(client, ["", "   ", "exit"])

    assert code == 0
    assert client.calls == []
    assert errors == []


def test_eof_exits_cleanly():
    client = FakeClient([])

    code, outputs, errors = run_cli(client, [])

    assert code == 0
    assert client.calls == []
    assert errors == []


def test_keyboard_interrupt_exits_cleanly():
    client = FakeClient([])

    def interrupting_input(_prompt):
        raise KeyboardInterrupt

    code = cli.run_cli(
        client,
        input_fn=interrupting_input,
        output_fn=lambda _message: None,
        error_fn=lambda _message: None,
    )

    assert code == 0


def test_tool_call_is_executed_and_result_sent_back(monkeypatch):
    executed = []

    def fake_execute(name, arguments):
        executed.append((name, arguments))
        return ToolOutcome(
            content='{"status": "launched", "app": "chrome"}',
            ok=True,
        )

    monkeypatch.setattr(cli, "execute_tool", fake_execute)
    client = FakeClient(
        [tool_call("launch_app", {"app": "chrome"}), assistant("Chrome is up, sir.")]
    )

    code, outputs, errors = run_cli(client, ["open chrome", "exit"])

    assert code == 0
    assert errors == []
    assert executed == [("launch_app", json.dumps({"app": "chrome"}))]
    assert len(client.calls) == 2
    second_messages = client.calls[1]["messages"]
    assert [message["role"] for message in second_messages] == [
        "system",
        "user",
        "assistant",
        "tool",
    ]
    tool_message = second_messages[-1]
    assert tool_message["tool_call_id"] == "call_1"
    assert tool_message["name"] == "launch_app"
    assert json.loads(tool_message["content"]) == {
        "status": "launched",
        "app": "chrome",
    }
    assert "Jarvis: Chrome is up, sir." in outputs


def test_tool_errors_are_returned_as_tool_message(monkeypatch):
    monkeypatch.setattr(
        cli,
        "execute_tool",
        lambda name, arguments: ToolOutcome(
            content='{"error": "Unknown app \'nope\'."}',
            ok=False,
        ),
    )
    client = FakeClient(
        [
            tool_call("launch_app", {"app": "nope"}),
            assistant("My apologies, that app is not allowed."),
        ]
    )

    code, outputs, errors = run_cli(client, ["launch nope", "exit"])

    assert code == 0
    assert errors == []
    tool_message = client.calls[1]["messages"][-1]
    assert json.loads(tool_message["content"]) == {"error": "Unknown app 'nope'."}
    assert "Jarvis: My apologies" in outputs[-1]


def test_launch_game_skips_next_model_call_and_prints_signoff(monkeypatch):
    executed = []

    def fake_execute(name, arguments):
        executed.append((name, arguments))
        return ToolOutcome(
            content='{"status": "launched", "game": "apex"}',
            ok=True,
            stops_server=True,
        )

    monkeypatch.setattr(cli, "execute_tool", fake_execute)
    client = FakeClient([tool_call("launch_game", {"game": "apex"})])
    input_prompts = []

    def fake_input(prompt):
        input_prompts.append(prompt)
        if len(input_prompts) > 1:
            raise AssertionError("CLI should exit after launch_game")
        return "play apex"

    outputs = []
    errors = []

    code = cli.run_cli(
        client,
        input_fn=fake_input,
        output_fn=outputs.append,
        error_fn=errors.append,
    )

    assert code == 0
    assert errors == []
    assert len(client.calls) == 1
    assert executed == [("launch_game", json.dumps({"game": "apex"}))]
    assert f"Jarvis: {cli.GAME_SIGNOFF}" in outputs
    assert len(input_prompts) == 1


def test_tool_loop_gets_final_answer_without_tools_after_max_rounds(monkeypatch):
    monkeypatch.setattr(
        cli,
        "execute_tool",
        lambda name, arguments: ToolOutcome(content='{"ok": true}', ok=True),
    )
    rounds = cli.MAX_TOOL_ROUNDS
    outcomes = [
        tool_call("open_folder", {"folder": "downloads"}, call_id=f"c{i}")
        for i in range(rounds)
    ]
    outcomes.append(assistant("Stopping now."))
    client = FakeClient(outcomes)

    code, outputs, errors = run_cli(client, ["loop", "exit"])

    assert code == 0
    assert errors == []
    assert len(client.calls) == rounds + 1
    assert client.calls[-1]["tools"] is None
    assert "Jarvis: Stopping now." in outputs


def test_tool_loop_errors_when_final_completion_has_no_text(monkeypatch):
    monkeypatch.setattr(
        cli,
        "execute_tool",
        lambda name, arguments: ToolOutcome(content='{"ok": true}', ok=True),
    )
    rounds = cli.MAX_TOOL_ROUNDS
    outcomes = [
        tool_call("open_folder", {"folder": "downloads"}, call_id=f"c{i}")
        for i in range(rounds)
    ]
    outcomes.append(tool_call("open_folder", {"folder": "downloads"}, call_id="c6"))
    client = FakeClient(outcomes)

    code, outputs, errors = run_cli(client, ["loop", "exit"])

    assert code == 0
    assert len(errors) == 1
    assert "Tool call limit reached" in errors[0]
    assert len(outputs) == 1
    assert "Jarvis ready" in outputs[0]


def test_malformed_tool_call_returns_error_tool_message(monkeypatch):
    executed = []
    monkeypatch.setattr(
        cli,
        "execute_tool",
        lambda name, arguments: executed.append((name, arguments))
        or ToolOutcome(content='{"ok": true}', ok=True),
    )
    malformed = {
        "role": "assistant",
        "content": None,
        "tool_calls": [{"id": "bad", "type": "function", "function": {}}],
    }
    client = FakeClient([malformed, assistant("Recovered.")])

    code, outputs, errors = run_cli(client, ["broken", "exit"])

    assert code == 0
    assert executed == []
    tool_message = client.calls[1]["messages"][-1]
    assert tool_message["tool_call_id"] == "bad"
    assert json.loads(tool_message["content"]) == {
        "error": "Malformed tool call: missing function name."
    }
    assert "Jarvis: Recovered." in outputs


def test_parse_args_uses_env_defaults(monkeypatch):
    monkeypatch.setenv("JARVIS_BASE_URL", "http://127.0.0.1:9000")
    monkeypatch.setenv("JARVIS_MODEL", "env-model")
    monkeypatch.setenv("JARVIS_TIMEOUT", "15")

    args = cli.parse_args([])

    assert args.base_url == "http://127.0.0.1:9000"
    assert args.model == "env-model"
    assert args.timeout == 15.0


def test_parse_args_cli_flags_override_env(monkeypatch):
    monkeypatch.setenv("JARVIS_BASE_URL", "http://127.0.0.1:9000")

    args = cli.parse_args(
        [
            "--base-url",
            "http://localhost:9931",
            "--model",
            "flag-model",
            "--timeout",
            "5",
        ]
    )

    assert args.base_url == "http://localhost:9931"
    assert args.model == "flag-model"
    assert args.timeout == 5.0


def test_main_launches_cli(monkeypatch, capsys, tmp_path):
    db_path = tmp_path / "jarvis.db"
    monkeypatch.setenv("JARVIS_DB_PATH", str(db_path))
    monkeypatch.setattr("builtins.input", lambda _prompt: "exit")

    assert cli.main(["--model", "test-model"]) == 0
    assert "Jarvis ready." in capsys.readouterr().out
    assert db_path.exists()


def make_services(tmp_path):
    db = Database(tmp_path / "jarvis.db")
    db.initialize()
    fixed = datetime(2026, 12, 25, 15, 0, tzinfo=timezone.utc)
    return JarvisServices.from_database(db, clock=lambda: fixed)


def test_remember_fact_is_visible_in_next_turn_system_prompt(tmp_path):
    services = make_services(tmp_path)
    client = FakeClient(
        [
            tool_call(
                "remember_fact",
                {"key": "Favorite Color", "value": "blue"},
                call_id="remember_1",
            ),
            assistant("Noted, sir."),
            assistant("Your favorite color is blue."),
        ]
    )

    code, outputs, errors = run_cli(
        client,
        ["Remember that my favorite color is blue", "What is my favorite color?", "exit"],
        services=services,
    )

    assert code == 0
    assert errors == []
    assert "Jarvis: Noted, sir." in outputs
    assert "Jarvis: Your favorite color is blue." in outputs
    assert len(client.calls) == 3
    first_system_prompt = client.calls[0]["messages"][0]["content"]
    second_turn_system_prompt = client.calls[2]["messages"][0]["content"]
    assert "favorite color: blue" not in first_system_prompt
    assert "- favorite color: blue" in second_turn_system_prompt
    assert [fact.key for fact in services.facts.all()] == ["favorite color"]


def test_set_reminder_tool_call_writes_to_database_through_cli(tmp_path):
    services = make_services(tmp_path)
    client = FakeClient(
        [
            tool_call(
                "set_reminder",
                {"message": "stretch", "when": "2026-12-25T16:00"},
                call_id="remind_1",
            ),
            assistant("Reminder set for 16:00, sir."),
        ]
    )

    code, outputs, errors = run_cli(
        client, ["Remind me to stretch at 4pm", "exit"], services=services
    )

    assert code == 0
    assert errors == []
    assert "Jarvis: Reminder set for 16:00, sir." in outputs
    pending = services.reminders.list_pending()
    assert len(pending) == 1
    assert pending[0].message == "stretch"
    tool_message = client.calls[1]["messages"][-1]
    assert tool_message["name"] == "set_reminder"
    assert json.loads(tool_message["content"]) == {
        "status": "scheduled",
        "id": 1,
        "message": "stretch",
        "due_at": "2026-12-25T16:00:00+00:00",
    }


def test_tool_errors_for_storage_tools_are_returned_to_model(tmp_path):
    services = make_services(tmp_path)
    client = FakeClient(
        [
            tool_call(
                "set_reminder",
                {"message": "too late", "when": "2026-12-25T14:00"},
            ),
            assistant("That time has already passed, sir."),
        ]
    )

    code, outputs, errors = run_cli(
        client, ["Remind me yesterday", "exit"], services=services
    )

    assert code == 0
    assert errors == []
    tool_message = client.calls[1]["messages"][-1]
    assert "future" in json.loads(tool_message["content"])["error"]
    assert services.reminders.list_pending() == []
