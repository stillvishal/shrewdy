import copy
import json
from datetime import datetime, timezone

import pytest

import shrewdy.cli as cli
from shrewdy.client import ShrewdyError
from shrewdy.services import ShrewdyServices
from shrewdy.storage import Database
from shrewdy.tools.registry import ToolOutcome


class FakeClient:
    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.calls = []

    def complete(self, messages, *, tools=None, temperature=0.7, enable_thinking=False):
        self.calls.append(
            {
                "messages": copy.deepcopy(messages),
                "tools": tools,
                "temperature": temperature,
                "enable_thinking": enable_thinking,
            }
        )
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


class StreamingFakeClient(FakeClient):
    def stream_complete(
        self,
        messages,
        *,
        tools=None,
        temperature=0.7,
        enable_thinking=False,
        on_token=None,
    ):
        self.calls.append(
            {
                "messages": copy.deepcopy(messages),
                "tools": tools,
                "temperature": temperature,
                "enable_thinking": enable_thinking,
            }
        )
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        content = outcome.get("content")
        if isinstance(content, str) and content and on_token is not None:
            for index, word in enumerate(content.split(" ")):
                on_token((" " if index else "") + word)
        return outcome


class FakePoller:
    def __init__(self, store=None):
        self.store = store
        self.started = False
        self.stopped = False

    def start(self):
        self.started = True

    def stop(self):
        self.stopped = True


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

    if kwargs.get("services") is not None and "poller_factory" not in kwargs:
        kwargs["poller_factory"] = lambda store: FakePoller(store)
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
    assert "Shrewdy: At your service." in outputs
    assert len(client.calls) == 1
    assert client.calls[0]["enable_thinking"] is False
    messages = client.calls[0]["messages"]
    assert [message["role"] for message in messages] == ["system", "user"]
    assert "Shrewdy" in messages[0]["content"]
    assert messages[1]["content"] == "Hello"
    assert [tool["function"]["name"] for tool in client.calls[0]["tools"]] == [
        "open_folder",
        "launch_app",
        "close_app",
        "launch_game",
        "remember_fact",
        "forget_fact",
        "set_reminder",
        "list_reminders",
        "cancel_reminder",
        "read_pdf_notes",
        "create_pdf",
        "copy_file",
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
    assert "Shrewdy: reply two" in outputs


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


def test_think_prefix_strips_prompt_and_enables_thinking_for_one_turn():
    client = FakeClient([assistant("reasoned"), assistant("casual")])

    code, outputs, errors = run_cli(
        client, ["/think tell me about attention", "hello", "exit"]
    )

    assert code == 0
    assert errors == []
    assert len(client.calls) == 2
    assert client.calls[0]["enable_thinking"] is True
    assert client.calls[0]["messages"][-1]["content"] == "tell me about attention"
    assert client.calls[1]["enable_thinking"] is False
    assert client.calls[1]["messages"][-3]["content"] == "tell me about attention"
    assert client.calls[1]["messages"][-1]["content"] == "hello"
    assert "[auto-think]" not in outputs


def test_auto_thinking_enables_complex_prompt_and_prints_indicator():
    client = FakeClient([assistant("Attention weighs token relationships.")])

    code, outputs, errors = run_cli(
        client, ["explain how attention works", "exit"]
    )

    assert code == 0
    assert errors == []
    assert client.calls[0]["enable_thinking"] is True
    assert "[auto-think]" in outputs
    assert "Shrewdy: Attention weighs token relationships." in outputs


def test_auto_thinking_leaves_simple_command_fast():
    client = FakeClient([assistant("No pending reminders, sir.")])

    code, outputs, errors = run_cli(client, ["list reminders", "exit"])

    assert code == 0
    assert errors == []
    assert client.calls[0]["enable_thinking"] is False
    assert "[auto-think]" not in outputs


def test_streamed_tokens_are_printed_immediately_with_flush(monkeypatch):
    print_calls = []

    def fake_print(*args, **kwargs):
        print_calls.append((args, kwargs))

    monkeypatch.setattr("builtins.print", fake_print)
    client = StreamingFakeClient([assistant("Hello world")])

    code, outputs, errors = run_cli(client, ["hi", "exit"])

    assert code == 0
    assert errors == []
    assert print_calls == [
        (("Shrewdy: ",), {"end": "", "flush": True}),
        (("Hello",), {"end": "", "flush": True}),
        ((" world",), {"end": "", "flush": True}),
        (("\n",), {"end": "", "flush": True}),
    ]
    assert "Shrewdy: Hello world" in outputs


def test_run_cli_streams_tokens_to_injected_stream_fn():
    client = StreamingFakeClient([assistant("Hello world")])
    streamed = []

    code, outputs, errors = run_cli(
        client, ["hi", "exit"], stream_fn=streamed.append
    )

    assert code == 0
    assert errors == []
    assert streamed == ["Shrewdy: ", "Hello", " world", "\n"]
    assert "Shrewdy: Hello world" in outputs


def test_streaming_tool_round_buffers_tool_call_then_streams_final_reply(monkeypatch):
    monkeypatch.setattr(
        cli,
        "execute_tool",
        lambda name, arguments: ToolOutcome(
            content='{"status": "launched", "app": "chrome"}',
            ok=True,
        ),
    )
    client = StreamingFakeClient(
        [tool_call("launch_app", {"app": "chrome"}), assistant("Chrome is up, sir.")]
    )
    streamed = []

    code, outputs, errors = run_cli(
        client, ["open chrome", "exit"], stream_fn=streamed.append
    )

    assert code == 0
    assert errors == []
    assert len(client.calls) == 2
    assert streamed == ["Shrewdy: ", "Chrome", " is", " up,", " sir.", "\n"]
    assert "[tool: launch_app]" in outputs
    assert "Shrewdy: Chrome is up, sir." in outputs


def test_tool_execution_prints_tool_log_line(monkeypatch):
    monkeypatch.setattr(
        cli,
        "execute_tool",
        lambda name, arguments: ToolOutcome(content='{"ok": true}', ok=True),
    )
    client = FakeClient(
        [tool_call("open_folder", {"folder": "downloads"}), assistant("Done.")]
    )

    code, outputs, errors = run_cli(client, ["open downloads", "exit"])

    assert code == 0
    assert errors == []
    assert outputs == [
        outputs[0],
        "[auto-think]",
        "[tool: open_folder]",
        "Shrewdy: Done.",
    ]
    assert "Shrewdy ready" in outputs[0]


def test_markdown_is_stripped_from_non_streamed_reply():
    client = FakeClient([assistant("This is **very** *important*, sir.")])

    code, outputs, errors = run_cli(
        client, ["/think tell me something", "exit"]
    )

    assert code == 0
    assert errors == []
    assert "Shrewdy: This is very important, sir." in outputs


def test_markdown_is_stripped_from_streamed_thinking_reply():
    client = StreamingFakeClient([assistant("This is **very** *important*, sir.")])
    streamed = []

    code, outputs, errors = run_cli(
        client,
        ["explain this", "exit"],
        stream_fn=streamed.append,
    )

    assert code == 0
    assert errors == []
    assert client.calls[0]["enable_thinking"] is True
    assert "[auto-think]" in outputs
    assert "".join(streamed) == "Shrewdy: This is very important, sir.\n"
    assert "Shrewdy: This is very important, sir." in outputs
    assert "*" not in "".join(streamed)


def test_think_toggle_switches_sticky_thinking_mode():
    client = FakeClient([assistant("on"), assistant("off")])

    code, outputs, errors = run_cli(
        client, ["/think", "first", "/think", "second", "exit"]
    )

    assert code == 0
    assert errors == []
    assert "Thinking mode: ON" in outputs
    assert "Thinking mode: OFF" in outputs
    assert "/think" in outputs[0]
    assert "[auto-think]" not in outputs
    assert [call["enable_thinking"] for call in client.calls] == [True, False]
    assert [call["messages"][-1]["content"] for call in client.calls] == [
        "first",
        "second",
    ]


def test_errors_are_reported_and_session_continues():
    client = FakeClient([ShrewdyError("boom"), assistant("recovered")])

    code, outputs, errors = run_cli(client, ["bad", "good", "exit"])

    assert code == 0
    assert errors == ["Error: boom"]
    assert "Shrewdy: recovered" in outputs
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
    assert "Shrewdy: Chrome is up, sir." in outputs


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
    assert "Shrewdy: My apologies" in outputs[-1]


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
    assert f"Shrewdy: {cli.GAME_SIGNOFF}" in outputs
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
    assert "Shrewdy: Stopping now." in outputs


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
    assert "Shrewdy ready" in outputs[0]
    assert outputs[1:] == ["[tool: open_folder]"] * rounds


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
    assert "Shrewdy: Recovered." in outputs


def test_help_mentions_think_mode(capsys):
    with pytest.raises(SystemExit) as exc_info:
        cli.parse_args(["--help"])

    assert exc_info.value.code == 0
    assert "/think" in capsys.readouterr().out


def test_parse_args_uses_env_defaults(monkeypatch):
    monkeypatch.setenv("SHREWDY_BASE_URL", "http://127.0.0.1:9000")
    monkeypatch.setenv("SHREWDY_MODEL", "env-model")
    monkeypatch.setenv("SHREWDY_TIMEOUT", "15")

    args = cli.parse_args([])

    assert args.base_url == "http://127.0.0.1:9000"
    assert args.model == "env-model"
    assert args.timeout == 15.0


def test_parse_args_cli_flags_override_env(monkeypatch):
    monkeypatch.setenv("SHREWDY_BASE_URL", "http://127.0.0.1:9000")

    args = cli.parse_args(
        [
            "--base-url",
            "http://127.0.0.1:19331",
            "--model",
            "flag-model",
            "--timeout",
            "5",
        ]
    )

    assert args.base_url == "http://127.0.0.1:19331"
    assert args.model == "flag-model"
    assert args.timeout == 5.0


def test_main_launches_cli(monkeypatch, capsys, tmp_path):
    db_path = tmp_path / "shrewdy.db"
    monkeypatch.setenv("SHREWDY_DB_PATH", str(db_path))
    monkeypatch.setattr("builtins.input", lambda _prompt: "exit")
    monkeypatch.setattr(cli, "_default_poller", lambda store: FakePoller(store))

    assert cli.main(["--model", "test-model"]) == 0
    assert "Shrewdy ready." in capsys.readouterr().out
    assert db_path.exists()


def make_services(tmp_path):
    db = Database(tmp_path / "shrewdy.db")
    db.initialize()
    fixed = datetime(2026, 12, 25, 15, 0, tzinfo=timezone.utc)
    return ShrewdyServices.from_database(db, clock=lambda: fixed)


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
    assert "Shrewdy: Noted, sir." in outputs
    assert "Shrewdy: Your favorite color is blue." in outputs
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
    assert "Shrewdy: Reminder set for 16:00, sir." in outputs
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


def test_run_cli_starts_reminder_poller_before_waiting_for_input_and_stops_it(
    tmp_path,
):
    services = make_services(tmp_path)
    client = FakeClient([])
    poller = FakePoller()
    seen = []
    inputs = iter(["exit"])

    def fake_input(_prompt):
        seen.append((poller.store, poller.started))
        return next(inputs)

    code = cli.run_cli(
        client,
        input_fn=fake_input,
        output_fn=lambda _message: None,
        error_fn=lambda _message: None,
        services=services,
        poller_factory=lambda store: (setattr(poller, "store", store) or poller),
    )

    assert code == 0
    assert seen == [(services.reminders, True)]
    assert poller.stopped is True


def test_default_poller_wires_worker_and_terminal_notifier(monkeypatch):
    created = {}
    sentinel = object()

    class CapturingPoller:
        def __init__(self, worker):
            created["worker"] = worker

    monkeypatch.setattr(cli, "BackgroundReminderPoller", CapturingPoller)
    monkeypatch.setattr(cli, "TerminalReminderNotifier", lambda: sentinel)
    store = object()

    poller = cli._default_poller(store)

    assert isinstance(poller, CapturingPoller)
    assert created["worker"]._store is store
    assert created["worker"]._notifier is sentinel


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


@pytest.mark.parametrize(
    ("reply", "expected_due"),
    [
        ("AM", "2026-12-28T00:30:00+00:00"),
        ("pm", "2026-12-28T12:30:00+00:00"),
    ],
)
def test_bare_ampm_followup_after_clarification_saves_reminder(
    tmp_path, reply, expected_due
):
    db = Database(tmp_path / "shrewdy.db")
    db.initialize()
    fixed = datetime(2026, 12, 28, 0, 0, tzinfo=timezone.utc)
    services = ShrewdyServices.from_database(db, clock=lambda: fixed)
    client = FakeClient(
        [
            tool_call(
                "set_reminder",
                {"message": "for a present", "when": "12 30"},
                call_id="remind_clarify",
            ),
            assistant("Should that be 12:30 AM or 12:30 PM?"),
        ]
    )

    code, outputs, errors = run_cli(
        client,
        ["its about for a present", reply, "exit"],
        services=services,
    )

    assert code == 0
    assert errors == []
    # The deterministic AM/PM follow-up resolves and saves without another
    # model call, so the 4B model cannot hallucinate a reminder save.
    assert len(client.calls) == 2
    assert outputs.count("[tool: set_reminder]") == 2
    assert any("Reminder set for" in line for line in outputs)
    pending = services.reminders.list_pending()
    assert len(pending) == 1
    assert pending[0].message == "for a present"
    assert services.reminders.format_local(pending[0].due_at) == expected_due
    assert services.session_state.get("pending_reminder_clarification") is None


def test_deterministic_bare_time_reminder_asks_am_pm_without_llm(tmp_path):
    db = Database(tmp_path / "shrewdy.db")
    db.initialize()
    fixed = datetime(2026, 12, 28, 10, 0, tzinfo=timezone.utc)
    services = ShrewdyServices.from_database(db, clock=lambda: fixed)
    client = FakeClient([assistant("SHOULD NOT BE CALLED")])

    code, outputs, errors = run_cli(
        client,
        ["set a reminder for 12 35", "exit"],
        services=services,
    )

    assert code == 0
    assert errors == []
    assert client.calls == []
    assert outputs.count("[tool: set_reminder]") == 1
    assert any("12:35 AM" in line and "12:35 PM" in line for line in outputs)
    pending = services.session_state.get("pending_reminder_clarification")
    assert pending is not None
    assert pending["when"] == "12 35"
    assert pending["options"] == ["12:35 AM", "12:35 PM"]
    assert services.reminders.list_pending() == []


@pytest.mark.parametrize(
    ("reply", "expected_due"),
    [
        ("AM", "2026-12-28T00:35:00+00:00"),
        ("PM", "2026-12-28T12:35:00+00:00"),
    ],
)
def test_deterministic_bare_time_followup_saves_without_llm(
    tmp_path, reply, expected_due
):
    db = Database(tmp_path / "shrewdy.db")
    db.initialize()
    fixed = datetime(2026, 12, 28, 0, 0, tzinfo=timezone.utc)
    services = ShrewdyServices.from_database(db, clock=lambda: fixed)
    client = FakeClient([])

    code, outputs, errors = run_cli(
        client,
        ["set a reminder for 12 35", reply, "exit"],
        services=services,
    )

    assert code == 0
    assert errors == []
    assert client.calls == []
    assert outputs.count("[tool: set_reminder]") == 2
    assert any("Reminder set for" in line for line in outputs)
    pending = services.reminders.list_pending()
    assert len(pending) == 1
    assert pending[0].message == "Reminder"
    assert services.reminders.format_local(pending[0].due_at) == expected_due
    assert services.session_state.get("pending_reminder_clarification") is None


def test_main_uses_persisted_cloud_backend_settings(monkeypatch, tmp_path):
    db_path = tmp_path / "shrewdy.db"
    db = Database(db_path)
    db.initialize()
    db.set_setting("backend_mode", "cloud")
    db.set_setting("api_base_url", "https://openrouter.ai/api/v1")
    db.set_setting("api_key", "sk-or-key")
    db.set_setting("api_model", "openai/gpt-4o-mini")
    monkeypatch.setenv("SHREWDY_DB_PATH", str(db_path))
    captured = {}

    class CapturingClient:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(cli, "ShrewdyClient", CapturingClient)
    monkeypatch.setattr(cli, "run_cli", lambda *args, **kwargs: 0)

    assert (
        cli.main(
            [
                "--base-url",
                "http://127.0.0.1:19999",
                "--model",
                "ignored-model",
                "--timeout",
                "5",
            ]
        )
        == 0
    )
    assert captured == {
        "base_url": "https://openrouter.ai/api/v1",
        "model": "openai/gpt-4o-mini",
        "timeout": 5.0,
        "backend_mode": "cloud",
        "api_key": "sk-or-key",
    }


def test_main_uses_local_backend_by_default_and_keeps_cli_flags(
    monkeypatch, tmp_path
):
    db_path = tmp_path / "shrewdy.db"
    monkeypatch.setenv("SHREWDY_DB_PATH", str(db_path))
    captured = {}

    class CapturingClient:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(cli, "ShrewdyClient", CapturingClient)
    monkeypatch.setattr(cli, "run_cli", lambda *args, **kwargs: 0)

    assert (
        cli.main(
            [
                "--base-url",
                "http://127.0.0.1:19331/",
                "--model",
                "local-model",
                "--timeout",
                "7",
            ]
        )
        == 0
    )
    assert captured == {
        "base_url": "http://127.0.0.1:19331",
        "model": "local-model",
        "timeout": 7.0,
        "backend_mode": "local",
        "api_key": "",
    }
