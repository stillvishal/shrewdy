import pytest

import jarvis.cli as cli
from jarvis.client import JarvisError


class FakeClient:
    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.calls = []

    def chat(self, messages):
        self.calls.append(messages)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def run_cli(client, inputs):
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
    )
    return code, outputs, errors


def test_single_turn_sends_system_prompt_and_user_message():
    client = FakeClient(["At your service."])

    code, outputs, errors = run_cli(client, ["Hello", "exit"])

    assert code == 0
    assert errors == []
    assert "Jarvis: At your service." in outputs
    assert len(client.calls) == 1
    messages = client.calls[0]
    assert [message["role"] for message in messages] == ["system", "user"]
    assert "Jarvis" in messages[0]["content"]
    assert messages[1]["content"] == "Hello"


def test_history_is_kept_between_turns():
    client = FakeClient(["reply one", "reply two"])

    code, outputs, errors = run_cli(client, ["one", "two", "quit"])

    assert code == 0
    assert errors == []
    assert len(client.calls) == 2
    second_turn = client.calls[1]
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
    client = FakeClient(["r1", "r2"])

    code, outputs, errors = run_cli(client, ["one", "/clear", "two", "/exit"])

    assert code == 0
    assert "Conversation cleared." in outputs
    assert len(client.calls) == 2
    assert [message["role"] for message in client.calls[1]] == ["system", "user"]
    assert client.calls[1][-1]["content"] == "two"


def test_errors_are_reported_and_session_continues():
    client = FakeClient([JarvisError("boom"), "recovered"])

    code, outputs, errors = run_cli(client, ["bad", "good", "exit"])

    assert code == 0
    assert errors == ["Error: boom"]
    assert "Jarvis: recovered" in outputs
    assert len(client.calls) == 2
    assert [message["role"] for message in client.calls[1]] == ["system", "user"]
    assert client.calls[1][-1]["content"] == "good"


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


def test_main_launches_cli(monkeypatch, capsys):
    monkeypatch.setattr("builtins.input", lambda _prompt: "exit")

    assert cli.main(["--model", "test-model"]) == 0
    assert "Jarvis ready." in capsys.readouterr().out
