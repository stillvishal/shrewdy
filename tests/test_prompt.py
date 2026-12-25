from datetime import datetime

from jarvis.prompt import PERSONA, build_messages, build_system_prompt


def test_build_system_prompt_includes_persona_and_formatted_time():
    now = datetime(2026, 12, 25, 15, 45)
    prompt = build_system_prompt(now)

    assert PERSONA in prompt
    assert "Jarvis" in prompt
    assert "Friday, 25 December 2026, 15:45" in prompt
    assert prompt.endswith(".")


def test_build_system_prompt_uses_current_time_when_omitted(monkeypatch):
    fixed = datetime(2026, 1, 2, 9, 5)

    class FixedDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            return fixed

    monkeypatch.setattr("jarvis.prompt.datetime", FixedDatetime)

    assert "Friday, 02 January 2026, 09:05" in build_system_prompt()


def test_build_messages_orders_messages_and_does_not_mutate_history():
    now = datetime(2026, 12, 25, 8, 0)
    history = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello"},
    ]

    messages = build_messages(history, "what time is it?", now=now)

    assert [message["role"] for message in messages] == [
        "system",
        "user",
        "assistant",
        "user",
    ]
    assert messages[0]["content"] == build_system_prompt(now)
    assert messages[-1] == {"role": "user", "content": "what time is it?"}
    assert messages[1] is not history[0]
    assert history == [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello"},
    ]


def test_build_messages_refreshes_system_prompt_each_turn():
    first = build_messages([], "first", now=datetime(2026, 12, 25, 8, 0))
    second = build_messages([], "second", now=datetime(2026, 12, 25, 8, 1))

    assert first[0]["content"] != second[0]["content"]


def test_build_system_prompt_lists_tools_and_vram_rule():
    prompt = build_system_prompt(datetime(2026, 12, 25, 12, 0))

    for token in (
        "open_folder",
        "launch_app",
        "launch_game",
        "downloads",
        "chrome",
        "spotify",
        "apex",
        "dota2",
        "6 GB VRAM",
        "stops llama-server",
    ):
        assert token in prompt
