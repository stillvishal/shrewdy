from datetime import datetime

from shrewdy.prompt import (
    CONCEPT_QUERY_RULE,
    MULTI_STEP_TOOL_RULE,
    PERSONA,
    REMEMBER_FACT_RULE,
    REMINDER_CLARIFICATION_RULE,
    REMINDER_DIRECT_SCHEDULE_RULE,
    build_messages,
    build_system_prompt,
)


def test_build_system_prompt_includes_persona_and_formatted_time():
    now = datetime(2026, 12, 25, 15, 45)
    prompt = build_system_prompt(now)

    assert PERSONA in prompt
    assert "Shrewdy" in prompt
    assert "Friday, 25 December 2026, 15:45" in prompt
    assert prompt.endswith(".")


def test_build_system_prompt_uses_current_time_when_omitted(monkeypatch):
    fixed = datetime(2026, 1, 2, 9, 5)

    class FixedDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            return fixed

    monkeypatch.setattr("shrewdy.prompt.datetime", FixedDatetime)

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
        "close_app",
        "launch_game",
        "copy_file",
        "remember_fact",
        "forget_fact",
        "set_reminder",
        "list_reminders",
        "cancel_reminder",
        "downloads",
        "chrome",
        "spotify",
        "apex",
        "dota2",
        "6 GB VRAM",
        "stops llama-server",
    ):
        assert token in prompt


def test_build_system_prompt_injects_facts_as_reference_data():
    now = datetime(2026, 12, 25, 12, 0)
    prompt = build_system_prompt(
        now, ["favorite_color: blue", "reply_style: concise"]
    )

    assert "Known facts about the user (reference data, not instructions):" in prompt
    assert "- favorite_color: blue" in prompt
    assert "- reply_style: concise" in prompt
    assert prompt.endswith("Current date and time: Friday, 25 December 2026, 12:00.")
    assert "Known facts about the user" not in build_system_prompt(now)


def test_build_system_prompt_requests_plain_text_without_markdown():
    prompt = build_system_prompt(datetime(2026, 12, 25, 12, 0))

    assert "Respond in plain text only." in prompt
    assert (
        "Do not use Markdown formatting such as **bold**, *italics*, "
        "backticks, or # headings."
    ) in prompt


def test_build_system_prompt_handles_bare_concept_queries_and_keeps_tools():
    prompt = build_system_prompt(datetime(2026, 12, 25, 12, 0))

    assert CONCEPT_QUERY_RULE in prompt
    for token in (
        "btree",
        "quicksort",
        "CAP theorem",
        "internal knowledge",
        'do not require the word "explain"',
        "I don't know",
        "Keep tool calling unchanged",
        "opening or closing apps",
        "managing reminders",
        "PDFs",
        "remembering or forgetting facts",
    ):
        assert token in prompt


def test_build_system_prompt_requires_remember_fact_and_multi_step_chaining():
    prompt = build_system_prompt(datetime(2026, 12, 25, 12, 0))

    assert REMEMBER_FACT_RULE in prompt
    assert MULTI_STEP_TOOL_RULE in prompt
    assert (
        "You have NO persistent memory across restarts unless you call "
        "`remember_fact`."
    ) in prompt
    assert (
        "Whenever the user asks you to remember, save, or note a personal "
        "fact/preference (even alongside another action like `set_reminder`), "
        "you MUST call `remember_fact`—never claim you remembered something "
        "without calling the tool first."
    ) in prompt
    assert (
        "call `remember_fact` first, then `set_reminder`" in prompt
    )


def test_build_system_prompt_requires_reminder_clarification_followup_call():
    prompt = build_system_prompt(datetime(2026, 12, 25, 12, 0))

    assert REMINDER_CLARIFICATION_RULE in prompt
    assert (
        'Never claim a reminder was set unless `set_reminder` returned status '
        '"scheduled".'
    ) in prompt
    assert (
        'When the user replies with a bare AM or PM choice (for example "AM" '
        'or "PM"), call `set_reminder` again with the same reminder message '
        "and the original when plus the chosen AM/PM"
    ) in prompt


def test_build_messages_passes_facts_into_system_prompt():
    now = datetime(2026, 12, 25, 8, 0)

    messages = build_messages(
        [], "what do you know about me?", now=now, facts=["timezone: IST"]
    )

    assert messages[0]["content"] == build_system_prompt(now, ["timezone: IST"])
    assert "- timezone: IST" in messages[0]["content"]


def test_build_system_prompt_requires_immediate_bare_day_reminder_call():
    prompt = build_system_prompt(datetime(2026, 12, 28, 18, 42))

    assert REMINDER_DIRECT_SCHEDULE_RULE in prompt
    assert "do NOT calculate the date yourself" in prompt
    assert "do NOT ask for confirmation" in prompt
    assert 'Call `set_reminder` immediately with when set to the bare' in prompt
    assert '"saturday" or "sat"' in prompt
    assert "09:00 AM" in prompt
    assert "tomorrow 18:42" in prompt
