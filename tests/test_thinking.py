import pytest

from shrewdy.thinking import (
    normalize_think_mode,
    resolve_enable_thinking,
    should_enable_thinking,
)


@pytest.mark.parametrize(
    "text",
    [
        "hi",
        "hello",
        "hey",
        "bye",
        "thanks",
        "what time is it",
        "list reminders",
        "cancel reminder 3",
        "remember that my favorite color is blue",
        "forget my favorite color",
        "remember the algorithm",
    ],
)
def test_simple_greetings_and_direct_commands_skip_thinking(text):
    assert should_enable_thinking(text) is False


@pytest.mark.parametrize(
    "text",
    [
        "open chrome",
        "open python",
        "launch spotify",
        "create a pdf titled Weekly Notes",
        "make pdf of my notes",
        "read pdf notes.pdf",
        "save this to my notes",
        r"create a pdf at C:\Users\Vishal\Desktop\test_notes2.pdf",
        r"write this to Desktop\notes.txt",
        "read /tmp/test_notes.pdf",
        "open ~/notes.txt",
        "read ./docs/notes.md",
    ],
)
def test_tool_and_action_requests_enable_thinking(text):
    assert should_enable_thinking(text) is True


@pytest.mark.parametrize(
    "text",
    [
        "remind me on Friday at 5pm to push code",
        "remind me on sat to install just cause",
        "remind me to stretch at 4pm",
        "remind me to call mom at 5pm",
        "set a reminder for 12 30",
        "set a reminder tomorrow 7:15 to review notes",
    ],
)
def test_simple_single_tool_reminder_commands_skip_thinking(text):
    assert should_enable_thinking(text) is False


@pytest.mark.parametrize(
    "text",
    [
        "remember that my favorite color is blue and remind me to stretch in an hour",
        "remind me to stretch in an hour and remember that my favorite color is blue",
        "remind me at 5pm and open chrome",
        "remind me to call mom and explain why the sky is blue",
    ],
)
def test_chained_reminder_commands_enable_thinking(text):
    assert should_enable_thinking(text) is True


@pytest.mark.parametrize(
    "text",
    [
        "solve 2x + 3 = 7",
        "prove that sqrt(2) is irrational",
        "derive the quadratic formula",
        "explain how attention works",
        "debug this function",
        "why is the sky blue",
        "how does a transformer work",
        "compare TCP and UDP",
        "what is the tradeoff between speed and memory",
        "plan my week",
        "design a cache",
        "describe the architecture",
        "find a sorting algorithm",
        "analyze the complexity",
        "evaluate this integral",
        "solve the equation",
        "show the steps step by step",
        "write code for a parser",
        "fix this python script",
        "optimize this sql query",
        "refactor this function",
    ],
)
def test_reasoning_keywords_enable_thinking(text):
    assert should_enable_thinking(text) is True


@pytest.mark.parametrize(
    "text",
    [
        "btree",
        "quicksort",
        "CAP theorem",
        "what is a btree",
        "hash table",
        "dynamic programming",
        "binary search",
        "TCP protocol",
    ],
)
def test_short_bare_technical_and_concept_queries_enable_thinking(text):
    assert should_enable_thinking(text) is True


@pytest.mark.parametrize(
    "text",
    [
        "banana",
        "open chrome",
        "remember the algorithm",
        "list reminders",
        "remind me to call mom at 5pm",
        "create a pdf titled Notes",
    ],
)
def test_technical_query_rule_does_not_break_simple_or_action_routing(text):
    if text.startswith(("open", "create")):
        assert should_enable_thinking(text) is True
    else:
        assert should_enable_thinking(text) is False


def test_long_prompts_enable_thinking_at_word_threshold():
    seventeen_words = " ".join(["banana"] * 17)
    eighteen_words = " ".join(["banana"] * 18)

    assert should_enable_thinking(seventeen_words) is False
    assert should_enable_thinking(eighteen_words) is True


def test_empty_text_does_not_enable_thinking():
    assert should_enable_thinking("") is False
    assert should_enable_thinking("   ") is False


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (None, None),
        ("", None),
        ("auto", None),
        ("NULL", None),
        (True, True),
        ("on", True),
        ("true", True),
        ("1", True),
        (False, False),
        ("off", False),
        ("FALSE", False),
        ("0", False),
    ],
)
def test_normalize_think_mode_maps_three_states(raw, expected):
    assert normalize_think_mode(raw) is expected


def test_normalize_think_mode_rejects_unknown_values():
    with pytest.raises(ValueError, match="auto.*on.*off"):
        normalize_think_mode("sometimes")


@pytest.mark.parametrize(
    ("message", "think", "expected"),
    [
        ("hello", None, False),
        ("explain how attention works", None, True),
        ("hello", True, True),
        ("explain how attention works", False, False),
    ],
)
def test_resolve_enable_thinking_applies_auto_on_off(message, think, expected):
    assert resolve_enable_thinking(message, think) is expected


def test_multi_step_tool_prompt_auto_enables_thinking():
    assert (
        should_enable_thinking(
            "Remember that my favorite color is blue and remind me to stretch in an hour"
        )
        is True
    )
