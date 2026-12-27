import pytest

from jarvis.thinking import should_enable_thinking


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
        "remind me to stretch at 4pm",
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
    if text.startswith(("open", "create", "remind")):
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
