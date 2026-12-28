import json

import pytest

from shrewdy.tools import desktop, registry
from shrewdy.tools.desktop import ToolError


def test_tool_definitions_expose_allowlists():
    definitions = registry.tool_definitions()

    assert [item["function"]["name"] for item in definitions] == [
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
    assert all(item["type"] == "function" for item in definitions)

    by_name = {item["function"]["name"]: item["function"] for item in definitions}
    assert by_name["open_folder"]["parameters"]["properties"]["folder"]["enum"] == [
        "desktop",
        "documents",
        "downloads",
    ]
    app_parameter = by_name["launch_app"]["parameters"]["properties"]["app"]
    assert app_parameter["type"] == "string"
    assert "enum" not in app_parameter
    assert "enum" not in json.dumps(by_name["launch_app"]["parameters"])
    assert by_name["launch_game"]["parameters"]["properties"]["game"]["enum"] == [
        "apex",
        "dota2",
    ]
    for name, definition in by_name.items():
        assert definition["parameters"]["additionalProperties"] is False
        if name != "list_reminders":
            assert definition["parameters"]["required"]


def test_tool_definitions_expose_phase_three_tools():
    by_name = {
        item["function"]["name"]: item["function"]
        for item in registry.tool_definitions()
    }

    remember_description = by_name["remember_fact"]["description"]
    assert (
        "REQUIRED whenever the user says 'remember', 'note that', "
        "'my favorite', or shares a personal fact to keep across sessions. "
        "Saves permanently to SQLite."
    ) in remember_description
    prompt = registry.tool_prompt()
    assert "REQUIRED whenever the user says 'remember', 'note that'" in prompt
    assert "Saves permanently to SQLite" not in prompt
    assert "saves permanently to SQLite" in prompt
    assert "call remember_fact first, then set_reminder" in prompt

    set_reminder_description = by_name["set_reminder"]["description"]
    assert "when='<day>'" in set_reminder_description
    assert "default 09:00 AM" in set_reminder_description
    assert "call this immediately" in set_reminder_description
    when_description = by_name["set_reminder"]["parameters"]["properties"]["when"][
        "description"
    ]
    assert "saturday" in when_description
    assert "sat" in when_description
    assert "tomorrow 18:42" in when_description
    assert "retry once with a valid format" in prompt
    assert "do NOT calculate the date yourself" in prompt

    remember = by_name["remember_fact"]["parameters"]
    assert remember["required"] == ["key", "value"]
    assert remember["properties"]["key"]["type"] == "string"
    assert remember["properties"]["value"]["type"] == "string"
    assert by_name["forget_fact"]["parameters"]["required"] == ["key"]

    set_reminder = by_name["set_reminder"]["parameters"]
    assert set_reminder["required"] == ["message", "when"]
    assert set_reminder["properties"]["when"]["type"] == "string"

    assert by_name["list_reminders"]["parameters"]["properties"] == {}
    cancel = by_name["cancel_reminder"]["parameters"]
    assert cancel["required"] == ["id"]
    assert cancel["properties"]["id"]["type"] == "integer"
    assert cancel["properties"]["id"]["minimum"] == 1


def test_tool_prompt_mentions_tools_aliases_and_vram_rule():
    prompt = registry.tool_prompt()

    for token in (
        "open_folder",
        "launch_app",
        "launch_game",
        "remember_fact",
        "forget_fact",
        "set_reminder",
        "list_reminders",
        "cancel_reminder",
        "read_pdf_notes",
        "create_pdf",
        "copy_file",
        "explicitly asks",
        "apex",
        "dota2",
        "chrome",
        "spotify",
        "6 GB VRAM",
        "stops llama-server",
    ):
        assert token in prompt


def test_execute_tool_parses_json_arguments_and_calls_handler(monkeypatch):
    received = {}

    def fake_open_folder(folder):
        received["folder"] = folder
        return {"status": "opened", "folder": folder}

    monkeypatch.setattr(desktop, "open_folder", fake_open_folder)

    outcome = registry.execute_tool("open_folder", '{"folder": "downloads"}')

    assert outcome.ok is True
    assert outcome.stops_server is False
    assert received == {"folder": "downloads"}
    assert json.loads(outcome.content) == {"status": "opened", "folder": "downloads"}


def test_close_app_registered_with_clear_description_and_prompt():
    by_name = {
        item["function"]["name"]: item["function"]
        for item in registry.tool_definitions()
    }

    close = by_name["close_app"]
    description = close["description"]
    assert "close, quit, exit, or kill a running app" in description
    assert "do NOT use launch_app for closing" in description
    parameters = close["parameters"]
    assert parameters["required"] == ["app_name"]
    assert parameters["properties"]["app_name"]["type"] == "string"
    assert parameters["additionalProperties"] is False

    prompt = registry.tool_prompt()
    assert "close_app(app_name)" in prompt
    assert "do NOT use launch_app for closing" in prompt


def test_execute_close_app_calls_handler(monkeypatch):
    received = {}

    def fake_close_app(app_name):
        received["app_name"] = app_name
        return {"status": "closed", "app": app_name, "process": "Spotify.exe"}

    monkeypatch.setattr(desktop, "close_app", fake_close_app)

    outcome = registry.execute_tool("close_app", {"app_name": "Spotify"})

    assert outcome.ok is True
    assert outcome.stops_server is False
    assert received == {"app_name": "Spotify"}
    assert json.loads(outcome.content) == {
        "status": "closed",
        "app": "Spotify",
        "process": "Spotify.exe",
    }


def test_execute_tool_accepts_dict_arguments(monkeypatch):
    monkeypatch.setattr(
        desktop, "launch_app", lambda app: {"status": "launched", "app": app}
    )

    outcome = registry.execute_tool("launch_app", {"app": "notepad"})

    assert outcome.ok is True
    assert json.loads(outcome.content) == {"status": "launched", "app": "notepad"}


def test_execute_launch_game_marks_stops_server(monkeypatch):
    monkeypatch.setattr(
        desktop,
        "launch_game",
        lambda game: {"status": "launched", "game": game},
    )

    outcome = registry.execute_tool("launch_game", {"game": "apex"})

    assert outcome.ok is True
    assert outcome.stops_server is True


def test_execute_tool_unknown_tool_returns_error():
    outcome = registry.execute_tool("format_disk", "{}")

    assert outcome.ok is False
    assert outcome.stops_server is False
    error = json.loads(outcome.content)["error"]
    assert "Unknown tool 'format_disk'" in error
    assert "open_folder" in error


@pytest.mark.parametrize(
    ("arguments", "fragment"),
    [
        ("{not json", "not valid JSON"),
        ("[1, 2]", "JSON object"),
        (42, "JSON object"),
        ({}, "Missing required argument"),
        ({"folder": "downloads", "extra": 1}, "Unexpected argument"),
    ],
)
def test_execute_tool_argument_errors_are_returned(arguments, fragment, monkeypatch):
    called = []
    monkeypatch.setattr(
        desktop,
        "open_folder",
        lambda **kwargs: called.append(kwargs) or {"status": "opened"},
    )

    outcome = registry.execute_tool("open_folder", arguments)

    assert outcome.ok is False
    assert outcome.stops_server is False
    assert fragment in json.loads(outcome.content)["error"]
    assert called == []


def test_execute_tool_converts_tool_error_to_error_content(monkeypatch):
    def failing(app):
        raise ToolError("Unknown app 'nope'. Allowed apps: chrome, spotify.")

    monkeypatch.setattr(desktop, "launch_app", failing)

    outcome = registry.execute_tool("launch_app", {"app": "nope"})

    assert outcome.ok is False
    assert outcome.stops_server is False
    assert json.loads(outcome.content) == {
        "error": "Unknown app 'nope'. Allowed apps: chrome, spotify."
    }


def test_execute_tool_propagates_tool_error_stops_server_flag(monkeypatch):
    def failing(game):
        raise ToolError("server already stopped", stops_server=True)

    monkeypatch.setattr(desktop, "launch_game", failing)

    outcome = registry.execute_tool("launch_game", {"game": "apex"})

    assert outcome.ok is False
    assert outcome.stops_server is True


def test_execute_tool_converts_unexpected_exception(monkeypatch):
    def exploding(app):
        raise OSError("boom")

    monkeypatch.setattr(desktop, "launch_app", exploding)

    outcome = registry.execute_tool("launch_app", {"app": "chrome"})

    assert outcome.ok is False
    assert outcome.stops_server is False
    assert "OSError: boom" in json.loads(outcome.content)["error"]


def test_execute_tool_without_services_reports_missing_storage():
    fact_outcome = registry.execute_tool(
        "remember_fact", {"key": "role", "value": "engineer"}
    )
    reminder_outcome = registry.execute_tool(
        "set_reminder", {"message": "stretch", "when": "+15m"}
    )
    list_outcome = registry.execute_tool("list_reminders", {})

    assert fact_outcome.ok is False
    assert json.loads(fact_outcome.content) == {
        "error": "Fact storage is not available."
    }
    assert reminder_outcome.ok is False
    assert json.loads(reminder_outcome.content) == {
        "error": "Reminder storage is not available."
    }
    assert list_outcome.ok is False
    assert "Reminder storage is not available." in json.loads(list_outcome.content)[
        "error"
    ]


def test_execute_tool_non_string_name_is_unknown():
    outcome = registry.execute_tool(None, {})

    assert outcome.ok is False
    assert "Unknown tool" in json.loads(outcome.content)["error"]


def test_execute_launch_game_in_cloud_mode_skips_server_stop_and_signoff(
    monkeypatch,
):
    from types import SimpleNamespace

    calls = []

    def fake_launch_game(game, *, stop_server=True):
        calls.append((game, stop_server))
        return {"status": "launched", "game": game}

    monkeypatch.setattr(desktop, "launch_game", fake_launch_game)
    services = SimpleNamespace(
        settings=SimpleNamespace(backend_mode=lambda: "cloud")
    )

    outcome = registry.execute_tool(
        "launch_game", {"game": "apex"}, services=services
    )

    assert outcome.ok is True
    assert outcome.stops_server is False
    assert calls == [("apex", False)]
