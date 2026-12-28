import json

import pytest

from shrewdy.tools import registry
from shrewdy.tools.desktop import ToolError
from shrewdy.tools.files import copy_file


def test_copy_file_copies_including_binary_and_creates_parent_dirs(tmp_path):
    source = tmp_path / "source.bin"
    source.write_bytes(b"\x00binary\xffcontent\n")
    destination = tmp_path / "nested" / "deep" / "copy.bin"

    result = copy_file(str(source), str(destination))

    assert destination.read_bytes() == source.read_bytes()
    assert result == {
        "status": "copied",
        "source": str(source),
        "destination": str(destination),
        "bytes_copied": len(source.read_bytes()),
        "overwritten": False,
    }
    # Metadata is preserved by shutil.copy2.
    assert int(destination.stat().st_mtime) == int(source.stat().st_mtime)


def test_copy_file_refuses_existing_destination_unless_overwrite_true(tmp_path):
    source = tmp_path / "source.txt"
    source.write_text("new contents", encoding="utf-8")
    destination = tmp_path / "destination.txt"
    destination.write_text("old contents", encoding="utf-8")

    with pytest.raises(ToolError, match="Destination already exists"):
        copy_file(str(source), str(destination))
    assert destination.read_text(encoding="utf-8") == "old contents"

    result = copy_file(str(source), str(destination), overwrite=True)

    assert result["status"] == "copied"
    assert result["overwritten"] is True
    assert destination.read_text(encoding="utf-8") == "new contents"


def test_copy_file_handles_missing_source_and_non_file_paths(tmp_path):
    destination = tmp_path / "dest.txt"

    with pytest.raises(ToolError, match="Source file not found"):
        copy_file(str(tmp_path / "missing.txt"), str(destination))

    source_dir = tmp_path / "folder"
    source_dir.mkdir()
    with pytest.raises(ToolError, match="Source path is not a file"):
        copy_file(str(source_dir), str(destination))

    source = tmp_path / "source.txt"
    source.write_text("data", encoding="utf-8")
    destination_dir = tmp_path / "existing-dir"
    destination_dir.mkdir()
    with pytest.raises(ToolError, match="Destination path is a directory"):
        copy_file(str(source), str(destination_dir), overwrite=True)


def test_copy_file_rejects_same_file_and_invalid_arguments(tmp_path):
    source = tmp_path / "source.txt"
    source.write_text("data", encoding="utf-8")

    with pytest.raises(ToolError, match="same file"):
        copy_file(str(source), str(source), overwrite=True)

    with pytest.raises(ToolError, match="source"):
        copy_file(" ", str(tmp_path / "dest.txt"))
    with pytest.raises(ToolError, match="destination"):
        copy_file(str(source), "")
    with pytest.raises(ToolError, match="overwrite"):
        copy_file(str(source), str(tmp_path / "dest.txt"), overwrite="yes")  # type: ignore[arg-type]


def test_copy_file_wraps_copy_errors(tmp_path):
    source = tmp_path / "source.txt"
    source.write_text("data", encoding="utf-8")
    parent_file = tmp_path / "not-a-dir"
    parent_file.write_text("blocker", encoding="utf-8")
    destination = parent_file / "dest.txt"

    with pytest.raises(ToolError, match="Could not copy"):
        copy_file(str(source), str(destination))


def test_copy_file_respects_expanduser(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    source = tmp_path / "home-source.txt"
    source.write_text("home data", encoding="utf-8")
    destination = tmp_path / "home-dest.txt"

    result = copy_file("~/home-source.txt", "~/home-dest.txt")

    assert result["destination"] == str(destination)
    assert destination.read_text(encoding="utf-8") == "home data"


def test_copy_file_registered_with_clear_description_and_tool_prompt():
    by_name = {
        item["function"]["name"]: item["function"]
        for item in registry.tool_definitions()
    }

    definition = by_name["copy_file"]
    description = definition["description"]
    assert "Copy a file or copy this file's contents into a new file" in description
    assert "without loading the file into context" in description
    parameters = definition["parameters"]
    assert parameters["required"] == ["source", "destination"]
    assert parameters["properties"]["source"]["type"] == "string"
    assert parameters["properties"]["destination"]["type"] == "string"
    assert parameters["properties"]["overwrite"]["type"] == "boolean"
    assert parameters["additionalProperties"] is False

    prompt = registry.tool_prompt()
    assert "copy_file(source, destination, overwrite=False)" in prompt
    assert "copy a file or copy this file's contents into a new file" in prompt


def test_execute_copy_file_through_registry(tmp_path):
    source = tmp_path / "source.txt"
    source.write_text("do not return this file body in context", encoding="utf-8")
    destination = tmp_path / "nested" / "dest.txt"

    outcome = registry.execute_tool(
        "copy_file", {"source": str(source), "destination": str(destination)}
    )

    assert outcome.ok is True
    payload = json.loads(outcome.content)
    assert payload["status"] == "copied"
    assert payload["source"] == str(source)
    assert payload["destination"] == str(destination)
    assert "do not return this file body in context" not in outcome.content
    assert destination.read_text(encoding="utf-8") == source.read_text(encoding="utf-8")

    conflict = registry.execute_tool(
        "copy_file", {"source": str(source), "destination": str(destination)}
    )
    assert conflict.ok is False
    assert "Destination already exists" in json.loads(conflict.content)["error"]

    replaced = registry.execute_tool(
        "copy_file",
        {
            "source": str(source),
            "destination": str(destination),
            "overwrite": True,
        },
    )
    assert replaced.ok is True
    assert json.loads(replaced.content)["overwritten"] is True
