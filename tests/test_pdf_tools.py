import json

import pymupdf
import pytest

from shrewdy.tools import registry
from shrewdy.tools.desktop import ToolError
from shrewdy.tools.pdf import create_pdf, read_pdf_notes


def test_create_pdf_writes_file_and_read_pdf_extracts_text(tmp_path):
    output = tmp_path / "nested" / "notes.pdf"

    created = create_pdf(str(output), "Weekly Notes", "First paragraph.\nSecond line.")

    assert created == {
        "status": "created",
        "path": str(output),
        "title": "Weekly Notes",
        "pages": 1,
    }
    assert output.exists()
    assert output.read_bytes().startswith(b"%PDF")

    extracted = read_pdf_notes(str(output))

    assert extracted["status"] == "read"
    assert extracted["path"] == str(output)
    assert extracted["page_count"] == 1
    assert extracted["pages"][0]["page"] == 1
    assert "Weekly Notes" in extracted["pages"][0]["text"]
    assert "First paragraph." in extracted["pages"][0]["text"]
    assert "Second line." in extracted["pages"][0]["text"]
    assert extracted["text"] == extracted["pages"][0]["text"]


def test_read_pdf_extracts_clean_text_page_by_page(tmp_path):
    path = tmp_path / "two-pages.pdf"
    document = pymupdf.open()
    first = document.new_page()
    first.insert_text((72, 72), "First page alpha")
    second = document.new_page()
    second.insert_text((72, 72), "Second page beta")
    document.save(str(path))
    document.close()

    extracted = read_pdf_notes(str(path))

    assert extracted["page_count"] == 2
    assert [page["page"] for page in extracted["pages"]] == [1, 2]
    assert "First page alpha" in extracted["pages"][0]["text"]
    assert "Second page beta" in extracted["pages"][1]["text"]
    assert "First page alpha" in extracted["text"]
    assert "Second page beta" in extracted["text"]


def test_create_pdf_rejects_invalid_arguments(tmp_path):
    with pytest.raises(ToolError, match="output_path"):
        create_pdf(" ", "Title", "Body")
    with pytest.raises(ToolError, match="title"):
        create_pdf(str(tmp_path / "out.pdf"), " ", "Body")
    with pytest.raises(ToolError, match="content"):
        create_pdf(str(tmp_path / "out.pdf"), "Title", None)  # type: ignore[arg-type]


def test_read_pdf_rejects_missing_and_non_file_paths(tmp_path):
    with pytest.raises(ToolError, match="path"):
        read_pdf_notes(" ")
    with pytest.raises(ToolError, match="not found"):
        read_pdf_notes(str(tmp_path / "missing.pdf"))
    with pytest.raises(ToolError, match="not a file"):
        read_pdf_notes(str(tmp_path))
    bad = tmp_path / "not-a-pdf.pdf"
    bad.write_text("not really a pdf", encoding="utf-8")
    with pytest.raises(ToolError, match="Could not open PDF"):
        read_pdf_notes(str(bad))


def test_pdf_tools_are_registered_and_callable_through_registry(tmp_path):
    definitions = {
        item["function"]["name"]: item["function"]
        for item in registry.tool_definitions()
    }
    assert definitions["read_pdf_notes"]["parameters"]["required"] == ["path"]
    assert definitions["create_pdf"]["parameters"]["required"] == [
        "output_path",
        "title",
        "content",
    ]
    assert "read_pdf_notes" in registry.tool_prompt()
    assert "create_pdf" in registry.tool_prompt()

    output = tmp_path / "registry.pdf"
    created = registry.execute_tool(
        "create_pdf",
        {"output_path": str(output), "title": "Registry", "content": "Tool body"},
    )
    read = registry.execute_tool("read_pdf_notes", {"path": str(output)})

    assert created.ok is True
    assert json.loads(created.content)["status"] == "created"
    assert read.ok is True
    payload = json.loads(read.content)
    assert payload["page_count"] == 1
    assert "Tool body" in payload["text"]
