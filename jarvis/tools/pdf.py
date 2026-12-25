from __future__ import annotations

import re
from pathlib import Path
from typing import Any

try:
    import pymupdf as fitz
except ImportError:  # pragma: no cover - older PyMuPDF releases only expose fitz
    import fitz  # type: ignore[no-redef]

from fpdf import FPDF

from .desktop import ToolError

_UNICODE_REPLACEMENTS = {
    "\u2018": "'",
    "\u2019": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\u2013": "-",
    "\u2014": "-",
    "\u2026": "...",
    "\u00a0": " ",
}


def _latin1_safe(text: str) -> str:
    translated = text.translate(str.maketrans(_UNICODE_REPLACEMENTS))
    return translated.encode("latin-1", errors="replace").decode("latin-1")


def _clean_page_text(text: str) -> str:
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [line.rstrip() for line in normalized.split("\n")]
    cleaned = "\n".join(lines)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def _normalize_path(path: object) -> Path:
    if not isinstance(path, str) or not path.strip():
        raise ToolError("path must be a non-empty file path string.")
    return Path(path.strip()).expanduser()


def read_pdf_notes(path: str) -> dict[str, Any]:
    """Extract clean text page-by-page from a PDF using PyMuPDF."""
    resolved = _normalize_path(path)
    if not resolved.exists():
        raise ToolError(f"PDF file not found: {resolved}")
    if not resolved.is_file():
        raise ToolError(f"PDF path is not a file: {resolved}")

    try:
        document = fitz.open(str(resolved))
    except Exception as exc:
        raise ToolError(f"Could not open PDF at {resolved}: {exc}") from exc

    try:
        if getattr(document, "needs_pass", False):
            raise ToolError(f"PDF at {resolved} is password-protected.")
        pages: list[dict[str, Any]] = []
        for page_number, page in enumerate(document, start=1):
            raw_text = page.get_text("text", sort=True) or ""
            pages.append(
                {"page": page_number, "text": _clean_page_text(raw_text)}
            )
    except ToolError:
        raise
    except Exception as exc:
        raise ToolError(f"Could not read PDF at {resolved}: {exc}") from exc
    finally:
        close = getattr(document, "close", None)
        if callable(close):
            close()

    full_text = "\n\n".join(
        page["text"] for page in pages if page["text"]
    )
    return {
        "status": "read",
        "path": str(resolved),
        "page_count": len(pages),
        "pages": pages,
        "text": full_text,
    }


def create_pdf(output_path: str, title: str, content: str) -> dict[str, Any]:
    """Create a simple plain-text PDF using fpdf2."""
    if not isinstance(output_path, str) or not output_path.strip():
        raise ToolError("output_path must be a non-empty file path string.")
    if not isinstance(title, str) or not title.strip():
        raise ToolError("title must be a non-empty string.")
    if not isinstance(content, str):
        raise ToolError("content must be a string.")

    destination = Path(output_path.strip()).expanduser()
    if not destination.suffix:
        destination = destination.with_suffix(".pdf")

    safe_title = _latin1_safe(title.strip())
    safe_content = _latin1_safe(content)

    try:
        destination.parent.mkdir(parents=True, exist_ok=True)
        pdf = FPDF()
        pdf.set_auto_page_break(auto=True, margin=15)
        pdf.set_title(safe_title)
        pdf.add_page()
        pdf.set_font("Helvetica", "B", 16)
        pdf.multi_cell(0, 10, safe_title, align="C")
        pdf.ln(4)
        if safe_content.strip():
            pdf.set_font("Helvetica", size=11)
            pdf.multi_cell(0, 6, safe_content)
        pdf.output(str(destination))
        page_count = pdf.page_no()
    except OSError as exc:
        raise ToolError(
            f"Could not write PDF to {destination}: {exc}"
        ) from exc
    except Exception as exc:
        raise ToolError(f"Could not create PDF at {destination}: {exc}") from exc

    return {
        "status": "created",
        "path": str(destination),
        "title": title.strip(),
        "pages": page_count,
    }
