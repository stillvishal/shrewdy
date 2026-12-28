from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

from .desktop import ToolError


def _normalize_path(value: object, argument_name: str) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise ToolError(f"{argument_name} must be a non-empty file path string.")
    return Path(value.strip()).expanduser()


def copy_file(
    source: str, destination: str, overwrite: bool = False
) -> dict[str, Any]:
    """Copy a file's contents directly on disk to a new file."""
    source_path = _normalize_path(source, "source")
    destination_path = _normalize_path(destination, "destination")
    if not isinstance(overwrite, bool):
        raise ToolError("overwrite must be a boolean.")

    if not source_path.exists():
        raise ToolError(f"Source file not found: {source_path}")
    if not source_path.is_file():
        raise ToolError(f"Source path is not a file: {source_path}")

    destination_exists = destination_path.exists() or destination_path.is_symlink()
    if destination_path.exists() and destination_path.is_dir():
        raise ToolError(
            f"Destination path is a directory, not a file: {destination_path}"
        )
    if destination_exists:
        try:
            if source_path.samefile(destination_path):
                raise ToolError("Source and destination are the same file.")
        except OSError:
            pass
        if not overwrite:
            raise ToolError(
                f"Destination already exists: {destination_path}. "
                "Set overwrite=true to replace it."
            )

    try:
        destination_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source_path, destination_path)
    except OSError as exc:
        raise ToolError(
            f"Could not copy {source_path} to {destination_path}: {exc}"
        ) from exc

    return {
        "status": "copied",
        "source": str(source_path),
        "destination": str(destination_path),
        "bytes_copied": source_path.stat().st_size,
        "overwritten": destination_exists,
    }
