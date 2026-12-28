"""Shared exception type for voice components."""

from __future__ import annotations


class VoiceError(RuntimeError):
    """Raised when a voice component cannot load or operate."""
