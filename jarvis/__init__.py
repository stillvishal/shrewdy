"""Jarvis: a local, tool-capable personal assistant."""

from typing import Any

__all__ = ["JarvisClient", "JarvisError", "build_messages", "build_system_prompt"]


def __getattr__(name: str) -> Any:
    # Lazy so lightweight entry points such as the reminder daemon do not load
    # the HTTP client or desktop tool registry just by importing the package.
    if name in {"JarvisClient", "JarvisError"}:
        from . import client

        return getattr(client, name)
    if name in {"build_messages", "build_system_prompt"}:
        from . import prompt

        return getattr(prompt, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
