from __future__ import annotations

from typing import Any

from ..facts import FactError, FactStore
from .desktop import ToolError


def remember_fact(store: FactStore, *, key: object, value: object) -> dict[str, Any]:
    try:
        fact = store.remember(key, value)
    except FactError as exc:
        raise ToolError(str(exc)) from exc
    return {"status": "remembered", "key": fact.key, "value": fact.value}


def forget_fact(store: FactStore, *, key: object) -> dict[str, Any]:
    try:
        removed = store.forget(key)
    except FactError as exc:
        raise ToolError(str(exc)) from exc
    if removed is None:
        raise ToolError(f"No fact is stored under key '{key}'.")
    return {"status": "forgotten", "key": removed}
