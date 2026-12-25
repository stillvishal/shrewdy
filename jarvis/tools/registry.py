from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from . import desktop
from .desktop import FOLDER_NAMES, GAME_URIS, ToolError


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]
    handler_name: str
    stops_server: bool = False


@dataclass(frozen=True)
class ToolOutcome:
    content: str
    ok: bool
    stops_server: bool = False


def _alias_schema(kind: str, choices: dict[str, str], description: str) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            kind: {
                "type": "string",
                "enum": sorted(choices),
                "description": description,
            }
        },
        "required": [kind],
        "additionalProperties": False,
    }


TOOL_SPECS: dict[str, ToolSpec] = {
    "open_folder": ToolSpec(
        name="open_folder",
        description="Open one of the user's whitelisted folders in the file manager.",
        parameters=_alias_schema(
            "folder", FOLDER_NAMES, "Whitelisted folder alias to open."
        ),
        handler_name="open_folder",
    ),
    "launch_app": ToolSpec(
        name="launch_app",
        description=(
            "Launch any installed desktop app by name (checks the app cache, PATH, "
            "and Windows Start Menu shortcuts)."
        ),
        parameters={
            "type": "object",
            "properties": {
                "app": {
                    "type": "string",
                    "description": "App name or executable to launch, e.g. chrome or spotify.",
                }
            },
            "required": ["app"],
            "additionalProperties": False,
        },
        handler_name="launch_app",
    ),
    "launch_game": ToolSpec(
        name="launch_game",
        description=(
            "Stop llama-server to free GPU VRAM, then launch a whitelisted game via Steam."
        ),
        parameters=_alias_schema(
            "game", GAME_URIS, "Whitelisted game alias to launch."
        ),
        handler_name="launch_game",
        stops_server=True,
    ),
}


def tool_definitions() -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": spec.name,
                "description": spec.description,
                "parameters": spec.parameters,
            },
        }
        for spec in TOOL_SPECS.values()
    ]


def tool_prompt() -> str:
    folders = ", ".join(sorted(FOLDER_NAMES))
    games = ", ".join(sorted(GAME_URIS))
    return (
        "Available tools:\n"
        f"- open_folder(folder): open a whitelisted folder ({folders}).\n"
        "- launch_app(app): launch any installed app by name (searches the app cache, "
        "PATH, and Windows Start Menu shortcuts), e.g. chrome or spotify.\n"
        f"- launch_game(game): launch a game ({games}).\n"
        "Use these tools when the user asks. open_folder and launch_game accept only "
        "the listed aliases. launch_game stops llama-server first to free the GPU's "
        "6 GB VRAM for the game; Jarvis goes offline while the game runs."
    )


def _parse_arguments(arguments: Any) -> dict[str, Any]:
    if isinstance(arguments, dict):
        return arguments
    if arguments is None or arguments == "":
        return {}
    if isinstance(arguments, str):
        try:
            parsed = json.loads(arguments)
        except json.JSONDecodeError as exc:
            raise ToolError(f"Tool arguments were not valid JSON: {exc}") from exc
        if not isinstance(parsed, dict):
            raise ToolError("Tool arguments must be a JSON object.")
        return parsed
    raise ToolError("Tool arguments must be a JSON object.")


def _validate_arguments(spec: ToolSpec, arguments: dict[str, Any]) -> None:
    required = spec.parameters.get("required", [])
    properties = spec.parameters.get("properties", {})
    missing = [name for name in required if name not in arguments]
    if missing:
        raise ToolError(
            f"Missing required argument(s) for {spec.name}: {', '.join(missing)}."
        )
    unexpected = [name for name in arguments if name not in properties]
    if unexpected:
        raise ToolError(
            f"Unexpected argument(s) for {spec.name}: {', '.join(unexpected)}."
        )


def _error_outcome(message: str, *, stops_server: bool = False) -> ToolOutcome:
    return ToolOutcome(
        content=json.dumps({"error": message}, ensure_ascii=False),
        ok=False,
        stops_server=stops_server,
    )


def execute_tool(name: Any, arguments: Any) -> ToolOutcome:
    spec = TOOL_SPECS.get(name) if isinstance(name, str) else None
    if spec is None:
        available = ", ".join(TOOL_SPECS)
        return _error_outcome(
            f"Unknown tool '{name}'. Available tools: {available}."
        )

    try:
        parsed = _parse_arguments(arguments)
        _validate_arguments(spec, parsed)
        handler = getattr(desktop, spec.handler_name)
        result = handler(**parsed)
    except ToolError as exc:
        return _error_outcome(str(exc), stops_server=exc.stops_server)
    except Exception as exc:
        return _error_outcome(f"{type(exc).__name__}: {exc}")

    if not isinstance(result, dict):
        result = {"result": result}
    return ToolOutcome(
        content=json.dumps(result, ensure_ascii=False),
        ok=True,
        stops_server=spec.stops_server,
    )
