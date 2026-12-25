# AGENTS

- `plan.md` is the authoritative master plan and phase order (Phases 1–6; Phase 6 is optional); work through phases sequentially. Phases 1–2 are implemented; Phases 3+ are not.
- Target runtime is Windows (HP Victus, RTX 4050, 6 GB VRAM). This agent's shell is Linux, so Windows-only APIs (`os.startfile()`, `win11toast`, `winsound`, `steam://rungameid/...`) cannot be run or verified here; keep code cross-platform unless a phase explicitly requires Windows.

## Commands

- Install: `python -m pip install -e ".[dev]"` (runtime dep `requests`, dev dep `pytest`; config in `pyproject.toml`).
- Tests: `python -m pytest`; single file `python -m pytest tests/test_client.py -q`; single test `python -m pytest tests/test_cli.py -k clear -q`. Tests must never hit the network or touch real OS processes/folders: fake `requests.Session`/client and monkeypatch `desktop`'s `_is_windows`, `_home_dir`, `os.startfile`, `subprocess` helpers.
- Run CLI: `python -m jarvis` (`--base-url`, `--model`, `--timeout`; env vars `JARVIS_BASE_URL`, `JARVIS_MODEL`, `JARVIS_TIMEOUT`).
- `llama-server` is managed by the user on `http://localhost:9931` running `Qwen3-4B-Q4_K_M.gguf` (needs `--jinja` for tool calls); do not start/stop it in tests. Process name killed by `launch_game` comes from `JARVIS_LLAMA_PROCESS` (default `llama.exe`; user may run `llama-server.exe`).

## Architecture

- `jarvis/prompt.py`: `PERSONA`, `build_system_prompt(now)` (includes `tool_prompt()` with tool aliases and the VRAM/game-stop rule), `build_messages(history, user_message)`; the system prompt with `datetime.now()` is rebuilt every turn and Phase 3 will append DB `facts` to it.
- `jarvis/client.py`: `JarvisClient.complete(messages, tools=None)` posts non-streaming to `/v1/chat/completions` and returns the assistant message dict (`content`, optional `tool_calls`); `chat()` is the text-only wrapper; all failures raise `JarvisError`; accepts injectable `session`.
- `jarvis/cli.py`: `run_turn(client, history, user_message)` runs the tool loop (max `MAX_TOOL_ROUNDS = 5` tool rounds, then one final completion without tools); tool exceptions become `{"error": ...}` tool messages; malformed tool calls produce error tool messages; `execute_tool` returning `stops_server=True` short-circuits to `GAME_SIGNOFF` and `run_cli` exits without another model call. `run_cli` owns history and `/clear`; `main()` parses args and builds the client.
- `jarvis/tools/desktop.py`: whitelist constants `FOLDER_NAMES`, `APP_TARGETS`, `GAME_URIS` and handlers; no arbitrary paths allowed in Phase 2, no hardcoded exe paths (Windows `cmd /c start "" <target>` for apps, `os.startfile` for folders/URIs; Linux/macOS `xdg-open`/`open` fallbacks). `launch_game` calls `stop_llama_server()` BEFORE opening the Steam URL (`taskkill /F /IM <name>` on Windows, `pkill -f <name>` elsewhere; non-zero result means "not running", do not block launch). `ToolError(message, stops_server=False)` signals failures; `stops_server=True` when the server may already be dead.
- `jarvis/tools/registry.py`: `TOOL_SPECS`, `tool_definitions()` (OpenAI function schemas with enums + `additionalProperties: false`), `execute_tool(name, arguments) -> ToolOutcome(content, ok, stops_server)`; parses JSON or dict arguments, validates required/unexpected args, resolves handler via `getattr(desktop, spec.handler_name)` (so tests can monkeypatch `desktop.<handler>`), never raises out of `execute_tool`.
- `jarvis/config.py`: defaults and env parsing. Phase 2 scope is only the 3 listed tools plus server stop (no file-editing tool).
- Planned persistence (Phase 3): single SQLite DB `jarvis.db` with `facts` (injected into every system prompt) and `reminders`; `APScheduler` + `win11toast` drive reminders independently of `llama-server`.
- 6 GB VRAM is the hard constraint: stop `llama-server` on game launch, pause it during local image generation, and keep wake word / STT / TTS on CPU.
