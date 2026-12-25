# AGENTS

- `plan.md` is the authoritative master plan and phase order (Phases 1–6; Phase 6 is optional); work through phases sequentially. Phase 1 (text CLI, persona, live date/time) is implemented; Phases 2+ are not.
- Target runtime is Windows (HP Victus, RTX 4050, 6 GB VRAM). This agent's shell is Linux, so Windows-only APIs (`os.startfile()`, `win11toast`, `winsound`, `steam://rungameid/...`) cannot be run or verified here; keep code cross-platform unless a phase explicitly requires Windows.

## Commands

- Install: `python -m pip install -e ".[dev]"` (runtime dep `requests`, dev dep `pytest`; config in `pyproject.toml`).
- Tests: `python -m pytest`; single file `python -m pytest tests/test_client.py -q`; single test `python -m pytest tests/test_cli.py -k clear -q`. Tests must never hit the network: fake `requests.Session` or pass a fake client.
- Run CLI: `python -m jarvis` (`--base-url`, `--model`, `--timeout`; env vars `JARVIS_BASE_URL`, `JARVIS_MODEL`, `JARVIS_TIMEOUT`).
- `llama-server` is managed by the user on `http://localhost:9931` running `Qwen3-4B-Q4_K_M.gguf`; do not start/stop it in tests.

## Architecture

- `jarvis/prompt.py`: `PERSONA`, `build_system_prompt(now)`, `build_messages(history, user_message)`; the system prompt (with `datetime.now()`) is rebuilt on every turn and later phases will append DB `facts` to it.
- `jarvis/client.py`: `JarvisClient.chat(messages)` posts to `/v1/chat/completions` and wraps connection/HTTP/shape failures in `JarvisError`; accepts an injectable `session`.
- `jarvis/cli.py`: `run_cli(client, ...)` owns conversation history and the REPL (`exit`/`quit`, `/clear`); `main()` parses args and constructs the client.
- `jarvis/config.py`: defaults and env parsing. `jarvis/tools/` is reserved for Phase 2 `tool_calls` tools (first three: `open_folder()`, `launch_app()`, `launch_game()`).
- Planned persistence: single SQLite DB `jarvis.db` with `facts` (injected into every system prompt) and `reminders`; `APScheduler` + `win11toast` drive reminders independently of `llama-server`.
- 6 GB VRAM is the hard constraint: stop `llama-server` on game launch, pause it during local image generation, and keep wake word / STT / TTS on CPU.
