# Jarvis

Local AI assistant powered by `llama-server`. Phase 1 is a text CLI with a Jarvis persona and live date/time awareness; Phase 2 adds whitelisted desktop tools with tool calling and a VRAM safety switch for games.

## Prerequisites

Python 3.10+ and `llama-server` running on port 9931 with tool calling enabled (`--jinja`), for example:

```powershell
llama-server -m "D:\torrent\Qwen3-4B-Q4_K_M.gguf" --port 9931 --jinja
```

## Setup

```sh
python -m pip install -e ".[dev]"
```

## Run

```sh
python -m jarvis
```

Options: `--base-url` (default `http://localhost:9931`), `--model` (default `Qwen3-4B-Q4_K_M`), `--timeout` (default `60`). Equivalent env vars: `JARVIS_BASE_URL`, `JARVIS_MODEL`, `JARVIS_TIMEOUT`.

`JARVIS_LLAMA_PROCESS` sets the process killed before launching a game (default `llama.exe`; set to `llama-server.exe` if you start `llama-server` directly).

In the CLI: `exit`/`quit` to leave, `/clear` to reset conversation history.

## Tools (Phase 2)

Only these whitelisted aliases are accepted:

- `open_folder(folder)`: `desktop`, `documents`, `downloads`
- `launch_app(app)`: `chrome`, `spotify`
- `launch_game(game)`: `apex` (Steam 1172470), `dota2` (Steam 570)

`launch_game` kills the configured llama process first to free VRAM, launches the game via its `steam://rungameid/...` URL, then prints a canned sign-off and exits the CLI without calling the model again. Tool calls run automatically, up to 5 tool rounds per user turn; tool errors are returned to the model as error results so it can explain them.

## Tests

```sh
python -m pytest
```
