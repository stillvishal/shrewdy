# Jarvis

Local AI assistant powered by `llama-server`. Phase 1 is a text CLI with a Jarvis persona and live date/time awareness; Phase 2 adds whitelisted desktop tools with tool calling and a VRAM safety switch for games; Phase 3 adds persistent facts in SQLite and one-off reminders delivered by a standalone daemon.

## Prerequisites

Python 3.10+ and `llama-server` on port 9931 with tool calling enabled (`--jinja`). Always use the RTX 4050 (6 GB VRAM) flags so the model does not spill out of VRAM:

```powershell
llama-server -m "D:\torrent\Qwen3-4B-Q4_K_M.gguf" --port 9931 --host 0.0.0.0 --jinja -ngl 99 -fa on -c 8192
```

`-ngl 99` offloads all layers to the GPU, `-fa on` enables Flash Attention, and `-c 8192` caps the context size. Keep `-ngl 99 -fa on -c 8192` in every `llama-server` launch.

## Setup

```sh
python -m pip install -e ".[dev]"
```

Runtime dependencies are `requests`, `APScheduler>=3.10,<4`, and `win11toast` on Windows.

## Run

### One-step launch on Windows

From the project root, run or double-click:

```bat
scripts\start-jarvis.bat
```

The script:

1. Opens `llama-server` in its own window titled `Jarvis llama-server` using `-m "D:\torrent\Qwen3-4B-Q4_K_M.gguf" --port 9931 --host 0.0.0.0 --jinja -ngl 99 -fa on -c 8192` (edit `LLAMA_MODEL` in the script if your GGUF is elsewhere).
2. Waits 8 seconds for the model to load.
3. Runs `python -m jarvis` from the project directory.
4. When Jarvis exits—normally or after `launch_game` exits the CLI—kills the `Jarvis llama-server` window tree with `taskkill` so all VRAM is freed for gaming.

The script also sets `JARVIS_LLAMA_PROCESS=llama-server.exe` so the `launch_game` VRAM switch targets the process it started.

Reminders are handled by the separate daemon; install its startup launcher once (`python -m jarvis.daemon --install-startup`) and it keeps running independently of this script.

### Manual launch

```sh
python -m jarvis
```

Options: `--base-url` (default `http://localhost:9931`), `--model` (default `Qwen3-4B-Q4_K_M`), `--timeout` (default `60`). Equivalent env vars: `JARVIS_BASE_URL`, `JARVIS_MODEL`, `JARVIS_TIMEOUT`.

`JARVIS_LLAMA_PROCESS` sets the process killed before launching a game (default `llama.exe`; set to `llama-server.exe` if you start `llama-server` directly—the batch script does this for you).

In the CLI: `exit`/`quit` to leave, `/clear` to reset conversation history.

## Persistent memory and reminders (Phase 3)

The SQLite database is `%LOCALAPPDATA%\Jarvis\jarvis.db` on Windows (or `$XDG_DATA_HOME/Jarvis/jarvis.db` / `~/.local/share/Jarvis/jarvis.db` elsewhere). Set `JARVIS_DB_PATH` to override the location.

Facts are injected into every system prompt. Jarvis saves or forgets facts only when you explicitly ask it to:

- `remember_fact(key, value)` / `forget_fact(key)`
- `set_reminder(message, when)` — `when` is a local ISO time such as `2026-12-25T18:30` or a relative delay such as `+15m`, `+2h`, or `+1d`
- `list_reminders()` and `cancel_reminder(id)`

Reminders are one-off and are stored in SQLite. The reminder daemon runs independently of `llama-server` and the CLI, so toasts still fire while a game is running or the model server is stopped:

```sh
python -m jarvis.daemon
python -m jarvis.daemon --install-startup    # auto-start at Windows login via the Startup folder
python -m jarvis.daemon --uninstall-startup
python -m jarvis.daemon --once               # deliver due reminders once and exit
```

`--install-startup` writes `JarvisReminders.cmd` to the current user's Startup folder, launching `pythonw.exe -m jarvis.daemon`. The daemon logs to `jarvis.log` beside the database. It checks for due reminders every 15 seconds (`--poll-seconds`). Reminders that came due while it was not running fire once on next startup; anything more than 24 hours overdue is marked missed instead of shown.

When `launch_game` stops `llama-server` and exits the CLI, the separate reminder daemon keeps running.

## Tools

`open_folder` and `launch_game` accept only whitelisted aliases; `launch_app` accepts any installed app name:

- `open_folder(folder)`: `desktop`, `documents`, `downloads`
- `launch_app(app)`: any app name/executable, e.g. `chrome`, `spotify`. On Windows it checks the `apps_cache.json` cache (repo root, gitignored) first, then `shutil.which(app)`, Start Menu `.lnk` shortcuts (exact stem match, then substring), and finally PowerShell `Get-StartApps | ConvertTo-Json` (exact name match, then substring). Found paths are saved to the cache and opened with `os.startfile`; `shell:AppsFolder\<AppID>` entries are opened via `explorer.exe shell:AppsFolder\<AppID>`. Not-found apps return an error without writing the cache.
- `launch_game(game)`: `apex` (Steam 1172470), `dota2` (Steam 570)

`launch_game` kills the configured llama process first to free VRAM, launches the game via its `steam://rungameid/...` URL, then prints a canned sign-off and exits the CLI without calling the model again. Tool calls run automatically, up to 5 tool rounds per user turn; tool errors are returned to the model as error results so it can explain them.

## Tests

```sh
python -m pytest
```
