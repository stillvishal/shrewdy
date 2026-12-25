# Jarvis

Local AI assistant powered by `llama-server`. Phase 1 is a text CLI with a Jarvis persona and live date/time awareness; Phase 2 adds whitelisted desktop tools with tool calling and a VRAM safety switch for games; Phase 3 adds persistent facts in SQLite, one-off reminders delivered by a standalone daemon, and hybrid Qwen3 thinking (off by default, `/think` for reasoning); Phase 4 adds PDF reading/creation (`PyMuPDF`, `fpdf2`) and a local `sqlite-vec` RAG store for long PDFs and chat summaries.

## Prerequisites

Python 3.10+ and `llama-server` on port 9931 with tool calling enabled (`--jinja`). Always use the RTX 4050 (6 GB VRAM) flags so the model does not spill out of VRAM. On Windows, launch it through the `llama` CLI because `llama-server` is not on the PATH:

```powershell
llama serve -m "D:\torrent\Qwen3-4B-Q4_K_M.gguf" --port 9931 --host 0.0.0.0 --jinja -ngl 99 -fa on -c 8192
```

`-ngl 99` offloads all layers to the GPU, `-fa on` enables Flash Attention, and `-c 8192` caps the context size. Keep `-ngl 99 -fa on -c 8192` in every launch, and do not add `--reasoning off`—Jarvis controls Qwen3 thinking per request so normal turns stay fast while `/think` turns can still reason.

## Setup

All dependencies live in local virtual environments (kept out of Git):

- `.venv/` — WSL/Linux development and tests (`python3 -m venv .venv`).
- `.venv-win/` — native Windows environment used by `scripts\start-jarvis.bat` and double-click launches.

```sh
python3 -m venv .venv
.venv/bin/python3 -m pip install --upgrade pip
.venv/bin/python3 -m pip install -e ".[dev]"
```

For the Windows launcher, create `.venv-win` from Windows CMD in the project directory:

```bat
python -m venv .venv-win
.venv-win\Scripts\python.exe -m pip install --upgrade pip
.venv-win\Scripts\pip install -r requirements.txt
```

(From WSL, you can run the same steps through `cmd.exe /c "pushd \\wsl.localhost\Ubuntu\home\vishal\projects\jarvis && python -m venv .venv-win && .venv-win\Scripts\pip install -r requirements.txt && popd"`.)
Dependencies are declared in `pyproject.toml` and mirrored in `requirements.txt`:
`requests`, `APScheduler>=3.10,<4`, `PyMuPDF`, `fpdf2`, `sqlite-vec`, plus
`win11toast` on Windows and `pytest` for development. Run WSL commands and
tests with `.venv/bin/python3`, for example `.venv/bin/python3 -m jarvis` and
`.venv/bin/python3 -m pytest`.

## Run

### One-step launch on Windows

From the project root, run or double-click:

```bat
scripts\start-jarvis.bat
```

The script:

1. Opens `llama serve` in its own window titled `Jarvis llama-server` using `-m "D:\torrent\Qwen3-4B-Q4_K_M.gguf" --port 9931 --host 0.0.0.0 --jinja -ngl 99 -fa on -c 8192` (edit the model path in the script if your GGUF is elsewhere). It deliberately leaves out `--reasoning off` so the server supports both fast normal turns and full reasoning.
2. Waits 8 seconds for the model to load.
3. Runs `python -m jarvis` from the project directory.
4. When Jarvis exits—normally or after `launch_game` exits the CLI—runs `llama service stop` so all VRAM is freed for gaming.

Reminders are handled by the separate daemon; install its startup launcher once (`python -m jarvis.daemon --install-startup`) and it keeps running independently of this script.

### Manual launch

```sh
.venv/bin/python3 -m jarvis
```

Options: `--base-url` (default `http://127.0.0.1:9931`), `--model` (default `Qwen3-4B-Q4_K_M`), `--timeout` (default `60`). Equivalent env vars: `JARVIS_BASE_URL`, `JARVIS_MODEL`, `JARVIS_TIMEOUT`. Replies stream to the terminal as tokens arrive (tool-call rounds are buffered so tool execution completes reliably), and the system prompt asks for plain text without Markdown formatting.

`JARVIS_LLAMA_PROCESS` sets the process killed before launching a game (default `llama.exe`; set it to your server's process name if different).

### Thinking mode

Normal requests send `chat_template_kwargs: {"enable_thinking": false}` so Qwen3 skips hidden reasoning tokens and common commands respond almost immediately. Reasoning is opt-in or auto-detected:

- Auto-thinking: with sticky mode off and no `/think` prefix, a lightweight local heuristic (`jarvis/thinking.py`, no extra model call) enables thinking for long prompts (18+ words) or prompts containing reasoning/problem-solving terms such as `solve`, `explain`, `debug`, `why`, `how does`, `compare`, `plan`, `design`, `architecture`, `algorithm`, `complexity`, `integral`, `equation`, `step by step`, `write code`, `python`, `sql`, or `refactor`. Simple greetings and direct commands (`open ...`, `launch ...`, `remind me ...`, `list reminders`, `cancel reminder ...`, `remember ...`, `forget ...`) stay fast. Auto-enabled turns print `[auto-think]`.
- `/think <question>` — strips the `/think ` prefix and forces `chat_template_kwargs: {"enable_thinking": true}` for just that turn. The next normal turn returns to auto/fast mode.
- `/think` on its own — toggles sticky thinking mode on or off and prints `Thinking mode: ON` / `Thinking mode: OFF`. While on, every turn reasons until you toggle it off.

In the CLI: `exit`/`quit` to leave, `/clear` to reset conversation history, and `/think` for reasoning mode.

## Persistent memory and reminders (Phase 3)

The SQLite database is `%LOCALAPPDATA%\Jarvis\jarvis.db` on Windows (or `$XDG_DATA_HOME/Jarvis/jarvis.db` / `~/.local/share/Jarvis/jarvis.db` elsewhere). Set `JARVIS_DB_PATH` to override the location.

Facts are injected into every system prompt. Jarvis saves or forgets facts only when you explicitly ask it to:

- `remember_fact(key, value)` / `forget_fact(key)`
- `set_reminder(message, when)` — `when` is a local ISO time such as `2026-12-25T18:30` or a relative delay such as `+15m`, `+2h`, or `+1d`
- `list_reminders()` and `cancel_reminder(id)`

Reminders are one-off and are stored in SQLite. The CLI also runs a background poller thread (checking every second) so a due reminder prints to the terminal with a bell/flush even while Jarvis is waiting at the `You: ` prompt. In addition, the reminder daemon runs independently of `llama-server` and the CLI, so toasts still fire while a game is running or the model server is stopped:

```sh
python -m jarvis.daemon
python -m jarvis.daemon --install-startup    # auto-start at Windows login via the Startup folder
python -m jarvis.daemon --uninstall-startup
python -m jarvis.daemon --once               # deliver due reminders once and exit
```

`--install-startup` writes `JarvisReminders.cmd` to the current user's Startup folder, launching `pythonw.exe -m jarvis.daemon`. The daemon logs to `jarvis.log` beside the database. It checks for due reminders every 15 seconds (`--poll-seconds`). Reminders that came due while it was not running fire once on next startup; anything more than 24 hours overdue is marked missed instead of shown.

When `launch_game` stops `llama-server` and exits the CLI, the separate reminder daemon keeps running.

## PDF notes and local RAG (Phase 4)

Jarvis exposes two PDF tools to Qwen3:

- `read_pdf_notes(path)`: reads a PDF with PyMuPDF (`fitz`) and returns clean text page-by-page plus the combined text and page count.
- `create_pdf(output_path, title, content)`: creates a plain-text PDF with `fpdf2` (pure Python, no system libraries needed on Windows/WSL), creating parent folders as needed.

The local RAG helpers live in `jarvis/rag.py` and use `sqlite-vec` inside the same `jarvis.db` database (no extra service or GPU use):

- `chunk_text(text, chunk_size=800, overlap=120)`: overlapping word-boundary chunks.
- `RAGStore(db).index_document(source, text, title=..., metadata=...)` and `index_summary(summary, source=..., title=...)` / `index_chat_summary(...)`: chunk, embed with a deterministic local hashed bag-of-words embedding, and store vectors with `sqlite-vec`.
- `RAGStore(db).retrieve(query, top_k=5)`: return the top-k relevant chunks with source, title, chunk index, distance, and score.
- Module-level `index_document`, `index_summary`, and `retrieve` helpers accept a `RAGStore`, `Database`, or DB path.

```python
from jarvis.config import get_db_path
from jarvis.rag import RAGStore
from jarvis.storage import Database

db = Database(get_db_path())
rag = RAGStore(db)
rag.index_document("notes.pdf", extracted_text, title="Notes")
hits = rag.retrieve("what did the notes say about reminders", top_k=5)
```

Indexing long PDFs into chunks lets Jarvis retrieve only the relevant pieces later instead of sending an entire document through the `-c 8192` context window.

## Tools

`open_folder` and `launch_game` accept only whitelisted aliases; `launch_app` accepts any installed app name:

- `open_folder(folder)`: `desktop`, `documents`, `downloads`
- `launch_app(app)`: any app name/executable, e.g. `chrome`, `spotify`. On Windows it checks the `apps_cache.json` cache (repo root, gitignored) first, then `shutil.which(app)`, Start Menu `.lnk` shortcuts (exact stem match, then substring), and finally PowerShell `Get-StartApps | ConvertTo-Json` (exact name match, then substring). Found paths are saved to the cache and opened with `os.startfile`; `shell:AppsFolder\<AppID>` entries are opened via `explorer.exe shell:AppsFolder\<AppID>`. Not-found apps return an error without writing the cache.
- `launch_game(game)`: `apex` (Steam 1172470), `dota2` (Steam 570)
- `read_pdf_notes(path)` and `create_pdf(output_path, title, content)`

`launch_game` kills the configured llama process first to free VRAM, launches the game via its `steam://rungameid/...` URL, then prints a canned sign-off and exits the CLI without calling the model again. Tool calls run automatically, up to 5 tool rounds per user turn; tool errors are returned to the model as error results so it can explain them.

## Tests

```sh
.venv/bin/python3 -m pytest -q
```
