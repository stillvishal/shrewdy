# Jarvis

Local AI assistant powered by `llama-server`. Phase 1 is a text CLI with a Jarvis persona and live date/time awareness; Phase 2 adds whitelisted desktop tools with tool calling and a VRAM safety switch for games; Phase 3 adds persistent facts in SQLite, one-off reminders delivered by a standalone daemon, and hybrid Qwen3 thinking (off by default, `/think` for reasoning); Phase 4 adds PDF reading/creation (`PyMuPDF`, `fpdf2`) and a local `sqlite-vec` RAG store for long PDFs and chat summaries; Phase 5 adds an opt-in, CPU-only unified text + hands-free voice interface (`openWakeWord` → `faster-whisper` → `Piper` TTS) in a single window while keeping the default text CLI unchanged; Phase 7 adds a local FastAPI + pywebview dark-mode desktop GUI shell on top of the same backend; Phase 8 adds an animated peeking composer persona to that GUI.

## Prerequisites

Python 3.10+ and `llama-server` on port 9931 with tool calling enabled (`--jinja`). Always use the RTX 4050 (6 GB VRAM) flags so the model does not spill out of VRAM. On Windows, launch it through the `llama` CLI because `llama-server` is not on the PATH:

```powershell
llama serve -m "D:\torrent\Qwen3-4B-Q4_K_M.gguf" --port 9931 --host 0.0.0.0 --jinja -ngl 99 -fa on -c 8192
```

`-ngl 99` offloads all layers to the GPU, `-fa on` enables Flash Attention, and `-c 8192` caps the context size. Keep `-ngl 99 -fa on -c 8192` in every launch, and do not add `--reasoning off`—Jarvis controls Qwen3 thinking per request so normal turns stay fast while `/think` turns can still reason.

## Setup

All dependencies live in local virtual environments (kept out of Git):

- `.venv/` — WSL/Linux development and tests (`python3 -m venv .venv`).
- `C:\Users\Vishal\.jarvis-venv-win\` — dedicated native Windows environment used by `scripts\start-jarvis.bat` for the unified text + voice window. The script falls back to `.venv-win\`, `.venv\`, or `python` if that path is absent.
- `.venv-win/` — earlier Windows environment, still accepted as a fallback.

```sh
python3 -m venv .venv
.venv/bin/python3 -m pip install --upgrade pip
.venv/bin/python3 -m pip install -e ".[dev]"
```

For the Windows launcher, create the dedicated environment from Windows CMD (or PowerShell):

```bat
python -m venv C:\Users\Vishal\.jarvis-venv-win
C:\Users\Vishal\.jarvis-venv-win\Scripts\python.exe -m pip install --upgrade pip
C:\Users\Vishal\.jarvis-venv-win\Scripts\python.exe -m pip install -r requirements.txt
```

(From WSL, you can run the same steps through `cmd.exe /c "pushd \\wsl.localhost\Ubuntu\home\vishal\projects\jarvis && python -m venv C:\Users\Vishal\.jarvis-venv-win && C:\Users\Vishal\.jarvis-venv-win\Scripts\python.exe -m pip install -r requirements.txt && popd"`.)
Dependencies are declared in `pyproject.toml` and mirrored in `requirements.txt`:
`requests`, `APScheduler>=3.10,<4`, `PyMuPDF`, `fpdf2`, `sqlite-vec`, the
CPU voice packages `openwakeword`, `faster-whisper`, `piper-tts`, `sounddevice`,
`soundfile`, `numpy`, GUI packages `fastapi`, `uvicorn`, `pywebview`, plus
`win11toast` on Windows and `pytest`/`httpx` for development. Run WSL
commands and tests with `.venv/bin/python3`, for example
`.venv/bin/python3 -m jarvis` and `.venv/bin/python3 -m pytest`.

### Voice packages for Windows (`.jarvis-venv-win` / `.venv-win`)

If your Windows environment already exists from Phase 4, install the voice
packages into it from Windows CMD (replace `C:\Users\Vishal\.jarvis-venv-win`
with `.venv-win` if you are using the older fallback environment):

```bat
C:\Users\Vishal\.jarvis-venv-win\Scripts\python.exe -m pip install openwakeword faster-whisper piper-tts sounddevice soundfile numpy
```

Then download the default Piper voice into the repo's `voices` directory (or
put it anywhere and set `JARVIS_PIPER_VOICE` to the `.onnx` path; its `.onnx.json`
config must sit next to it):

```bat
C:\Users\Vishal\.jarvis-venv-win\Scripts\python.exe -m piper_tts.download_voices en_US-lessac-medium --data-dir voices
```

Older `piper-tts` releases also accept `python -m piper.download_voices en_US-lessac-medium`
(which downloads into the current directory). If you choose another voice, update
`JARVIS_PIPER_VOICE` or pass `--piper-voice <path.onnx>`. openWakeWord's
pre-trained models are fetched automatically on first use if missing (or run
`C:\Users\Vishal\.jarvis-venv-win\Scripts\python.exe -c "import openwakeword.utils; openwakeword.utils.download_models()"`).
Everything after installing the deps works from WSL too (`python3 -m piper_tts.download_voices ...`).

## Run

### One-step launch on Windows

From the project root, run or double-click:

```bat
scripts\start-jarvis.bat
```

The script:

1. `pushd "%~dp0.."` / `popd`s into the project directory so UNC paths like `\\wsl.localhost\Ubuntu\home\vishal\projects\jarvis` work, and selects `C:\Users\Vishal\.jarvis-venv-win\Scripts\python.exe` (falling back to `.venv-win\`, `.venv\`, or `python`).
2. Checks `http://127.0.0.1:9931/health`; only if `llama-server` is not already up does it open `llama serve` in its own window titled `Jarvis llama-server` using `-m "D:\torrent\Qwen3-4B-Q4_K_M.gguf" --port 9931 --host 0.0.0.0 --jinja -ngl 99 -fa on -c 8192` (edit the model path in the script if your GGUF is elsewhere), then waits 8 seconds. It deliberately leaves out `--reasoning off` so the server supports both fast normal turns and full reasoning.
3. Runs `...\python.exe -m jarvis --voice --stt-model small.en` in a single window: type at the `You:` prompt or say "Hey Jarvis" at any time, sharing one conversation.
4. When Jarvis exits—normally or after `launch_game` exits the CLI—runs `llama service stop` so all VRAM is freed for gaming.

Reminders are handled by the separate daemon; install its startup launcher once (`python -m jarvis.daemon --install-startup`) and it keeps running independently of this script.

Before launching, point `JARVIS_MODEL_PATH` at your GGUF model file (the
launcher expands it into the `llama serve -m` command; you can persist it with
`setx JARVIS_MODEL_PATH "D:\models\Qwen3-4B-Q4_K_M.gguf"`):

```bat
set "JARVIS_MODEL_PATH=D:\models\Qwen3-4B-Q4_K_M.gguf"
scripts\start-jarvis.bat
```

If `JARVIS_MODEL_PATH` is unset and no `llama-server` is already answering on
`http://127.0.0.1:9931`, the launcher prints a hint and starts Jarvis against
the existing server once one is available.

### Windows packaging (PyInstaller + Inno Setup)

The Windows build produces a windowed, per-user installer without changing the
cross-platform source layout:

```bat
:: In the dedicated Windows environment:
C:\Users\Vishal\.jarvis-venv-win\Scripts\python.exe -m pip install pyinstaller

:: From the repository root:
scripts\build-windows.bat
iscc packaging\installer.iss
```

`scripts\build-windows.bat` runs PyInstaller against `packaging\Jarvis.spec`
(`--onedir --windowed`, entry point `jarvis\desktop.py`) and creates
`dist\Jarvis\Jarvis.exe` with the `jarvis\ui` static assets and default voice
assets bundled. Large language models, databases, and EasyOCR cached weights
are not bundled. The script prints the Inno Setup command; running
`iscc packaging\installer.iss` with Inno Setup 6 on `PATH` packages
`dist\Jarvis\` into `dist\JarvisSetup.exe`. The installer requires no admin
rights (`PrivilegesRequired=lowest`), creates a Start Menu shortcut, offers an
optional Desktop shortcut, and includes a clean uninstaller.

The packaged executable still expects `llama-server` on port 9931; set
`JARVIS_MODEL_PATH` for `scripts\start-jarvis.bat` (or start `llama-server`
yourself with the RTX 4050 flags above) and keep the GGUF model outside the
installer. When running frozen, mutable user data defaults to
`%APPDATA%\Jarvis` (`jarvis.db`, logs, uploads; the directory is created on
demand). Running from source keeps the existing platform data paths unchanged.

### Desktop GUI on Windows

```bat
scripts\start-jarvis-gui.bat
```

This launcher mirrors `start-jarvis.bat` (same dedicated Python environment,
llama-server health check/startup flags, `pushd`/`popd`, and `llama service stop`
on exit) and runs `jarvis\desktop.py` using windowless `pythonw.exe` with the
launcher and `llama serve` started hidden, so no console window stays on screen.
The desktop shell starts the FastAPI backend (`jarvis.api.server:app`) with
uvicorn on a free `127.0.0.1` port in a background daemon thread, waits for
`/health`, then opens a native pywebview window titled `Jarvis` (1100×740). The
dark sci-fi glassmorphism UI uses a custom `/bg.jpg` background with a contrast
vignette; chat replies stream token-by-token over SSE, the header shows
llama-server status and toggles the background wake-word listener, and a
collapsible drawer lists pending reminders from `jarvis.db`. Closing the window
shuts the uvicorn server down cleanly.

### Peeking avatar and attachments (Phase 8)

A compact inline-SVG frosted-glass persona rests on the top edge of the composer
bar (never capturing pointer events). Its CSS state classes are driven by
`app.js`: `state-idle` gently bobs and blinks, `state-typing` leans toward the
input with brighter eyes while text is present, `state-thinking` pops a frosted
thought cloud with three bouncing dots and glances upward while `/chat/stream` or
`/chat/upload` is pending, `state-listening` pulses a cyan ring during dictation,
and `state-replying` nods while tokens stream before settling back to idle. All
motion is disabled or reduced under `prefers-reduced-motion: reduce`.

Pending attachment chips in the composer are cleared immediately when Send is
clicked (they remain listed on the sent user bubble). Image attachments use
EasyOCR only when its model files are already cached locally: downloads are
disabled so uploads never stall on a network model fetch (set
`JARVIS_DISABLE_OCR=1` to skip OCR entirely), and the uploaded image path is
still passed to Jarvis when OCR is unavailable.

### Reply metadata pills

Each assistant message has a subtle glass footer under the bubble showing
generation speed (`38.4 tok/s · 112 tokens`) from llama-server `timings` (or a
server-side completion-tokens/elapsed fallback). When thinking mode is active
for that turn, a muted `Thought` pill appears beside it; the stream emits an
initial `meta` event and a trailing `metrics` event for the UI.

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

## Unified text + hands-free voice (Phase 5)

The unified interface is opt-in; `python -m jarvis` stays the plain text CLI and
all voice imports are lazy, so text mode and `pytest` need no audio hardware or
voice packages. All voice inference runs on the CPU (`faster-whisper` with
`device="cpu"`, `compute_type="int8"`) so llama-server keeps the RTX 4050's VRAM.

```bat
C:\Users\Vishal\.jarvis-venv-win\Scripts\python.exe -m jarvis --voice --stt-model small.en
```

One window, two ways to talk: the wake-word listener runs in a background daemon
thread while the main thread keeps the normal `You:` stdin prompt. Type a message
or say "Hey Jarvis" (`hey_jarvis` by default) at any time. Both inputs share the
same conversation history, SQLite memory, auto-think behavior, and
`[tool: <name>]` logging; a lock serializes turns and terminal output so text and
voice never interleave. Typed replies print in the terminal only (quiet), while
voice-triggered replies are also spoken through Piper (Markdown stripped before
synthesis). Both typed and voice turns stream reply tokens to the terminal as they
arrive; voice turns speak each completed sentence as it streams and flush any
trailing text when the turn ends. On Windows a wake chime plays via `sounddevice` right before
`[listening...]`. If a custom wake sound is configured with `JARVIS_WAKE_SOUND` or
`voices/wake.wav` exists, it is used (`.wav` via built-in `wave` + `numpy`, other
formats such as `.mp3` via `soundfile`); otherwise a soft 250 ms 880 Hz sine chime at
volume 0.5 with fade-in/fade-out plays. Playback prefers the first Realtek output
device (preferring a device whose name includes "Speaker", falling back to the default
device if none is found) and falls back to the sine chime if the custom file is missing
or fails to decode, then to
`winsound.PlaySound("SystemAsterisk", SND_ALIAS | SND_ASYNC)` if audio output fails
(safe no-op on Linux or if all chime attempts fail). Say `exit` or
`quit` in the terminal to stop.

Options (and matching env vars): `--wake-word` / `JARVIS_WAKE_WORD`,
`--wake-threshold` / `JARVIS_WAKE_THRESHOLD` (default `0.5`), `--stt-model` /
`JARVIS_STT_MODEL` (default `base.en`; the launcher uses `small.en`),
`--piper-voice` / `JARVIS_PIPER_VOICE` (default `voices/en_US-lessac-medium.onnx`),
custom wake sound / `JARVIS_WAKE_SOUND` (default `voices/wake.wav` if present).
A missing microphone, audio library, wake-word model, STT model, or Piper voice
prints a clear `Error: ...` and exits gracefully instead of crashing.

## Desktop GUI (Phase 7)

The GUI frontend lives in `jarvis/ui/` (`index.html`, `styles.css`, `app.js`)
and is served by the FastAPI backend alongside these endpoints:

- `GET /health` — server status, llama-server reachability, and voice state.
- `POST /chat/stream` — JSON `{"message": "...", "think": true|false|null}`
  returning SSE events for tokens (`{"token": "..."}`), tool logs
  (`{"tool": "[tool: name]"}`), and final completion
  (`{"done": true, "reply": "..."}`). `think: null` uses the auto-think
  heuristic.
- `GET /voice/status`, `POST /voice/toggle` — inspect or toggle the background
  `UnifiedVoiceLoop` wake-word listener. GUI and voice turns share one history,
  services, and lock so they never interleave.
- `GET /reminders` — pending reminders from `jarvis.db`.

The backend can also be run directly for browser development with
`C:\Users\Vishal\.jarvis-venv-win\Scripts\python.exe -m uvicorn jarvis.api.server:app --host 127.0.0.1 --port 8000`.

## Tools

`open_folder` and `launch_game` accept only whitelisted aliases; `launch_app` accepts any installed app name:

- `open_folder(folder)`: `desktop`, `documents`, `downloads`
- `launch_app(app)`: any app name/executable, e.g. `chrome`, `spotify`. On Windows it checks the `apps_cache.json` cache (repo root, gitignored) first, then `shutil.which(app)`, Start Menu `.lnk` shortcuts (exact stem match, then substring), and finally PowerShell `Get-StartApps | ConvertTo-Json` (exact name match, then substring). Found paths are saved to the cache and opened with `os.startfile`; `shell:AppsFolder\<AppID>` entries are opened via `explorer.exe shell:AppsFolder\<AppID>`. Not-found apps return an error without writing the cache.
- `close_app(app_name)`: close/quit/exit/kill a running app—use this instead of `launch_app` for closing. Maps names like `spotify` → `Spotify.exe` and `chrome` → `chrome.exe`, then terminates the process on Windows with `taskkill /IM <exe> /F` via `subprocess.run` (argument list, no shell); reports `closed` or `not_running`.
- `launch_game(game)`: `apex` (Steam 1172470), `dota2` (Steam 570)
- `read_pdf_notes(path)` and `create_pdf(output_path, title, content)`
- `copy_file(source, destination, overwrite=False)`: copy a file's contents directly on disk without loading the file into LLM context. Creates parent folders for `destination`, errors if `source` is missing/non-file or `destination` exists without `overwrite=true`, and returns only metadata (source, destination, bytes copied).

`launch_game` kills the configured llama process first to free VRAM, launches the game via its `steam://rungameid/...` URL, then prints a canned sign-off and exits the CLI without calling the model again. Tool calls run automatically, up to 5 tool rounds per user turn; tool errors are returned to the model as error results so it can explain them.

## Tests

```sh
.venv/bin/python3 -m pytest -q
```
