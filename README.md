# Shrewdy

Shrewdy is a local, privacy-friendly desktop AI assistant built around `llama-server` and a native Python tool-calling loop (no LangChain or LangGraph). It combines a Qwen3-4B GGUF model on the RTX 4050 with a FastAPI + pywebview desktop GUI, a text/voice CLI, persistent SQLite memory, reminders, PDF/RAG helpers, and hands-free CPU voice control.

The implementation covers all planned phases through Windows packaging (Phases 1–5 and 7–9); Phase 6 (full vision / image generation) remains optional and unimplemented, apart from cached-only OCR for image uploads.

## Architecture

| Module | Responsibility |
| --- | --- |
| `shrewdy/client.py` | `ShrewdyClient` talks to `/v1/chat/completions` (IPv4 loopback `http://127.0.0.1:9931`), controls Qwen3 thinking per request, sends OpenAI-style `tools` plus `tool_choice: "auto"` and `parallel_tool_calls: false`, and reassembles streamed SSE content and tool-call deltas. |
| `shrewdy/cli.py` | `run_turn()` is the bounded autonomous tool loop (default 5 steps, tool-selection temperature `0.15`, safe error tool messages, `[tool: name]` logs). `run_cli()` is the interactive text CLI with `/clear`, `/think`, streaming, and a background reminder poller. |
| `shrewdy/prompt.py` | Builds the Shrewdy persona, current date/time, saved-facts reference section, concise tool instructions, and the bare-concept-query rule. |
| `shrewdy/thinking.py` | Local zero-LLM heuristic deciding when to enable Qwen3 thinking automatically, plus `auto`/`on`/`off` mode normalization/resolution. |
| `shrewdy/tools/` | Tool implementations plus `registry.py`: OpenAI JSON schemas, tight descriptions, strict Pydantic argument models, validation, dispatch, and structured error outcomes. |
| `shrewdy/settings.py`, `shrewdy/storage.py` | SQLite schema/migrations (`facts`, `reminders`, `settings`) and typed `SettingsStore` for persona and runtime configuration. |
| `shrewdy/facts.py`, `shrewdy/reminders.py` | Long-term fact storage and one-off reminder lifecycle (claiming, retries, missed reminders, stale claim recovery). |
| `shrewdy/poller.py`, `shrewdy/daemon.py`, `shrewdy/notify.py` | In-CLI reminder polling, standalone `python -m shrewdy.daemon` with APScheduler, Windows startup installation, Windows toast / terminal / console notifiers. |
| `shrewdy/services.py` | `ShrewdyServices` bundles facts, reminders, and settings stores for CLI/API/tool execution. |
| `shrewdy/rag.py`, `shrewdy/tools/pdf.py`, `shrewdy/tools/files.py` | PDF read/create, file copy, chunking, deterministic local embeddings, and `sqlite-vec` RAG storage. |
| `shrewdy/desktop.py` | GUI launcher: starts uvicorn in a daemon thread, resolves model/executable paths, spawns `llama-server` with `--jinja` and RTX 4050 flags, opens pywebview, and cleanly stops spawned processes. |
| `shrewdy/api/server.py` | FastAPI app: SSE chat, uploads/OCR, voice/dictation endpoints, reminders, settings, and native file browsing. |
| `shrewdy/ui/` | Static dark glassmorphism UI (`index.html`, `styles.css`, `app.js`, `bg.jpg` background) with streaming chat, settings/first-run modals, reminders drawer, attachments, dictation, and animated composer avatar. |
| `shrewdy/voice/` | Lazy CPU-only wake word (`openWakeWord`), STT (`faster-whisper`), TTS (`Piper`), audio capture, and unified text + voice loop. |
| `shrewdy/config.py` | Environment defaults, DB/data/upload/voice path resolution, and frozen-build data paths. |
| `packaging/`, `scripts/` | PyInstaller spec, Inno Setup installer script, and Windows launch/build batch files. |

## Phases & How They Work

The phases below follow `plan.md`. Phases 1–5, 7, 8, and 9 are implemented; Phase 6 (optional vision/image generation) is not.

### Phase 1 — Core Text Assistant & Personality

- **What it does:** Chat with a concise, witty local Shrewdy persona; the current date/time is injected into every turn; replies stream to the terminal.
- **How it works:** `shrewdy/prompt.py` builds a fresh system prompt per turn. `ShrewdyClient.complete()` posts OpenAI-compatible messages to `llama-server` and supports SSE streaming (`stream_complete()`). `run_cli()` owns history, `/clear`, `/think`/`/think <question>`, and Markdown stripping.
- **Thinking control:** Requests send `chat_template_kwargs.enable_thinking` (`false` by default). The GUI `/think` button cycles `Auto` → `Think: ON` → `Think: OFF`; Auto uses `shrewdy/thinking.py` to reason on complex, multi-step, tool-heavy, or technical prompts and stay fast on simple chat, while ON/OFF force the setting for the next message and then reset to Auto. Both `/chat/stream` and `/chat/upload` carry the mode through to every model call. `/think <question>` in the CLI forces one reasoning turn, and bare `/think` toggles sticky mode.

### Phase 2 — Autonomous Tool Calling & Desktop Control

- **What it does:** Shrewdy executes real local actions through multiple chained tool steps in one user turn, and stops `llama-server` to free GPU VRAM before launching a game.
- **How it works:**
  - `llama-server` is launched with `--jinja` so its Qwen3 tool-call template emits structured `tool_calls` (both `shrewdy/desktop.py` and the Windows launchers include `--jinja`).
  - `shrewdy/tools/registry.py` publishes OpenAI-style function definitions (`{"type": "function", "function": {"name", "description", "parameters"}}`) and an explicit allowlist of tool handlers. No shell command or raw path from the model is executed directly.
  - `run_turn()` sends `tools`, `tool_choice: "auto"`, `parallel_tool_calls: false`, and low temperature (`0.15`) for tool-selection rounds. Each tool call's JSON arguments are parsed and validated with strict Pydantic models before dispatch.
  - The loop is bounded (`MAX_TOOL_STEPS = MAX_TOOL_ROUNDS = 5`; `max_steps` can override it). Assistant messages keep their `tool_calls` and IDs; results are appended as `{"role": "tool", "tool_call_id", "content"}`. Unknown tools, malformed JSON, and invalid arguments become structured `{"error": ...}` tool results so the model can recover instead of crashing.
  - Each executed tool logs `[tool: <name>]` (and the GUI emits it as an SSE tool event). After the step cap, one final completion without tools is requested. `launch_game` returns an offline sign-off and exits the CLI.

### Phase 3 — Persistent Memory & Reminders

- **What it does:** Remembers user facts across sessions, schedules one-off reminders, and delivers reminders even while `llama-server` or the CLI is closed.
- **How it works:**
  - SQLite (`shrewdy.db`) holds `facts`, `reminders`, and `settings`; short-lived connections with WAL mode let CLI, GUI, daemon, and tests share it safely. Locations default to `%LOCALAPPDATA%\Shrewdy\shrewdy.db` on Windows or `$XDG_DATA_HOME/Shrewdy/shrewdy.db` / `~/.local/share/Shrewdy/shrewdy.db` elsewhere; `SHREWDY_DB_PATH` overrides. Existing legacy `jarvis.db` databases (in either the old `Jarvis` data directory or the new one) are still picked up automatically when no `shrewdy.db` exists.
  - Saved facts are injected into every system prompt as reference data. Writes happen only through explicit `remember_fact` / `forget_fact` tool calls.
  - Reminders store UTC timestamps (`id`, `message`, `due_at`, `status`, attempts/error fields, and `completed_at`). Due reminders are claimed atomically, fired reminders persist `status="fired"`, and pending reminders older than 24 hours are marked `missed`; the API surfaces both fired and missed due items as overdue until checked off. The CLI runs a background poller, and the GUI FastAPI lifespan also starts a background reminder poller. The standalone APScheduler daemon (`python -m shrewdy.daemon`, default 15 s) fires Windows toasts via `win11toast`, can install/remove a Windows Startup launcher (`--install-startup` / `--uninstall-startup`), and marks reminders more than 24 hours overdue as missed.
  - `python -m shrewdy.daemon --once` runs a single delivery pass.

### Phase 4 — PDF Notes & Local RAG

- **What it does:** Reads PDFs page-by-page, creates plain-text PDFs, and indexes long documents/chat summaries for local retrieval.
- **How it works:** `read_pdf_notes` uses PyMuPDF (`fitz`) and `create_pdf` uses `fpdf2`. `RAGStore` stores overlapping word-boundary chunks in SQLite alongside `sqlite-vec` `vec0` vectors generated by a deterministic hashed bag-of-words embedding—no GPU or model server required. Re-indexing a source replaces old chunks; retrieval returns source, title, chunk index, distance, and score.

### Phase 5 — Unified Text + Hands-Free Voice

- **What it does:** Adds an opt-in single window where you can type at `You:` or say “Hey Shrewdy” at any time; voice turns are spoken back.
- **How it works:** `python -m shrewdy --voice` starts `UnifiedVoiceLoop`: the main thread owns stdin, while a daemon listener thread runs `openWakeWord` wake detection, captures speech with RMS/silence trimming, transcribes on CPU with `faster-whisper` (`device="cpu"`, `compute_type="int8"`), runs the same `run_turn()` tool loop, and speaks completed sentences through `Piper` TTS. A lock serializes turns and output. Voice imports are lazy, so text mode and tests need no audio packages. On Windows a wake chime plays before `[listening...]` (custom `SHREWDY_WAKE_SOUND` or `voices/wake.wav`, else a generated 880 Hz tone with Realtek/Speaker device preference and `winsound` fallback).

### Phase 6 — Vision & Image Generation (Optional, Not Implemented)

- Full VLM vision and local/cloud image generation are intentionally not implemented.
- The GUI upload path does include lightweight OCR for image attachments: EasyOCR/torch are imported lazily inside `_get_ocr_reader()` only when an image upload requests OCR, only cached model files are used (downloads disabled), and `SHREWDY_DISABLE_OCR=1` turns OCR off. If OCR is unavailable, the saved image path is still passed to the model.

### Phase 7 — Desktop GUI

- **What it does:** A local dark sci-fi glassmorphism desktop app with streamed chat, tool logs, reply metrics, attachments/uploads, dictation, reminder drawer, voice toggle, settings, and first-run setup.
- **How it works:** `shrewdy/desktop.py` starts the FastAPI app with uvicorn on a free `127.0.0.1` port in a daemon thread, waits for `/health` (accepting any HTTP 200, with or without `llama-server`), opens a pywebview window (`Shrewdy`, 1100×740), and shuts everything down cleanly when the window closes. If port 9931 is free and a valid model is configured, `maybe_start_llama_server()` launches the configured `llama-server`/`llama serve` with `--jinja -ngl 99 -fa on -c 8192`; process-tree cleanup uses `taskkill /PID <pid> /T /F` on Windows.

#### Runtime Configuration, Settings & First-Run Setup

Settings are stored in the SQLite `settings` table and seeded only when missing:

| Setting | Default | Meaning |
| --- | --- | --- |
| `assistant_name` | `Shrewdy` | Persona/display name. |
| `wake_word_model` | `hey_shrewdy` | Built-in openWakeWord name or `.onnx` path. |
| `wake_word_threshold` | `0.5` | Wake confidence threshold (`0.0`–`1.0`). |
| `model_path` | `""` | Optional `.gguf` path; empty falls back to `SHREWDY_MODEL_PATH`. |
| `llama_server_path` | `""` | Optional `llama-server`/`llama` executable; empty falls back to `PATH` discovery (`llama-server`, then `llama serve`). |
| `setup_completed` | `false` | Whether the first-run setup modal has been dismissed or completed. |

- **Settings modal:** edits persona/voice fields, **Model File (`.gguf`)**, and **`llama-server` Executable**, each with native **Browse...** buttons (`POST /api/browse-file` with `type` `gguf`, `exe`, or `onnx`). Changing model/executable paths returns `restart_required: true`, and the UI shows a “Restart Shrewdy to apply” notice. Invalid/missing `.gguf` or executable paths are rejected with HTTP 422.
- **First-run setup modal:** opens automatically on initial page load when `setup_completed` is false. **Save & Start** persists the chosen fields and marks setup complete; **Configure Later** marks setup complete and leaves the app usable offline.
- **Path resolution priority:** `maybe_start_llama_server()` resolves model path from DB `model_path` → `SHREWDY_MODEL_PATH`, and executable from DB `llama_server_path` → `shutil.which("llama-server")` → `shutil.which("llama")`. A configured `llama.exe` is invoked as `llama serve`.
- **Headless safety:** `_browse_file_dialog()` uses `tkinter.filedialog.askopenfilename` only when a GUI is available and returns `null` gracefully on WSL, missing display, missing tkinter, or cancellation.

#### GUI API Endpoints

- `GET /health` — status, llama-server reachability/URL, and voice state.
- `POST /chat/stream` — JSON message/thinking request (`think`: `null`/`"auto"`, `true`/`"on"`, or `false`/`"off"`); SSE events: `meta`, token deltas, `tool` logs, `metrics` (`tok/s` and token count), and final `done` reply.
- `POST /chat/upload` — multipart message + files (plus optional `think` mode `auto`/`on`/`off`) saved under the upload directory; extracts text/PDF context and cached-only image OCR, and returns ordered `tools` log lines for every chained tool call.
- `POST /voice/dictate/start`, `POST /voice/dictate/stop` — mic dictation controls.
- `GET /voice/status`, `POST /voice/toggle` — inspect/toggle the background wake listener.
- `GET /api/settings`, `POST /api/settings` — read/validate/update settings.
- `POST /api/browse-file` — safe native file picker for `gguf`/`exe`/`onnx`.
- `GET /reminders` — all non-cancelled reminders from SQLite (pending, overdue/fired/missed, and completed) with `status`, `db_status`, `overdue`, `completed`, and `completed_at` fields; stale >24h pending items are marked missed.
- `POST /reminders/{id}/complete` — persist checkbox completion (`{"completed": true|false}`; omit `completed` to toggle) and return the updated reminder.

### Phase 8 — Animated Composer Avatar

- **What it does:** A compact frosted-glass inline-SVG persona peeks over the composer edge without capturing pointer events.
- **How it works:** `app.js` toggles CSS state classes: `state-idle` (bob/blink), `state-typing` (lean and brighter eyes), `state-thinking` (thought cloud with bouncing dots and upward glance), `state-listening` (pulsing cyan ring during dictation), and `state-replying` (nod while tokens stream). `prefers-reduced-motion` disables or reduces motion. Pending attachment chips clear immediately on Send, and assistant bubbles show a `tok/s · tokens` pill plus a `Thought` badge when thinking was active.

### Phase 9 — Windows Packaging

- **What it does:** Produces a per-user Windows installer, `ShrewdySetup.exe`, without requiring admin rights.
- **How it works:** `scripts\build-windows.bat` runs PyInstaller (`--onedir --windowed`) using `packaging\Shrewdy.spec` from the dedicated Windows environment, creating `dist\Shrewdy\Shrewdy.exe` with `shrewdy/ui/*` (including `bg.jpg`) and default voice assets (`voices/wake.wav`, default `.onnx` + `.onnx.json`) bundled; large models, databases, and EasyOCR weights are excluded. Running `iscc packaging\installer.iss` with Inno Setup 6 packages `dist\Shrewdy\` into `dist\ShrewdySetup.exe` with a Start Menu shortcut, optional Desktop shortcut, and uninstaller (`PrivilegesRequired=lowest`). Frozen builds place mutable data under `%APPDATA%\Shrewdy`.

## Tools Exposed to the Model

All tools are validated with strict Pydantic models (no extra keys, strict types, positive reminder IDs) before any handler runs.

- `open_folder(folder)` — open whitelisted aliases: `desktop`, `documents`, `downloads`.
- `launch_app(app)` — launch an installed app by name or executable. On Windows checks `apps_cache.json`, `shutil.which`, Start Menu `.lnk` shortcuts, and PowerShell `Get-StartApps`; opens via `os.startfile`/`explorer.exe`. On non-Windows uses `xdg-open`/`open -a`.
- `close_app(app_name)` — close/quit/kill a running app. Maps friendly names (`chrome`, `spotify`, etc.) or cached/PATH executables and runs `taskkill /IM <exe> /F` (Windows) or `pkill -f` (POSIX); reports `closed` or `not_running`.
- `launch_game(game)` — stop `llama-server` first to free VRAM, then launch whitelisted `apex` (Steam 1172470) or `dota2` (Steam 570) via `steam://rungameid/...`; `stops_server=true` ends the CLI with the sign-off.
- `remember_fact(key, value)` / `forget_fact(key)` — change saved facts only on explicit user request.
- `set_reminder(message, when)` — local ISO date/time, relative `+15m`/`+2h`/`+1d`, or deterministic date phrases (`today`, `tomorrow`, `Friday`, `next Friday`, optional time like `7pm`). Bare 1–12 clock times without AM/PM (`12 30`, `7 15`) return a structured `needs_clarification` question/options instead of guessing.
- `list_reminders()` / `cancel_reminder(id)` — inspect pending reminders or cancel by positive ID.
- `read_pdf_notes(path)` — PyMuPDF text extraction page-by-page.
- `create_pdf(output_path, title, content)` — create a Latin-1-safe PDF with `fpdf2`.
- `copy_file(source, destination, overwrite=False)` — copy directly on disk with metadata via `shutil.copy2`, creating destination parents and refusing accidental overwrites.

## Setup

Python 3.10+ is required. Dependencies are declared in `pyproject.toml` and mirrored in `requirements.txt`: `requests`, `APScheduler>=3.10,<4`, `PyMuPDF`, `fpdf2`, `sqlite-vec`, CPU voice packages (`openwakeword`, `faster-whisper`, `piper-tts`, `sounddevice`, `soundfile`, `numpy`), GUI packages (`fastapi`, `uvicorn`, `pywebview`, `python-multipart`), `pydantic>=2.0` for strict tool-argument validation, Windows-only `win11toast`, and dev `pytest`/`httpx`.

```sh
python3 -m venv .venv
.venv/bin/python3 -m pip install -e ".[dev]"
```

The Windows launchers prefer the dedicated environment `C:\Users\Vishal\.shrewdy-venv-win\` and fall back to the legacy `C:\Users\Vishal\.jarvis-venv-win\` environment, then `.venv-win\`, `.venv\`, or `python`:

```bat
python -m venv C:\Users\Vishal\.shrewdy-venv-win
C:\Users\Vishal\.shrewdy-venv-win\Scripts\python.exe -m pip install --upgrade pip
C:\Users\Vishal\.shrewdy-venv-win\Scripts\python.exe -m pip install -r requirements.txt
```

Download the default Piper voice (or set `SHREWDY_PIPER_VOICE` to another `.onnx` with its `.onnx.json` beside it):

```bat
C:\Users\Vishal\.shrewdy-venv-win\Scripts\python.exe -m piper_tts.download_voices en_US-lessac-medium --data-dir voices
```

OpenWakeWord models download on first use if missing.

## Run from Source

Always use the RTX 4050 flags when starting `llama-server` manually so the 6 GB VRAM budget does not spill:

```powershell
llama serve -m "D:\models\Qwen3-4B-Q4_K_M.gguf" --port 9931 --host 0.0.0.0 --jinja -ngl 99 -fa on -c 8192
```

`--jinja` enables Qwen3 tool templates; `-ngl 99 -fa on -c 8192` keeps layers on GPU, enables Flash Attention, and caps context. Do not add `--reasoning off`; Shrewdy toggles thinking per request via `chat_template_kwargs`.

### Windows launchers

```bat
scripts\start-shrewdy.bat
scripts\start-shrewdy-gui.bat
```

- `scripts\start-shrewdy.bat` works from UNC/WSL paths (`pushd` / `popd`), checks `http://127.0.0.1:9931/health`, starts hidden `llama serve` with `--jinja -ngl 99 -fa on -c 8192` only if needed and `SHREWDY_MODEL_PATH` is set, then runs the unified CLI: `python -m shrewdy --voice --stt-model small.en`. On exit it runs `llama service stop`.
- `scripts\start-shrewdy-gui.bat` relaunches itself hidden with `pythonw.exe`, performs the same health check/startup, runs `shrewdy\desktop.py`, and stops the llama service after the GUI closes. The GUI can also read model/executable paths configured in Settings.

Set `SHREWDY_MODEL_PATH` before launching (the batch launchers use it directly; the desktop launcher also checks the DB setting first):

```bat
set "SHREWDY_MODEL_PATH=D:\models\Qwen3-4B-Q4_K_M.gguf"
scripts\start-shrewdy.bat
```

### Manual CLI / backend launch

```sh
.venv/bin/python3 -m shrewdy
.venv/bin/python3 -m shrewdy --voice --stt-model small.en
.venv/bin/python3 -m uvicorn shrewdy.api.server:app --host 127.0.0.1 --port 8000
```

CLI options/env: `--base-url`/`SHREWDY_BASE_URL`, `--model`/`SHREWDY_MODEL`, `--timeout`/`SHREWDY_TIMEOUT`, `--voice`, `--wake-word`/`SHREWDY_WAKE_WORD`, `--wake-threshold`/`SHREWDY_WAKE_THRESHOLD`, `--stt-model`/`SHREWDY_STT_MODEL`, `--piper-voice`/`SHREWDY_PIPER_VOICE`. Other env overrides: `SHREWDY_DB_PATH`, `SHREWDY_MODEL_PATH`, `SHREWDY_LLAMA_PROCESS` (default `llama.exe`), `SHREWDY_WAKE_SOUND`, `SHREWDY_GUI_LOG`, `SHREWDY_DISABLE_OCR`.

### Reminder daemon

```sh
.venv/bin/python3 -m shrewdy.daemon
.venv/bin/python3 -m shrewdy.daemon --once
.venv/bin/python3 -m shrewdy.daemon --install-startup
.venv/bin/python3 -m shrewdy.daemon --uninstall-startup
```

Reminders are CPU-only and keep firing while games run or `llama-server` is stopped. `--install-startup` writes `ShrewdyReminders.cmd` (launching `pythonw.exe -m shrewdy.daemon`) to the user’s Windows Startup folder; logs go to `shrewdy.log` beside the database.

## Build `ShrewdySetup.exe` (Windows)

```bat
:: In the dedicated Windows environment:
C:\Users\Vishal\.shrewdy-venv-win\Scripts\python.exe -m pip install pyinstaller
:: (or reuse the legacy C:\Users\Vishal\.jarvis-venv-win\ environment)

:: From the repository root:
scripts\build-windows.bat
iscc packaging\installer.iss
```

`scripts\build-windows.bat` builds `dist\Shrewdy\Shrewdy.exe` with PyInstaller and reminds you to run Inno Setup (`iscc`, Inno Setup 6 on `PATH`) to produce `dist\ShrewdySetup.exe`. The installer is per-user (`PrivilegesRequired=lowest`) with Start Menu and optional Desktop shortcuts and a clean uninstaller. Keep the GGUF model outside the installer and configure it in the first-run Settings modal or via `SHREWDY_MODEL_PATH`.

## Tests

Tests are offline and hardware-free (fake clients, temp SQLite DBs, injected clocks/notifiers/audio doubles; no real microphone, speaker, OS process, toast, or network access):

```sh
.venv/bin/python3 -m pytest -q
```
