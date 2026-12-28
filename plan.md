Here is the complete master plan for everything you want in **Shrewdy**, organized by feature, the exact tech stack that fits your **HP Victus (RTX 4050, 6 GB VRAM)**, and a step-by-step build order so you don't overwhelm yourself.

---

### 1. Everything You Want in Shrewdy (Feature + Tech Stack)

| Feature | What It Does | Tech Stack (Local, 6 GB VRAM Friendly) |
| --- | --- | --- |
| **Core Brain & Personality** | Runs locally with a witty, sharp persona (no RL needed). | `Qwen3-4B-Q4_K_M.gguf` via `llama-server` (`localhost:9931`) + Python (`FastAPI` or `requests`) + custom **System Prompt** |
| **Desktop Automation** | Opens folders, edits files, launches Chrome, Spotify, and games (Apex Legends, Dota 2, Ghost of Tsushima). | Python `subprocess` / `os.startfile()` + `tool_calls` (function calling) + Steam URLs (`steam://rungameid/...`) + auto-stop `llama-server` on game launch to free VRAM |
| **Long-Term Memory** | Remembers your profile, preferences, past chats, and project notes across sessions. | **SQLite** (fixed facts & profile injected into system prompt) + **Vector DB** (`ChromaDB` or `sqlite-vec`) for **RAG** on past chats/notes |
| **Alarms & Reminders** | Siri-style timed alerts and reminders that survive reboots and don't hurt gaming FPS. | **SQLite** (`reminders` table) + `APScheduler` (CPU background loop) + `win11toast` (Windows popups) + `winsound` / `Piper` TTS |
| **PDF Reader & Generator** | Reads PDFs to generate structured notes; turns your data into downloadable `.pdf` files. | **Read:** `PyMuPDF` (`fitz`) or `pypdf` (chunking/RAG for long docs) <br>

<br> **Write:** `reportlab`, `fpdf2`, or `WeasyPrint` (Markdown/HTML → PDF) |
| **Voice Control (Hands-Free)** | Always-on *"Hey Shrewdy"* wake word, speech-to-text, and voice replies—all on CPU so it leaves your GPU free. | **Wake word:** `openWakeWord` or `Picovoice Porcupine` <br>

<br> **STT:** `faster-whisper` (`tiny`/`base` on CPU) <br>

<br> **TTS:** `Piper` or `pyttsx3` |
| **Image Reading (Vision)** | Reads screenshots, error logs, or photos. | **Option A (Lightest):** `pytesseract` / `EasyOCR` (text extraction) <br>

<br> **Option B (Full Vision):** Swap to `Qwen2.5-VL-3B` or `Gemma-3-4B-it` with `--mmproj` |
| **Image Generation** | Creates wallpapers/images from text prompts. | **Local:** `FLUX.2 [klein] 4B` (GGUF `Q4_K_M`, ~2.6 GB) or `SD 1.5 / SD Turbo` via ComfyUI API / `diffusers` (pause `llama-server` while generating) <br>

<br> **Or Cloud:** OpenRouter / Hugging Face API |

---

### 2. Progressive Build Roadmap (Build in This Order)

#### Phase 1: Core Text Assistant + Personality (Weekend 1)

* Fix your startup command by passing the real path to your `.gguf` file (`llama serve -m "C:\actual\path\Qwen3-4B-Q4_K_M.gguf"`).
* Write a small Python CLI/script that talks to `http://localhost:9931/v1/chat/completions`.
* Add a **system prompt** giving Shrewdy his personality and dynamically inject the current date/time (`datetime.now()`).

#### Phase 2: Tool Calling & Desktop Control (Week 2)

* Wire up autonomous OpenAI-style `tool_calls` handling in your Python wrapper using `llama-server --jinja` and a native bounded Python loop (no LangChain/LangGraph).
* Build your first 3 tools: `open_folder()`, `launch_app()` (Chrome/Spotify), and `launch_game()` (Apex/Dota 2), with strict Pydantic argument validation and safe error tool messages.
* Add the **VRAM safety switch** inside `launch_game()` so it automatically kills `llama-server` right after launching a game.

#### Phase 3: Persistent Memory & Reminders (Week 3)

* Set up a single **SQLite** database file (`shrewdy.db`) with two tables: `facts` (user profile) and `reminders`.
* Inject the `facts` table into every system prompt so Shrewdy "knows" you.
* Add a `set_reminder()` tool and a tiny background thread with `APScheduler` + `win11toast` so alarms pop up even when `llama-server` is off.

#### Phase 4: PDF Notes & RAG (Week 4)

* Add `read_pdf_notes()` using `PyMuPDF` and `create_pdf()` using `fpdf2` or `WeasyPrint`.
* Add a local vector store (`ChromaDB` or `sqlite-vec`) to index long PDFs and past chat summaries so you never hit your `-c` context limit.

#### Phase 5: Hands-Free Voice (Week 5)

* Bolt on `openWakeWord` → `faster-whisper` (CPU) → `Piper` TTS in front of your existing Phase 1–4 pipeline.
* Keep all audio models on **CPU** so they don't touch your RTX 4050's 6 GB VRAM.

#### Phase 6: Vision & Image Gen (Optional Add-ons)

* Add `EasyOCR` / `pytesseract` first if you mainly want Shrewdy to read code/error screenshots.
* Only add **local image generation** (`FLUX.2 [klein] 4B` or ComfyUI) or a full VLM once Phases 1–5 feel rock solid—with a quick VRAM-swap helper that pauses `llama-server` while generating images.

---

### 3. Current Implementation Status (Phases 7–9 & Hardening)

Phases 1–5 are implemented, Phase 6 remains optional/not implemented, and the following completed work extends the original plan:

* **Phase 7 — Desktop GUI:** FastAPI backend + pywebview window (`shrewdy/desktop.py`), static glass UI in `shrewdy/ui/`, and Windows launcher `scripts/start-shrewdy-gui.bat`.
* **Phase 8 — Composer avatar:** animated peeking inline-SVG persona in the composer with idle/typing/thinking/listening/replying states.
* **Lazy EasyOCR:** EasyOCR stays lazy-loaded inside `shrewdy/api/server.py::_get_ocr_reader()` and is initialized only on the first actual OCR request—never at module import or FastAPI startup—so the server boots immediately even when PyTorch/EasyOCR is installed.
* **Desktop startup hardening:** `shrewdy/desktop.py` uses `READY_TIMEOUT = 60.0` and `READY_REQUEST_TIMEOUT = 5.0`; `wait_for_server()` accepts any HTTP 200 from `/health` without requiring `llama-server` to be online. `maybe_start_llama_server()` checks port `9931` and, when free and `SHREWDY_MODEL_PATH` points to an existing file, starts `llama-server`/`llama serve` in the background with the RTX 4050 flags and logs every skip/start/warning outcome. `stop_llama_server()` stops only the process Shrewdy spawned, using `taskkill /PID <pid> /T /F` on Windows to terminate the whole process tree.
* **Frozen data paths:** Frozen PyInstaller builds store mutable data (`shrewdy.db`, logs, uploads, app cache) under `%APPDATA%\Shrewdy`, creating the directory as needed; source/test behavior is unchanged.
* **Phase 9 — Windows packaging:** `packaging/Shrewdy.spec` builds a `--onedir --windowed` PyInstaller bundle (`dist\Shrewdy\Shrewdy.exe`) including `shrewdy/ui/*` (`bg.jpg`) and default voice assets (`wake.wav`, `.onnx`, `.onnx.json`). `packaging/installer.iss` packages `dist\Shrewdy\` with Inno Setup (`PrivilegesRequired=lowest`, per-user install) into `dist\ShrewdySetup.exe` with Start Menu/optional Desktop shortcuts and a clean uninstaller; `bg.jpg` and `wake.wav` are bundled through to `ShrewdySetup.exe`. `scripts/build-windows.bat` (CRLF) runs PyInstaller with the dedicated Windows env and reminds the user to run `iscc packaging\installer.iss`.
* **Autonomous tool calling (Part 2):** `ShrewdyClient` sends `tools`, `tool_choice: "auto"`, and `parallel_tool_calls: false`; `run_turn()` runs a bounded `while` loop (`MAX_TOOL_STEPS = MAX_TOOL_ROUNDS = 5`, tool-selection temperature `0.15`) preserving assistant `tool_calls`/IDs and appending `role: "tool"` results. Tool arguments are validated with strict Pydantic models in `shrewdy/tools/registry.py`; unknown tools, malformed JSON, and invalid arguments become structured error results. `maybe_start_llama_server()` and both Windows launchers pass `--jinja`.
* **Runtime settings & first-run setup:** SQLite `settings` adds `model_path`, `llama_server_path`, and `setup_completed`; `GET/POST /api/settings` validate `.gguf`/executable paths and return `restart_required` on path changes; `POST /api/browse-file` opens safe native pickers (`gguf`/`exe`/`onnx`); the Settings modal and automatic first-run modal expose these fields; `maybe_start_llama_server()` resolves DB settings before env/PATH fallbacks.
* **Verification:** 545 unit tests passing with `.venv/bin/python3 -m pytest -q`.

