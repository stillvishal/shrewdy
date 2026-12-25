# Jarvis

Local AI assistant powered by `llama-server`. Phase 1 is a text CLI with a Jarvis persona and live date/time awareness.

## Prerequisites

Python 3.10+ and `llama-server` running on port 9931, for example:

```powershell
llama-server -m "D:\torrent\Qwen3-4B-Q4_K_M.gguf" --port 9931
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

In the CLI: `exit`/`quit` to leave, `/clear` to reset conversation history.

## Tests

```sh
python -m pytest
```
