# AI-Cortex

An agentic CLI coding assistant powered by local LLMs via Ollama, or any OpenAI-compatible or Anthropic-compatible server (vLLM, LM Studio, llama.cpp, ...).

AI-Cortex gives you an agentic coding assistant that runs 100% locally — no API keys, no cloud, full privacy. It uses a local LLM (default: qwen3.5:9b) and an agentic loop that decides which tools to call, executes them, and feeds results back to the model until the task is done.

## Features

- **Agentic loop** — model autonomously decides which tools to call and chains them together
- **8 built-in tools** — `read_file`, `edit_file`, `write_file`, `run_bash`, `list_dir`, `search_files`, `fetch_url`, `web_search`
- **Web search** — `web_search` uses Exa's hosted search (no API key needed; an optional key raises limits) and pairs with `fetch_url` to read the full pages
- **Readable web pages** — `fetch_url` turns HTML into clean text (headings, lists, tables, code, links; no scripts or menus), reads long pages in chunks, and can `find` lines on a page
- **Targeted edits** — `edit_file` replaces exact text (tolerates trailing-space and line-number-prefix mistakes) and shows a diff before applying
- **Saved sessions** — every conversation is saved locally; continue the latest one with `--continue` or pick one with `--resume`
- **Learning from past sessions** — at startup, ai-cortex distills each saved session into short notes (context, rules, mistakes) and merges them into one file that is added to the system prompt, so it remembers what you told it
- **Context management** — when the conversation nears the model's context window, old tool outputs are shortened, older turns are summarized, and as a last resort the oldest turns are dropped
- **Streaming output** — responses appear token by token
- **Permission prompts** — asks before running bash commands, writing or editing files, fetching URLs, and searching the web
- **Loop detection** — catches the model repeating the same action
- **Error handling** — retries on failures, catches malformed tool calls
- **Any LLM server** — local or remote Ollama, any OpenAI-compatible API (e.g. vLLM), or any Anthropic Messages-compatible API
- **Guided setup** — on first run, asks for your server URL, detects the server type, lists its models and tests the connection
- **Configurable** — re-run `ai-cortex --setup` anytime, or override per session with CLI flags

## Prerequisites

- [Ollama](https://ollama.com/) installed and running with a model pulled (e.g. `ollama pull qwen3.5:9b`), **or**
- Access to an OpenAI-compatible server (e.g. vLLM) serving a model that supports tool calling

## Install

```bash
pip install ai-cortex
```

Or install from source:

```bash
git clone https://github.com/hasanjawad001/ai-cortex.git
cd ai-cortex
uv venv --python 3.12
source .venv/bin/activate (if unix) | .venv\Scripts\activate (if windows)
uv pip install -e .
```

## Usage

```bash
# Start ai-cortex (the first run walks you through setup)
ai-cortex

# Change server, model or API key later
ai-cortex --setup

# Continue your latest session in this folder, or pick a saved session
ai-cortex --continue
ai-cortex --resume

# Skip permission prompts
ai-cortex --yolo

# Use a different model
ai-cortex --model=llama3:8b

# Override the context window used for context management
ai-cortex --context-window=32768

# Use a remote Ollama server
ai-cortex --host=http://gpu-server:11434 --model=gemma3:27b

# Use a vLLM (or other OpenAI-compatible) server
ai-cortex --provider=openai --host=http://gpu-server:8000/v1 --model=Qwen/Qwen3-8B

# Use an Anthropic Messages-compatible server
ai-cortex --provider=anthropic --host=http://gpu-server:8001 --model=my-model
```

### Example

```
you> read pyproject.toml and tell me the project name
  → read_file({"path": "pyproject.toml"})
  [project]
  name = "ai-cortex"
  ...
ai-cortex> The project name is "ai-cortex", version 0.1.0.
```

## Configuration

The first time you run `ai-cortex`, a short setup asks for your server URL (Enter keeps the default `http://localhost:11434`). It detects whether the server is Ollama, OpenAI-compatible or Anthropic-compatible, lists the available models (flagging Ollama models without tool support), asks for an API key only if the server requires one, sends a test message, and saves the result. Run `ai-cortex --setup` anytime to change it.

```
ai-cortex setup — connect to the server that runs your model.
Server URL [http://localhost:11434]:
✓ Found: Ollama at http://localhost:11434
Models on this server:
  1) qwen3.5:9b (6.6 GB)
Pick a model (number or name) [1]:
✓ qwen3.5:9b replied.
✓ Saved to ~/.ai-cortex/config.yaml
```

Settings are stored in `~/.ai-cortex/config.yaml` (you can also edit it by hand):

```yaml
provider: ollama            # ollama | openai | anthropic
model: qwen3.5:9b
host: http://localhost:11434
api_key: null               # only if the server needs one
max_tokens: 8192            # max reply length (used by the anthropic provider)
context_window: null        # null = use the size the server reports
max_sessions: 50            # saved sessions to keep (0 = don't save)
max_turns: 50               # model replies per request before asking "keep going?"
bash_timeout: 300           # seconds a run_bash command may run before it is stopped
web_search: true            # false removes the web_search tool
exa_api_key: null           # optional; or set EXA_API_KEY
learning: true              # learn from past sessions at startup
learning_local_max_tokens: 1000   # notes per session
learning_global_max_tokens: 5000  # merged notes added to the system prompt
```

- **`provider: ollama`** — talks to an Ollama server (local or remote). Context size is read from the server at startup.
- **`provider: openai`** — talks to any OpenAI-compatible `/v1` API (vLLM, LM Studio, llama.cpp server, Ollama's own `/v1`). `/v1` is added to `host` automatically if missing. vLLM reports its context size (`max_model_len`); other servers show `unknown`.
- **`provider: anthropic`** — talks to any Anthropic Messages-compatible API (`/v1/messages`), e.g. an Anthropic-compatible gateway in front of vLLM, or Ollama (0.14+). A trailing `/v1` on `host` is removed automatically.
- `api_key` can also come from the `AI_CORTEX_API_KEY` environment variable, or `OPENAI_API_KEY` / `ANTHROPIC_API_KEY` depending on the provider.
- CLI flags override the file for one session: `--provider=`, `--host=`, `--model=`, `--api-key=`, `--max-tokens=`, `--context-window=`, `--max-turns=`, `--bash-timeout=`.
- `run_bash` commands that exceed `bash_timeout` are stopped together with any processes they started; very long command output is shortened (start and end kept).

For a remote Ollama, start it with `OLLAMA_HOST=0.0.0.0 ollama serve` so it accepts network connections. For vLLM, enable tool calling, e.g. `vllm serve <model> --enable-auto-tool-choice --tool-call-parser hermes`.

### Learning from past sessions

When ai-cortex starts, it looks for saved sessions it has not learned from yet (or that changed because you resumed them) and asks the model to write a short `<session>.learning_local.md` next to each (at most `learning_local_max_tokens`): durable **context**, **rules** you stated, and **mistakes** with their corrections. It then merges all of them into `~/.ai-cortex/learning_global.md` (at most `learning_global_max_tokens`, newest notes win conflicts) and adds that to the system prompt of every new session. Each session is learned from only once, the merged file is rebuilt only when something changed, and a session's notes are deleted together with the session. The first run may take a while if you already have many sessions; a progress line is shown and Ctrl+C skips the rest until next start. Everything stays on your machine (private files); set `learning: false` to turn it off. `learning_global.md` is regenerated automatically, so edits to it are overwritten.

### Web search

`web_search` sends your query to Exa's hosted search endpoint (`https://mcp.exa.ai/mcp`), the same keyless service OpenCode uses, and returns the top results with short excerpts. The model then reads the most useful page with `fetch_url`. It works without an API key; if you hit the free limit, add a key from Exa as `exa_api_key` in the config or the `EXA_API_KEY` environment variable. Queries leave your machine, so ai-cortex asks before each search in safe mode; set `web_search: false` to remove the tool entirely.

### Commands

Inside a session: `/context` shows how much of the context budget is used, `/clear` starts a fresh conversation, `/resume` switches to a saved session, `/learning` shows what was learned from past sessions, `/help` lists commands, `exit` quits.

### Sessions

Each run of `ai-cortex` is a session, saved after every turn to `~/.ai-cortex/sessions/` (one JSON file per session, readable only by you; nothing leaves your machine). Sessions where you typed nothing are not saved. Only the newest 50 (by last use) are kept — set `max_sessions` in the config to change this, or `0` to turn saving off. A resumed session gets a fresh system prompt (today's date, current folder), and if it is too long for the model, context management shortens or summarizes it automatically. Saved sessions can contain file contents and command output from your work, so treat that folder as private.

## How It Works

1. You type a request
2. The LLM decides which tool(s) to call
3. AI-Cortex executes the tool and feeds the result back
4. The LLM either calls another tool or responds with a summary
5. Repeat until done. After `max_turns` replies (default 50) it asks whether to keep going

## Development

```bash
uv pip install -e . pytest
pytest
```

Tests use fake model servers and a temporary config directory, so they never touch your real `~/.ai-cortex/config.yaml` and don't need a running model.

## License

MIT
