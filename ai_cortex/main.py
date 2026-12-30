import datetime
import difflib
import json
import os
import platform
import sys
from importlib.metadata import version, PackageNotFoundError
from rich.console import Console
from rich.markup import escape
from prompt_toolkit import PromptSession
from prompt_toolkit.formatted_text import HTML
from prompt_toolkit.key_binding import KeyBindings

from ai_cortex import learning, search, tools
from ai_cortex.tools import TOOL_FUNCTIONS, TOOL_SCHEMAS
from ai_cortex.config import DEFAULTS, config_exists, load_config, resolve_api_key, save_config
from ai_cortex.context import ContextManager, make_summarizer
from ai_cortex.llm import make_backend
from ai_cortex import sessions
from ai_cortex.setup_wizard import run_setup

console = Console()

try:
    __version__ = version("ai-cortex")
except PackageNotFoundError:
    __version__ = "dev"

MAX_TURNS = 50
MAX_RETRIES = 2
LOOP_THRESHOLD = 3
MAX_EMPTY_NUDGES = 2
EMPTY_REPLY_NUDGE = (
    "Your last reply was empty. Continue the task now: either call a tool, "
    "or give your final answer to my original question."
)

BACKEND = None
LEARNED = ""
ACTIVE_TOOLS = list(TOOL_SCHEMAS)
SESSION = None
MAX_SESSIONS = sessions.DEFAULT_MAX_SESSIONS
RESUME_LIST_LIMIT = 15
PREVIEW_CHARS = 200
CONTEXT = ContextManager(None)
DANGEROUS_TOOLS = {"run_bash", "write_file", "edit_file", "fetch_url", "web_search"}
PREVIEW_MAX_LINES = 30
yolo_mode = False

SYSTEM_PROMPT_TEMPLATE = """You are ai-cortex, a local AI agent running in the user's terminal. You help with software engineering and with questions about the user's files, using the tools available to you.

Environment:
- Current directory: {cwd}
- OS: {os_name}
- Today's date: {date}

How to work:
1. Use tools to look at files. Never guess file contents.
2. Finding information in files:
   - Start with search_files (it works on a single file or a directory), not read_file: reading a big file from the top wastes context. Try several related keywords in one regex, e.g. 'timeout|retry|max_attempts'.
   - Then read_file with offset/limit around the matching line numbers to get the full details.
   - read_file returns at most 200 lines per call. If it says more lines remain, the answer may be in the part you have NOT read yet: search or keep reading before you answer.
3. Only say something is "not found" after you have searched for it with search_files using several keywords.
4. To change part of an existing file, read it, then use edit_file. Use write_file only to create a new file or rewrite one completely.
5. For current information or anything not in the user's files, use web_search, then read the most relevant result with fetch_url before answering.
6. Call tools one at a time.
7. Answering:
   - Answer directly. Talk to the user as "you"; their files describe their work, not yours.
   - If the user asks for a length (e.g. "in 3 lines"), use exactly that many lines.
   - Fill the answer with the most useful concrete details you found: exact names, dates, numbers, file paths, and what still needs to be done. Prefer specifics over general statements.
   - Only state what the sources say; keep conditions attached to the facts they belong to."""


LEARNED_SECTION = """

What you learned from previous sessions with this user (use it when relevant; the user's current instructions take priority):
{learned}"""


def build_system_prompt() -> str:
    prompt = SYSTEM_PROMPT_TEMPLATE.format(
        cwd=os.getcwd(),
        os_name=f"{platform.system()} {platform.release()}",
        date=datetime.date.today().isoformat(),
    )
    return prompt + LEARNED_SECTION.format(learned=LEARNED) if LEARNED.strip() else prompt


def learning_chat(messages: list[dict]) -> str:
    return BACKEND.chat(messages, [], lambda _: None)["content"]


def update_learning(config: dict) -> str:
    total = len(learning.pending_sessions())
    try:
        with console.status("Checking previous sessions...") as status:
            def progress(i, n, data):
                status.update(f"Learning from previous sessions {i}/{n}: {escape(data.get('title') or data['id'])} "
                              "(Ctrl+C to skip the rest)")
            report = learning.run_learning(
                learning_chat, CONTEXT.context_window,
                int(config.get("learning_local_max_tokens") or learning.DEFAULT_LOCAL_MAX_TOKENS),
                int(config.get("learning_global_max_tokens") or learning.DEFAULT_GLOBAL_MAX_TOKENS),
                progress)
    except KeyboardInterrupt:
        console.print("[yellow]Learning paused; it will continue next time you start ai-cortex.[/yellow]")
        return learning.read_global()
    if total:
        failed = f", {len(report.failed)} failed" if report.failed else ""
        console.print(f"[dim]Learned from {len(report.learned)} previous session(s){failed}.[/dim]")
    return report.global_text


def chat_with_tools(messages: list[dict]) -> dict | None:
    for attempt in range(MAX_RETRIES + 1):
        started_text = False

        def on_text(text: str):
            nonlocal started_text
            if not started_text:
                console.print("[bold cyan]ai-cortex>[/bold cyan] ", end="")
                started_text = True
            console.print(escape(text), end="")

        try:
            response = BACKEND.chat(messages, ACTIVE_TOOLS, on_text)
            if started_text:
                console.print()
            return response
        except Exception as e:
            if started_text:
                console.print()
            console.print(f"  [red]LLM error (attempt {attempt + 1}): {escape(str(e))}[/red]")
            if attempt == MAX_RETRIES:
                return None
    return None


def execute_tool(name: str, args: dict) -> str:
    func = TOOL_FUNCTIONS.get(name)
    if not func or name not in {t["function"]["name"] for t in ACTIVE_TOOLS}:
        return f"Error: unknown tool '{name}'"
    try:
        return func(**args)
    except Exception as e:
        return f"Error executing {name}: {e}"


def preview_lines(name: str, args: dict) -> list[str]:
    if name == "edit_file":
        old, new = str(args.get("old_text", "")), str(args.get("new_text", ""))
        return list(difflib.unified_diff(old.splitlines(), new.splitlines(), lineterm="", n=1))[2:]
    if name == "write_file":
        path, content = str(args.get("path", "")), str(args.get("content", ""))
        if os.path.isfile(path):
            with open(path, errors="replace") as f:
                current = f.read()
            return list(difflib.unified_diff(current.splitlines(), content.splitlines(), lineterm="", n=1))[2:]
        return [f"+{line}" for line in content.splitlines()]
    return []


def show_preview(name: str, args: dict):
    lines = preview_lines(name, args)
    for line in lines[:PREVIEW_MAX_LINES]:
        color = "green" if line.startswith("+") else "red" if line.startswith("-") else "dim"
        console.print(f"    [{color}]{escape(line)}[/{color}]")
    if len(lines) > PREVIEW_MAX_LINES:
        console.print(f"    [dim]... {len(lines) - PREVIEW_MAX_LINES} more lines[/dim]")


def ask_permission(name: str, args: dict) -> bool:
    if yolo_mode or name not in DANGEROUS_TOOLS:
        return True
    if name in ("edit_file", "write_file"):
        console.print(f"  [bold red]⚠ {escape(name)}[/bold red] {escape(str(args.get('path', '')))}")
        show_preview(name, args)
    else:
        console.print(f"  [bold red]⚠ {escape(name)}[/bold red]({escape(json.dumps(args, ensure_ascii=False))})")
    answer = console.input("  Allow? [bold](y/n)[/bold] ").strip().lower()
    return answer in ("y", "yes")


def detect_loop(recent_calls: list[str]) -> bool:
    if len(recent_calls) < LOOP_THRESHOLD:
        return False
    last_n = recent_calls[-LOOP_THRESHOLD:]
    return len(set(last_n)) == 1


def ask_keep_going() -> bool:
    if not sys.stdin.isatty():
        return False
    console.print(f"[yellow]The model has used {MAX_TURNS} replies on this request (max_turns).[/yellow]")
    answer = console.input("  Keep going? [bold](y/n)[/bold] ").strip().lower()
    return answer in ("y", "yes")


def agent_loop(user_input: str, messages: list[dict]) -> list[dict]:
    messages.append({"role": "user", "content": user_input})
    recent_calls = []
    empty_nudges = 0

    turns_used = total_turns = 0
    while True:
        if turns_used >= MAX_TURNS:
            if not ask_keep_going():
                console.print(f"[red]Stopped after {total_turns} model replies.[/red]\n")
                break
            turns_used = 0
        turns_used += 1
        total_turns += 1
        fitted, notes = CONTEXT.fit(messages)
        for note in notes:
            console.print(f"  [dim]{escape(note)}[/dim]")
        messages[:] = fitted

        response = chat_with_tools(messages)

        if response is None:
            console.print("[red]Failed to get response from model. Stopping.[/red]\n")
            break

        if not response.get("tool_calls") and not response["content"].strip():
            if empty_nudges < MAX_EMPTY_NUDGES:
                empty_nudges += 1
                messages.append({"role": "user", "kind": "nudge", "content": EMPTY_REPLY_NUDGE})
                continue
            console.print("[red]Model returned an empty reply. Try rephrasing.[/red]\n")
            break

        messages.append(response)

        if not response.get("tool_calls"):
            console.print()
            break

        for call in response["tool_calls"]:
            name, args = call["name"], call["arguments"]

            def reply(content: str):
                messages.append({"role": "tool", "tool_call_id": call["id"], "name": name, "content": content})

            if args is None:
                console.print(f"  [red]Malformed arguments for {escape(name)}[/red]")
                reply("Error: tool arguments were not valid JSON. Call the tool again with valid JSON arguments.")
                continue

            recent_calls.append(f"{name}({json.dumps(args, sort_keys=True)})")
            if detect_loop(recent_calls):
                console.print(f"  [red]Loop detected: {escape(name)} called {LOOP_THRESHOLD}x with same args.[/red]")
                reply("Error: loop detected — you called the same tool with the same arguments repeatedly. Try a different approach or answer with what you have.")
                continue

            if not ask_permission(name, args):
                console.print("  [dim]Denied by user.[/dim]")
                reply("Error: user denied this tool call.")
                continue

            console.print(f"  [yellow]→ {escape(name)}[/yellow]({escape(json.dumps(args, ensure_ascii=False))})")
            result = execute_tool(name, args)
            console.print(f"  [dim]{escape(result[:200])}{'...' if len(result) > 200 else ''}[/dim]")
            reply(result)


    return messages


def get_context_length() -> int | None:
    try:
        return BACKEND.context_length()
    except Exception:
        return None


def summarize_with_backend(messages: list[dict]) -> str:
    with console.status("Summarizing earlier conversation to save context..."):
        return BACKEND.chat(messages, [], lambda _: None)["content"]


def new_conversation() -> list[dict]:
    return [{"role": "system", "content": build_system_prompt()}]


def begin_new_session():
    global SESSION
    SESSION = sessions.start_session(os.getcwd(), getattr(BACKEND, "model", ""), getattr(BACKEND, "name", ""))


def persist(messages: list[dict]):
    if SESSION is None:
        return
    if BACKEND is not None:
        SESSION.model, SESSION.provider = BACKEND.model, BACKEND.name
    try:
        sessions.save_session(SESSION, messages, MAX_SESSIONS)
    except Exception as e:
        console.print(f"  [dim]could not save session: {escape(str(e))}[/dim]")


def shorten(text: str) -> str:
    text = " ".join((text or "").split())
    return text if len(text) <= PREVIEW_CHARS else text[:PREVIEW_CHARS - 1] + "…"


def resume_from(data: dict) -> list[dict]:
    global SESSION
    SESSION = sessions.session_from_data(data)
    console.print(f"[green]Resumed session[/green] {escape(sessions.describe(data))}")
    if data.get("cwd") and data["cwd"] != os.getcwd():
        console.print(f"[yellow]Note: it was started in {escape(data['cwd'])}; you are now in "
                      f"{escape(os.getcwd())}.[/yellow]")
    question, answer = sessions.last_exchange(data["messages"])
    if question:
        console.print(f"  [dim]last you> {escape(shorten(question))}[/dim]")
    if answer:
        console.print(f"  [dim]last ai-cortex> {escape(shorten(answer))}[/dim]")
    console.print()
    return new_conversation() + data["messages"]


def pick_session() -> dict | None:
    found = sessions.list_sessions(limit=RESUME_LIST_LIMIT)
    if not found:
        console.print("[dim]No saved sessions yet.[/dim]\n")
        return None
    here = os.getcwd()
    console.print("Recent sessions ([cyan]*[/cyan] = this folder):")
    current_id = SESSION.id if SESSION else None
    for i, data in enumerate(found, 1):
        mark = "[cyan]*[/cyan]" if data.get("cwd") == here else " "
        label = "  [green](current)[/green]" if data.get("id") == current_id else ""
        console.print(f"  {i:>2}) {mark} {escape(sessions.describe(data))}{label}")
    answer = console.input("Pick a session number (Enter to cancel): ").strip()
    if answer.isdigit() and 1 <= int(answer) <= len(found):
        chosen = found[int(answer) - 1]
        if chosen.get("id") == current_id:
            console.print("[dim]You are already in this session.[/dim]\n")
            return None
        return chosen
    console.print("[dim]Cancelled.[/dim]\n")
    return None


def handle_command(command: str, messages: list[dict]) -> list[dict]:
    name = command.split()[0].lower()
    if name == "/clear":
        begin_new_session()
        console.print("[dim]Conversation cleared. Started a new session.[/dim]\n")
        return new_conversation()
    if name == "/learning":
        text = learning.read_global()
        if text:
            console.print(f"[dim]From {escape(learning.global_path())}:[/dim]")
            console.print(escape(text) + "\n")
        else:
            console.print("[dim]Nothing learned yet. Learning runs when ai-cortex starts.[/dim]\n")
        return messages
    if name == "/resume":
        persist(messages)
        chosen = pick_session()
        return resume_from(chosen) if chosen else messages
    if name == "/context":
        used, budget = CONTEXT.usage(messages), CONTEXT.budget
        turns = sum(1 for m in messages if m["role"] == "user" and m.get("kind") is None)
        console.print(f"[dim]Context: ~{used:,} / {budget:,} tokens used "
                      f"({used * 100 // max(budget, 1)}% of budget; window {CONTEXT.context_window:,}), "
                      f"{turns} turns, {len(messages)} messages.[/dim]\n")
        return messages
    console.print("[dim]Commands: /context = show context usage, /clear = start a fresh conversation, "
                  "/resume = continue a saved session, /learning = show what was learned from past sessions, "
                  "exit = quit.[/dim]\n")
    return messages


def format_tokens(n: int | None) -> str:
    if not n:
        return "unknown"
    return f"{n // 1024}K" if n % 1024 == 0 else f"{n:,}"


def make_input_reader():
    if not sys.stdin.isatty():
        return lambda: console.input("[bold green]you>[/bold green] ")

    kb = KeyBindings()

    @kb.add("enter")
    def _(event):
        event.current_buffer.validate_and_handle()

    @kb.add("escape", "enter")
    def _(event):
        event.current_buffer.insert_text("\n")

    session = PromptSession(multiline=True, key_bindings=kb)
    return lambda: session.prompt(HTML("<ansigreen><b>you></b></ansigreen> "))


def main():
    global yolo_mode, BACKEND, CONTEXT, MAX_SESSIONS, MAX_TURNS, ACTIVE_TOOLS, LEARNED

    first_run = not config_exists()
    if "--setup" in sys.argv or first_run:
        if sys.stdin.isatty():
            if first_run:
                console.print("[bold cyan]Welcome to ai-cortex![/bold cyan] Let's connect it to your model server.")
            if run_setup(load_config(), out=console) is None:
                sys.exit(0)
        elif first_run:
            save_config(DEFAULTS)
        else:
            console.print("[red]--setup needs an interactive terminal.[/red]")
            sys.exit(1)

    config = load_config()

    if "--yolo" in sys.argv:
        yolo_mode = True

    for arg in sys.argv[1:]:
        for key in ("model", "host", "provider", "api_key", "max_tokens", "context_window", "max_turns", "bash_timeout"):
            if arg.startswith(f"--{key.replace('_', '-')}="):
                config[key] = arg.split("=", 1)[1]

    try:
        MAX_TURNS = max(1, int(config.get("max_turns") or DEFAULTS["max_turns"]))
        tools.BASH_TIMEOUT = max(1, int(config.get("bash_timeout") or DEFAULTS["bash_timeout"]))
        search.EXA_API_KEY = config.get("exa_api_key") or os.environ.get("EXA_API_KEY")
        if str(config.get("web_search", True)).lower() in ("false", "0", "no", "off"):
            ACTIVE_TOOLS = [t for t in TOOL_SCHEMAS if t["function"]["name"] != "web_search"]
    except (TypeError, ValueError):
        console.print("[red]max_turns and bash_timeout must be whole numbers.[/red]")
        sys.exit(1)

    try:
        BACKEND = make_backend(config["provider"], config["host"], config["model"],
                               resolve_api_key(config), config.get("max_tokens", 8192))
    except ValueError as e:
        console.print(f"[red]{escape(str(e))}[/red]")
        sys.exit(1)

    console.print(f"[bold cyan]ai-cortex[/bold cyan] v{__version__} — local AI agent")
    mode = "[red]YOLO[/red]" if yolo_mode else "[green]safe[/green]"
    with console.status(f"Connecting to {BACKEND.model}..."):
        detected = get_context_length()
    window = int(config.get("context_window") or detected or 0) or None
    CONTEXT = ContextManager(window, ACTIVE_TOOLS, make_summarizer(summarize_with_backend))
    ctx = format_tokens(window) if window else f"unknown (assuming {format_tokens(CONTEXT.context_window)})"
    console.print(f"Model: [yellow]{escape(BACKEND.model)}[/yellow] | Server: {BACKEND.name} @ {escape(BACKEND.host)} | Context: [yellow]{ctx}[/yellow]")
    console.print(f"Tools: {len(ACTIVE_TOOLS)} | Mode: {mode}")
    console.print("Type your request or 'exit' to quit. Enter = send, Esc+Enter = new line, /help = commands.\n")

    MAX_SESSIONS = int(config.get("max_sessions") if config.get("max_sessions") is not None
                       else sessions.DEFAULT_MAX_SESSIONS)
    if str(config.get("learning", True)).lower() not in ("false", "0", "no", "off"):
        LEARNED = update_learning(config)
    messages = new_conversation()
    begin_new_session()
    resume_arg = next((a for a in sys.argv[1:] if a.startswith("--resume=")), None)
    if "--continue" in sys.argv:
        latest = sessions.list_sessions(cwd=os.getcwd(), limit=1)
        if latest:
            messages = resume_from(latest[0])
        else:
            console.print("[dim]No saved session in this folder yet; starting a new one.[/dim]\n")
    elif resume_arg:
        data = sessions.load_session(resume_arg.split("=", 1)[1])
        if data:
            messages = resume_from(data)
        else:
            console.print(f"[red]No saved session with id {escape(resume_arg.split('=', 1)[1])}.[/red]\n")
    elif "--resume" in sys.argv:
        chosen = pick_session()
        if chosen:
            messages = resume_from(chosen)
    read_input = make_input_reader()

    while True:
        try:
            user_input = read_input()
        except (KeyboardInterrupt, EOFError):
            console.print("\nBye!")
            break

        if user_input.strip().lower() in ("exit", "quit"):
            console.print("Bye!")
            break

        if not user_input.strip():
            continue

        if user_input.strip().startswith("/"):
            messages = handle_command(user_input.strip(), messages)
            continue

        messages = agent_loop(user_input, messages)
        persist(messages)


if __name__ == "__main__":
    main()
