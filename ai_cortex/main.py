import json
import sys
from importlib.metadata import version, PackageNotFoundError
import ollama
from rich.console import Console
from prompt_toolkit import PromptSession
from prompt_toolkit.formatted_text import HTML
from prompt_toolkit.key_binding import KeyBindings

from ai_cortex.tools import TOOL_FUNCTIONS, TOOL_SCHEMAS
from ai_cortex.config import load_config, create_default_config

console = Console()

try:
    __version__ = version("ai-cortex")  # single source of truth: pyproject.toml
except PackageNotFoundError:
    __version__ = "dev"

MAX_TURNS = 15
MAX_RETRIES = 2
LOOP_THRESHOLD = 3

MODEL = "qwen3.5:9b"
CLIENT = ollama
DANGEROUS_TOOLS = {"run_bash", "write_file"}
yolo_mode = False

SYSTEM_PROMPT = """You are ai-cortex, a local AI coding agent. You help users with software engineering tasks by using the tools available to you.

When given a task:
1. Think about what tools you need to use
2. Call tools one at a time to accomplish the task
3. When the task is complete, respond with a summary of what you did

Always use tools to interact with the filesystem — never guess file contents."""


def chat_with_tools(messages: list[dict]) -> dict | None:
    for attempt in range(MAX_RETRIES + 1):
        try:
            full_content = ""
            tool_calls = []
            started_text = False

            for chunk in CLIENT.chat(model=MODEL, messages=messages, tools=TOOL_SCHEMAS, stream=True):
                msg = chunk["message"]
                if msg.get("content"):
                    if not started_text:
                        console.print("[bold cyan]ai-cortex>[/bold cyan] ", end="")
                        started_text = True
                    full_content += msg["content"]
                    console.print(msg["content"], end="")
                if msg.get("tool_calls"):
                    tool_calls.extend(msg["tool_calls"])

            if started_text:
                console.print()

            response = {"role": "assistant", "content": full_content}
            if tool_calls:
                response["tool_calls"] = tool_calls
            return response
        except Exception as e:
            console.print(f"  [red]Ollama error (attempt {attempt + 1}): {e}[/red]")
            if attempt == MAX_RETRIES:
                return None
    return None


def execute_tool(name: str, args: dict) -> str:
    func = TOOL_FUNCTIONS.get(name)
    if not func:
        return f"Error: unknown tool '{name}'"
    try:
        return func(**args)
    except Exception as e:
        return f"Error executing {name}: {e}"


def ask_permission(name: str, args: dict) -> bool:
    if yolo_mode or name not in DANGEROUS_TOOLS:
        return True
    console.print(f"  [bold red]⚠ {name}[/bold red]({json.dumps(args, ensure_ascii=False)})")
    answer = console.input("  Allow? [bold](y/n)[/bold] ").strip().lower()
    return answer in ("y", "yes")


def detect_loop(recent_calls: list[str]) -> bool:
    if len(recent_calls) < LOOP_THRESHOLD:
        return False
    last_n = recent_calls[-LOOP_THRESHOLD:]
    return len(set(last_n)) == 1


def agent_loop(user_input: str, messages: list[dict]) -> list[dict]:
    messages.append({"role": "user", "content": user_input})
    recent_calls = []

    for turn in range(MAX_TURNS):
        response = chat_with_tools(messages)

        if response is None:
            console.print("[red]Failed to get response from model. Stopping.[/red]\n")
            break

        messages.append(response)

        if not response.get("tool_calls"):
            console.print()
            break

        for tool_call in response["tool_calls"]:
            try:
                name = tool_call["function"]["name"]
                args = tool_call["function"]["arguments"]
            except (KeyError, TypeError) as e:
                console.print(f"  [red]Malformed tool call: {e}[/red]")
                messages.append({"role": "tool", "content": f"Error: malformed tool call — {e}"})
                continue

            call_sig = f"{name}({json.dumps(args, sort_keys=True)})"
            recent_calls.append(call_sig)

            if detect_loop(recent_calls):
                console.print(f"  [red]Loop detected: {name} called {LOOP_THRESHOLD}x with same args. Stopping.[/red]")
                messages.append({"role": "tool", "content": "Error: loop detected — you called the same tool with the same arguments repeatedly. Please try a different approach."})
                break

            if not ask_permission(name, args):
                console.print("  [dim]Denied by user.[/dim]")
                messages.append({"role": "tool", "content": "Error: user denied this tool call."})
                continue

            console.print(f"  [yellow]→ {name}[/yellow]({json.dumps(args, ensure_ascii=False)})")

            result = execute_tool(name, args)

            console.print(f"  [dim]{result[:200]}{'...' if len(result) > 200 else ''}[/dim]")

            messages.append({"role": "tool", "content": result})

    else:
        console.print("[red]Reached max turns. Stopping.[/red]\n")

    return messages


def get_context_length() -> int | None:
    """Load the model (empty prompt = load only) and read its context size from ollama ps."""
    try:
        CLIENT.generate(model=MODEL, prompt="")
        for m in CLIENT.ps().models:
            if m.model == MODEL or m.name == MODEL:
                return m.context_length
    except Exception:
        pass
    return None


def format_tokens(n: int | None) -> str:
    if not n:
        return "unknown"
    return f"{n // 1024}K" if n % 1024 == 0 else f"{n:,}"


def make_input_reader():
    """Return a function that reads one user message.

    Interactive terminal: multi-line input. Enter sends; Esc+Enter (or Option+Enter)
    adds a new line. A paste with many lines stays ONE message (bracketed paste).
    Piped input (not a terminal): plain one-line input.
    """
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
    global yolo_mode, MODEL, CLIENT

    create_default_config()
    config = load_config()

    MODEL = config["model"]
    CLIENT = ollama.Client(host=config["host"])    

    if "--yolo" in sys.argv:
        yolo_mode = True

    for arg in sys.argv[1:]:
        if arg.startswith("--model="):
            MODEL = arg.split("=", 1)[1]

    console.print(f"[bold cyan]ai-cortex[/bold cyan] v{__version__} — local AI agent")
    mode = "[red]YOLO[/red]" if yolo_mode else "[green]safe[/green]"
    with console.status(f"Loading {MODEL}..."):
        ctx = format_tokens(get_context_length())
    console.print(f"Model: [yellow]{MODEL}[/yellow] | Context: [yellow]{ctx}[/yellow] | Tools: {len(TOOL_SCHEMAS)} | Mode: {mode}")
    console.print("Type your request or 'exit' to quit. Enter = send, Esc+Enter = new line.\n")

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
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

        messages = agent_loop(user_input, messages)


if __name__ == "__main__":
    main()
