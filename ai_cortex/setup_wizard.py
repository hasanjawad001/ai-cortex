import json
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Callable

from prompt_toolkit import prompt as pt_prompt
from rich.console import Console
from rich.markup import escape

from ai_cortex.config import CONFIG_FILE, save_config
from ai_cortex.llm import make_backend

PROBE_TIMEOUT = 5
SHOW_CAPABILITIES_LIMIT = 25
PROVIDER_LABELS = {
    "ollama": "Ollama",
    "openai": "OpenAI-compatible (e.g. vLLM, LM Studio, llama.cpp)",
    "anthropic": "Anthropic-compatible",
}


@dataclass
class ModelInfo:
    id: str
    note: str = ""
    supports_tools: bool | None = None


@dataclass
class Detection:
    status: str
    provider: str | None = None
    host: str | None = None
    models: list[ModelInfo] = field(default_factory=list)


def normalize_url(url: str) -> str:
    url = url.strip().rstrip("/")
    if url and "://" not in url:
        url = "http://" + url
    return url


def base_url(url: str) -> str:
    return url.removesuffix("/v1")


def http_json(method: str, url: str, headers: dict | None = None, body: dict | None = None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method, headers={
        "Content-Type": "application/json", "User-Agent": "ai-cortex-setup", **(headers or {}),
    })
    try:
        with urllib.request.urlopen(req, timeout=PROBE_TIMEOUT) as resp:
            status, raw = resp.status, resp.read()
    except urllib.error.HTTPError as e:
        status, raw = e.code, e.read()
    except Exception:
        return None, None
    try:
        return status, json.loads(raw or b"null")
    except (json.JSONDecodeError, UnicodeDecodeError):
        return status, None


def format_size(n: int | None) -> str:
    return f"{n / 1e9:.1f} GB" if n else ""


def probe_ollama(base: str) -> Detection | None:
    status, data = http_json("GET", f"{base}/api/tags")
    if status != 200 or not isinstance(data, dict) or not isinstance(data.get("models"), list):
        return None
    models = []
    for i, m in enumerate(data["models"]):
        name = m.get("name") or m.get("model")
        if not name:
            continue
        info = ModelInfo(id=name, note=format_size(m.get("size")))
        if i < SHOW_CAPABILITIES_LIMIT:
            s, show = http_json("POST", f"{base}/api/show", body={"model": name})
            caps = show.get("capabilities") if s == 200 and isinstance(show, dict) else None
            if isinstance(caps, list):
                info.supports_tools = "tools" in caps
        models.append(info)
    return Detection(status="ok", provider="ollama", host=base, models=models)


def anthropic_headers(api_key: str | None) -> dict:
    return {"x-api-key": api_key or "not-needed", "anthropic-version": "2023-06-01"}


def probe_models_endpoint(url: str, api_key: str | None) -> Detection | None:
    v1 = url if url.endswith("/v1") else base_url(url) + "/v1"
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    headers.update(anthropic_headers(api_key))
    status, data = http_json("GET", f"{v1}/models", headers=headers)
    if status in (401, 403):
        return Detection(status="auth")
    if status != 200 or not isinstance(data, dict) or not isinstance(data.get("data"), list):
        return None
    items = [m for m in data["data"] if isinstance(m, dict) and m.get("id")]
    is_anthropic = data.get("object") != "list" and ("has_more" in data or any(m.get("type") == "model" for m in items))
    models = []
    for m in items:
        ctx = m.get("max_model_len")
        models.append(ModelInfo(id=m["id"], note=f"context {ctx:,}" if isinstance(ctx, int) else ""))
    if is_anthropic:
        return Detection(status="ok", provider="anthropic", host=base_url(url), models=models)
    return Detection(status="ok", provider="openai", host=v1, models=models)


def probe_anthropic_messages(url: str, api_key: str | None) -> Detection | None:
    status, data = http_json("POST", f"{base_url(url)}/v1/messages", headers=anthropic_headers(api_key),
                             body={"model": "ai-cortex-probe", "max_tokens": 1,
                                   "messages": [{"role": "user", "content": "hi"}]})
    if not isinstance(data, dict) or data.get("type") not in ("message", "error"):
        return None
    error_type = (data.get("error") or {}).get("type") if data.get("type") == "error" else None
    if status in (401, 403) or error_type in ("authentication_error", "permission_error"):
        return Detection(status="auth")
    return Detection(status="ok", provider="anthropic", host=base_url(url))


def detect_server(url: str, api_key: str | None = None) -> Detection:
    url = normalize_url(url)
    found = probe_ollama(base_url(url))
    if found:
        return found
    found = probe_models_endpoint(url, api_key)
    if found and found.status == "ok":
        return found
    needs_auth = bool(found)
    anthropic = probe_anthropic_messages(url, api_key)
    if anthropic:
        return anthropic
    if needs_auth:
        return Detection(status="auth")
    status, _ = http_json("GET", url)
    return Detection(status="unreachable" if status is None else "unknown")


def default_ask(label: str, default: str = "") -> str:
    suffix = f" [{default}]" if default else ""
    answer = pt_prompt(f"{label}{suffix}: ").strip()
    return answer or default


def default_ask_secret(label: str) -> str:
    return pt_prompt(f"{label}: ", is_password=True).strip()


def ask_yes_no(ask: Callable, label: str, default_yes: bool) -> bool:
    answer = ask(f"{label} (y/n)", "y" if default_yes else "n").lower()
    return answer.startswith("y")


def choose_provider(ask: Callable, out: Console) -> str:
    keys = list(PROVIDER_LABELS)
    out.print("Which API does this server speak?")
    for i, key in enumerate(keys, 1):
        out.print(f"  {i}) {PROVIDER_LABELS[key]}")
    while True:
        answer = ask("Pick a number", "2")
        if answer.isdigit() and 1 <= int(answer) <= len(keys):
            return keys[int(answer) - 1]
        out.print("[red]Please enter a number from the list.[/red]")


def choose_model(models: list[ModelInfo], current_model: str, ask: Callable, out: Console) -> str:
    if not models:
        while True:
            name = ask("Model name", current_model)
            if name:
                return name
    out.print("Models on this server:")
    for i, m in enumerate(models, 1):
        details = [d for d in (m.note, "no tool support" if m.supports_tools is False else "") if d]
        extra = f" [dim]({escape(', '.join(details))})[/dim]" if details else ""
        out.print(f"  {i}) {escape(m.id)}{extra}")
    ids = [m.id for m in models]
    default = str(ids.index(current_model) + 1) if current_model in ids else "1"
    while True:
        answer = ask("Pick a model (number or name)", default)
        if answer.isdigit() and 1 <= int(answer) <= len(models):
            chosen = models[int(answer) - 1]
        elif answer in ids:
            chosen = models[ids.index(answer)]
        elif answer and not answer.isdigit():
            return answer
        else:
            out.print("[red]Please enter a number from the list or a model name.[/red]")
            continue
        if chosen.supports_tools is False and not ask_yes_no(
                ask, f"{chosen.id} does not support tool calling, which ai-cortex needs. Use it anyway?", False):
            continue
        return chosen.id


def test_connection(provider: str, host: str, model: str, api_key: str | None, max_tokens: int):
    backend = make_backend(provider, host, model, api_key, max_tokens)
    backend.chat([{"role": "user", "content": "Reply with the single word: OK"}], [], lambda _: None)


def run_setup(current: dict, ask: Callable = default_ask, ask_secret: Callable = default_ask_secret,
              out: Console | None = None, tester: Callable = test_connection) -> dict | None:
    out = out or Console()
    out.print("\n[bold cyan]ai-cortex setup[/bold cyan] — connect to the server that runs your model.")
    out.print(f"[dim]Press Enter to accept the value in {escape('[brackets]')}. Ctrl+C to cancel.[/dim]\n")
    try:
        while True:
            url = normalize_url(ask("Server URL", current.get("host") or "http://localhost:11434"))
            if not url:
                continue
            api_key = None
            with out.status("Checking server..."):
                found = detect_server(url)
            while found.status == "auth":
                out.print("[yellow]This server needs an API key.[/yellow]")
                api_key = ask_secret("API key (leave empty to change the URL)")
                if not api_key:
                    break
                with out.status("Checking key..."):
                    found = detect_server(url, api_key)
                if found.status == "auth":
                    out.print("[red]Key was rejected.[/red]")
            if found.status == "auth":
                continue
            if found.status == "unreachable":
                out.print(f"[red]Can't reach {escape(url)}.[/red] Check the address and that the server is running.\n")
                continue
            if found.status == "unknown":
                out.print("[yellow]The server answered, but its type couldn't be detected.[/yellow]")
                provider = choose_provider(ask, out)
                host = url
            else:
                provider, host = found.provider, found.host
                out.print(f"[green]✓[/green] Found: {PROVIDER_LABELS[provider]} at {escape(host)}")

            model = choose_model(found.models, current.get("model") or "", ask, out)
            max_tokens = int(current.get("max_tokens") or 8192)

            with out.status(f"Testing {model}... (the first load can take a while)"):
                try:
                    tester(provider, host, model, api_key, max_tokens)
                    error = None
                except Exception as e:
                    error = str(e)
            if error:
                out.print(f"[red]Test failed:[/red] {escape(error[:300])}")
                choice = ask("r = retry setup, s = save anyway, q = quit", "r").lower()
                if choice.startswith("q"):
                    out.print("Setup cancelled. Nothing was saved.")
                    return None
                if not choice.startswith("s"):
                    out.print()
                    continue
            else:
                out.print(f"[green]✓[/green] {escape(model)} replied.")

            config = {**current, "provider": provider, "host": host, "model": model,
                      "api_key": api_key, "max_tokens": max_tokens}
            save_config(config)
            out.print(f"[green]✓[/green] Saved to {escape(CONFIG_FILE)}")
            out.print("[dim]Run 'ai-cortex --setup' anytime to change server or model.[/dim]\n")
            return config
    except (KeyboardInterrupt, EOFError):
        out.print("\nSetup cancelled. Nothing was saved.")
        return None
