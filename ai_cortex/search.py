import json
import re
import socket
import urllib.error
import urllib.parse
import urllib.request

from ai_cortex.web import USER_AGENT

EXA_MCP_ENDPOINT = "https://mcp.exa.ai/mcp"
EXA_TOOL = "web_search_exa"
EXA_API_KEY = None
SEARCH_TIMEOUT = 25
SEARCH_MAX_BYTES = 256 * 1024
DEFAULT_NUM_RESULTS = 5
MAX_NUM_RESULTS = 10
RESULT_EXCERPT_CHARS = 1500
KEY_HINT = "Add a free Exa API key as exa_api_key in ~/.ai-cortex/config.yaml or the EXA_API_KEY environment variable."


def search_url() -> str:
    if not EXA_API_KEY:
        return EXA_MCP_ENDPOINT
    return EXA_MCP_ENDPOINT + "?" + urllib.parse.urlencode({"exaApiKey": EXA_API_KEY})


def extract_rpc_message(body: str) -> dict | None:
    def parse(payload: str):
        payload = payload.strip()
        if not payload.startswith("{"):
            return None
        try:
            message = json.loads(payload)
        except json.JSONDecodeError:
            return None
        if not isinstance(message, dict) or "method" in message:
            return None
        return message if ("result" in message or "error" in message) else None

    message = parse(body)
    if message:
        return message
    data_lines = []
    for line in (body + "\n\n").splitlines():
        if line.startswith("data:"):
            data_lines.append(line[5:].lstrip())
        elif not line.strip() and data_lines:
            message = parse("\n".join(data_lines))
            if message:
                return message
            data_lines = []
    return None


def field(block: str, name: str) -> str | None:
    match = re.search(rf"^{name}:\s*(.+)$", block, re.MULTILINE)
    value = match.group(1).strip() if match else None
    return None if value in (None, "", "N/A") else value


def parse_results(text: str) -> list[dict]:
    results = []
    for block in re.split(r"\n\n---\n\n", text):
        url = field(block, "URL")
        if not url:
            continue
        content = re.search(r"^(?:Highlights|Text):\s*\n?([\s\S]*)$", block, re.MULTILINE)
        results.append({
            "url": url,
            "title": field(block, "Title"),
            "published": (field(block, "Published") or "")[:10] or None,
            "content": content.group(1).strip() if content else "",
        })
    return results


def excerpt(text: str) -> str:
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    if len(text) <= RESULT_EXCERPT_CHARS:
        return text
    cut = text.rfind("\n", 0, RESULT_EXCERPT_CHARS)
    return text[:cut if cut > RESULT_EXCERPT_CHARS // 2 else RESULT_EXCERPT_CHARS].rstrip() + "\n   [...]"


def format_results(query: str, results: list[dict]) -> str:
    lines = [f'[web_search: "{query}" — {len(results)} result{"s" if len(results) != 1 else ""}]']
    for i, r in enumerate(results, 1):
        lines.append("")
        lines.append(f"{i}. {r['title'] or r['url']}")
        lines.append(f"   URL: {r['url']}" + (f"  (published {r['published']})" if r["published"] else ""))
        if r["content"]:
            lines.append("   " + excerpt(r["content"]).replace("\n", "\n   "))
    lines.append("")
    lines.append("[These are excerpts. Use fetch_url on a result URL to read the full page; add find to jump to a topic.]")
    return "\n".join(lines)


def call_exa(query: str, num_results: int) -> tuple[str | None, str | None]:
    payload = {"jsonrpc": "2.0", "id": 1, "method": "tools/call",
               "params": {"name": EXA_TOOL, "arguments": {"query": query, "numResults": num_results}}}
    req = urllib.request.Request(search_url(), data=json.dumps(payload).encode(), method="POST", headers={
        "Content-Type": "application/json",
        "Accept": "application/json, text/event-stream",
        "User-Agent": USER_AGENT,
    })
    try:
        with urllib.request.urlopen(req, timeout=SEARCH_TIMEOUT) as resp:
            raw = resp.read(SEARCH_MAX_BYTES + 1)
    except urllib.error.HTTPError as e:
        hint = f" {KEY_HINT}" if e.code in (401, 402, 403, 429) else ""
        return None, f"Error: web search failed (HTTP {e.code} {e.reason}).{hint}"
    except (urllib.error.URLError, socket.timeout, TimeoutError) as e:
        return None, f"Error: web search failed ({getattr(e, 'reason', e)})."
    except Exception as e:
        return None, f"Error: web search failed ({e})."
    if len(raw) > SEARCH_MAX_BYTES:
        return None, f"Error: web search response was larger than {SEARCH_MAX_BYTES // 1024} KB."

    message = extract_rpc_message(raw.decode("utf-8", errors="replace"))
    if message is None:
        return None, "Error: web search returned a response that could not be read."
    if isinstance(message.get("error"), dict):
        return None, f"Error: web search failed ({message['error'].get('message', 'unknown error')})."
    result = message.get("result") or {}
    texts = [c.get("text") for c in result.get("content") or [] if isinstance(c, dict) and c.get("text")]
    if result.get("isError"):
        detail = " ".join(texts) or "the search service returned an error"
        hint = "" if EXA_API_KEY else f" {KEY_HINT}"
        return None, f"Error: web search failed: {detail}.{hint}"
    return (texts[0] if texts else ""), None


def web_search(query: str, num_results: int = DEFAULT_NUM_RESULTS) -> str:
    query = " ".join((query or "").split())
    if not query:
        return "Error: query is empty."
    try:
        num_results = max(1, min(MAX_NUM_RESULTS, int(num_results or DEFAULT_NUM_RESULTS)))
    except (TypeError, ValueError):
        num_results = DEFAULT_NUM_RESULTS
    text, error = call_exa(query, num_results)
    if error:
        return error
    results = parse_results(text or "")
    if not results:
        return f'No web results for "{query}". Try different or fewer keywords.'
    return format_results(query, results[:num_results])
