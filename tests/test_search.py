import json

import pytest

import ai_cortex.search as search
from ai_cortex.search import extract_rpc_message, parse_results, web_search

EXA_TEXT = """Title: Retry Guide
URL: https://docs.example.org/retry
Published: 2026-11-02T00:00:00.000Z
Author: N/A
Highlights:
Set max_attempts to control retries.

...

The default backoff is 2.0 seconds.

---

Title: N/A
URL: https://blog.example.net/backoff
Published: N/A
Author: Someone
Text: Exponential backoff explained."""


def rpc_result(text, is_error=False):
    result = {"content": [{"type": "text", "text": text}]}
    if is_error:
        result["isError"] = True
    return {"jsonrpc": "2.0", "id": 1, "result": result}


def sse(*messages):
    return "".join(f"event: message\ndata: {json.dumps(m)}\n\n" for m in messages).encode()


@pytest.fixture
def exa(fake_server, monkeypatch):
    state = {"reply": lambda body: (200, sse(rpc_result(EXA_TEXT)), "text/event-stream"), "requests": []}

    def handler(method, path, headers, body):
        state["requests"].append({"method": method, "path": path, "body": json.loads(body or b"{}"),
                                  "accept": headers.get("Accept")})
        return state["reply"](body)

    url = fake_server(handler)
    monkeypatch.setattr(search, "EXA_MCP_ENDPOINT", url + "/mcp")
    monkeypatch.setattr(search, "EXA_API_KEY", None)
    return state


def test_search_formats_numbered_results_and_points_to_fetch_url(exa):
    out = web_search("retry backoff settings")
    assert out.splitlines()[0] == '[web_search: "retry backoff settings" — 2 results]'
    assert "1. Retry Guide" in out
    assert "   URL: https://docs.example.org/retry  (published 2026-11-02)" in out
    assert "Set max_attempts to control retries." in out
    assert "2. https://blog.example.net/backoff" in out and "Exponential backoff explained." in out
    assert "Use fetch_url on a result URL" in out


def test_request_matches_opencode_style_call(exa):
    web_search("  retry   backoff ", num_results=3)
    req = exa["requests"][0]
    assert req["method"] == "POST" and req["path"] == "/mcp"
    assert req["accept"] == "application/json, text/event-stream"
    assert req["body"] == {"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                           "params": {"name": "web_search_exa", "arguments": {"query": "retry backoff", "numResults": 3}}}


def test_api_key_is_sent_only_when_configured(exa, monkeypatch):
    web_search("q")
    assert "exaApiKey" not in exa["requests"][-1]["path"]
    monkeypatch.setattr(search, "EXA_API_KEY", "k-123")
    web_search("q")
    assert exa["requests"][-1]["path"] == "/mcp?exaApiKey=k-123"


def test_num_results_is_clamped(exa):
    web_search("q", num_results=50)
    web_search("q", num_results=0)
    web_search("q", num_results="abc")
    sent = [r["body"]["params"]["arguments"]["numResults"] for r in exa["requests"]]
    assert sent == [10, 5, 5]


def test_plain_json_response_also_works(exa):
    exa["reply"] = lambda body: (200, json.dumps(rpc_result(EXA_TEXT)).encode(), "application/json")
    assert "1. Retry Guide" in web_search("q")


def test_server_notifications_before_the_answer_are_skipped():
    body = sse({"jsonrpc": "2.0", "method": "notifications/progress", "params": {}}, rpc_result(EXA_TEXT)).decode()
    assert extract_rpc_message(body)["result"]["content"][0]["text"] == EXA_TEXT
    assert extract_rpc_message("garbage") is None


def test_quota_error_suggests_a_key(exa):
    exa["reply"] = lambda body: (200, sse(rpc_result("Free search limit reached", is_error=True)), "text/event-stream")
    out = web_search("q")
    assert out.startswith("Error: web search failed: Free search limit reached.")
    assert "EXA_API_KEY" in out


def test_http_and_rpc_errors(exa):
    exa["reply"] = lambda body: (429, b"slow down", "text/plain")
    out = web_search("q")
    assert "HTTP 429" in out and "EXA_API_KEY" in out
    exa["reply"] = lambda body: (200, sse({"jsonrpc": "2.0", "id": 1, "error": {"code": -32602, "message": "bad params"}}), "text/event-stream")
    assert web_search("q") == "Error: web search failed (bad params)."
    exa["reply"] = lambda body: (200, b"<html>oops</html>", "text/html")
    assert "could not be read" in web_search("q")


def test_unreachable_and_empty_inputs(monkeypatch):
    monkeypatch.setattr(search, "EXA_MCP_ENDPOINT", "http://127.0.0.1:9/mcp")
    assert web_search("q").startswith("Error: web search failed (")
    assert web_search("   ") == "Error: query is empty."


def test_no_results_and_oversized_response(exa, monkeypatch):
    exa["reply"] = lambda body: (200, sse(rpc_result("")), "text/event-stream")
    assert web_search("zzqx").startswith('No web results for "zzqx"')
    monkeypatch.setattr(search, "SEARCH_MAX_BYTES", 100)
    exa["reply"] = lambda body: (200, sse(rpc_result(EXA_TEXT)), "text/event-stream")
    assert "larger than" in web_search("q")


def test_long_excerpts_are_trimmed(monkeypatch):
    monkeypatch.setattr(search, "RESULT_EXCERPT_CHARS", 100)
    text = "Title: T\nURL: https://x.example\nHighlights:\n" + "\n".join(f"line {i} " + "w" * 20 for i in range(50))
    out = search.format_results("q", parse_results(text))
    assert "[...]" in out and "line 49" not in out
