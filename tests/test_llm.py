from types import SimpleNamespace as NS

import pytest

from ai_cortex.llm import (AnthropicBackend, OllamaBackend, OpenAIBackend, make_backend, parse_arguments)

HISTORY = [
    {"role": "system", "content": "sys"},
    {"role": "user", "content": "list two dirs"},
    {"role": "assistant", "content": "", "tool_calls": [
        {"id": "c1", "name": "list_dir", "arguments": {"path": "a"}},
        {"id": "c2", "name": "list_dir", "arguments": {"path": "b"}},
    ]},
    {"role": "tool", "tool_call_id": "c1", "name": "list_dir", "content": "x.py"},
    {"role": "tool", "tool_call_id": "c2", "name": "list_dir", "content": "y.py"},
    {"role": "user", "kind": "nudge", "content": "continue"},
]
TOOLS = [{"type": "function", "function": {"name": "list_dir", "description": "List a dir",
                                           "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}}]


def test_parse_arguments():
    assert parse_arguments({"a": 1}) == {"a": 1}
    assert parse_arguments('{"a": 1}') == {"a": 1}
    assert parse_arguments("") == {}
    assert parse_arguments(None) == {}
    assert parse_arguments("{broken") is None
    assert parse_arguments("[1, 2]") is None


def test_make_backend_and_host_normalization():
    assert isinstance(make_backend("ollama", "http://h:11434/v1", "m"), OllamaBackend)
    assert make_backend("ollama", "http://h:11434/v1/", "m").host == "http://h:11434"
    assert make_backend("openai", "http://h:8000", "m").host == "http://h:8000/v1"
    assert make_backend("vllm", "http://h:8000/v1", "m").host == "http://h:8000/v1"
    assert make_backend("anthropic", "http://h:8001/v1", "m").host == "http://h:8001"
    with pytest.raises(ValueError):
        make_backend("nope", "http://h", "m")


def test_ollama_wire_format():
    wire = OllamaBackend("http://h:11434", "m").to_wire(HISTORY)
    assert wire[2]["tool_calls"] == [{"function": {"name": "list_dir", "arguments": {"path": "a"}}},
                                     {"function": {"name": "list_dir", "arguments": {"path": "b"}}}]
    assert wire[3] == {"role": "tool", "tool_name": "list_dir", "content": "x.py"}
    assert all("kind" not in m for m in wire)


def test_openai_wire_format():
    wire = OpenAIBackend("http://h", "m", None).to_wire(HISTORY)
    call = wire[2]["tool_calls"][0]
    assert call == {"id": "c1", "type": "function", "function": {"name": "list_dir", "arguments": '{"path": "a"}'}}
    assert wire[2]["content"] is None
    assert wire[4] == {"role": "tool", "tool_call_id": "c2", "content": "y.py"}
    assert wire[5] == {"role": "user", "content": "continue"}


def test_anthropic_wire_format_merges_consecutive_roles():
    backend = AnthropicBackend("http://h", "m", None, 1024)
    system, wire = backend.to_wire(HISTORY)
    assert system == "sys"
    assert [m["role"] for m in wire] == ["user", "assistant", "user"]
    assert [b["type"] for b in wire[1]["content"]] == ["tool_use", "tool_use"]
    assert [b["type"] for b in wire[2]["content"]] == ["tool_result", "tool_result", "text"]
    assert wire[2]["content"][1] == {"type": "tool_result", "tool_use_id": "c2", "content": "y.py"}
    assert backend.to_wire_tools(TOOLS)[0]["input_schema"]["properties"]["path"]["type"] == "string"


def openai_chunk(content=None, tool_calls=None):
    return NS(choices=[NS(delta=NS(content=content, tool_calls=tool_calls))])


def tool_delta(index, id=None, name=None, args=None):
    return NS(index=index, id=id, function=NS(name=name, arguments=args))


def test_openai_stream_accumulates_text_and_split_tool_calls():
    backend = OpenAIBackend("http://h", "m", None)
    chunks = [
        openai_chunk(content="Let me "), openai_chunk(content="look."),
        openai_chunk(tool_calls=[tool_delta(0, id="call_a", name="list_dir", args='{"pa')]),
        openai_chunk(tool_calls=[tool_delta(0, args='th": "src"}')]),
        openai_chunk(tool_calls=[tool_delta(1, id="call_b", name="read_file", args='{"path": "x"}')]),
        NS(choices=[]),
    ]
    sent = {}
    backend.client = NS(chat=NS(completions=NS(create=lambda **kw: sent.update(kw) or iter(chunks))))
    streamed = []
    out = backend.chat(HISTORY[:2], TOOLS, streamed.append)
    assert "".join(streamed) == "Let me look." == out["content"]
    assert out["tool_calls"] == [{"id": "call_a", "name": "list_dir", "arguments": {"path": "src"}},
                                 {"id": "call_b", "name": "read_file", "arguments": {"path": "x"}}]
    assert sent["tools"] == TOOLS and sent["stream"] is True


def test_openai_omits_tools_when_empty():
    backend = OpenAIBackend("http://h", "m", None)
    sent = {}
    backend.client = NS(chat=NS(completions=NS(create=lambda **kw: sent.update(kw) or iter([openai_chunk(content="OK")]))))
    assert backend.chat(HISTORY[:2], [], lambda t: None)["content"] == "OK"
    assert "tools" not in sent


def test_ollama_stream_gives_ids_to_tool_calls():
    backend = OllamaBackend("http://h", "m")
    chunks = [{"message": {"content": "hi "}},
              {"message": {"content": "", "tool_calls": [{"function": {"name": "list_dir", "arguments": {"path": "."}}}]}}]
    sent = {}
    backend.client = NS(chat=lambda **kw: sent.update(kw) or iter(chunks))
    out = backend.chat(HISTORY[:2], [], lambda t: None)
    assert out["content"] == "hi "
    assert out["tool_calls"][0]["name"] == "list_dir" and out["tool_calls"][0]["id"].startswith("call_")
    assert sent["tools"] is None


def test_context_length_from_vllm_style_model_list():
    backend = OpenAIBackend("http://h", "big", None)
    backend.client = NS(models=NS(list=lambda: [NS(id="other", model_extra={}), NS(id="big", model_extra={"max_model_len": 131072})]))
    assert backend.context_length() == 131072
    backend.model = "missing"
    assert backend.context_length() is None
