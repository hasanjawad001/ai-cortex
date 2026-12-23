import json
import uuid
from typing import Callable

import anthropic
import ollama
from openai import OpenAI

OnText = Callable[[str], None]


def new_call_id() -> str:
    return f"call_{uuid.uuid4().hex[:12]}"


def parse_arguments(raw) -> dict | None:
    if isinstance(raw, dict):
        return raw
    if not raw:
        return {}
    try:
        value = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return None
    return value if isinstance(value, dict) else None


class OllamaBackend:
    name = "ollama"

    def __init__(self, host: str, model: str):
        self.host = host.rstrip("/").removesuffix("/v1")
        self.model = model
        self.client = ollama.Client(host=self.host)

    def to_wire(self, messages: list[dict]) -> list[dict]:
        wire = []
        for m in messages:
            if m["role"] == "assistant" and m.get("tool_calls"):
                wire.append({
                    "role": "assistant",
                    "content": m["content"],
                    "tool_calls": [{"function": {"name": c["name"], "arguments": c["arguments"] or {}}}
                                   for c in m["tool_calls"]],
                })
            elif m["role"] == "tool":
                wire.append({"role": "tool", "tool_name": m["name"], "content": m["content"]})
            else:
                wire.append({"role": m["role"], "content": m["content"]})
        return wire

    def chat(self, messages: list[dict], tools: list[dict], on_text: OnText) -> dict:
        content, calls = "", []
        stream = self.client.chat(model=self.model, messages=self.to_wire(messages), tools=tools or None, stream=True)
        for chunk in stream:
            msg = chunk["message"]
            if msg.get("content"):
                content += msg["content"]
                on_text(msg["content"])
            for call in msg.get("tool_calls") or []:
                calls.append({
                    "id": new_call_id(),
                    "name": call["function"]["name"],
                    "arguments": parse_arguments(call["function"]["arguments"]),
                })
        return {"role": "assistant", "content": content, "tool_calls": calls}

    def context_length(self) -> int | None:
        self.client.generate(model=self.model, prompt="")
        for m in self.client.ps().models:
            if self.model in (m.model, m.name):
                return m.context_length
        return None


class OpenAIBackend:
    name = "openai"

    def __init__(self, host: str, model: str, api_key: str | None):
        host = host.rstrip("/")
        self.host = host if host.endswith("/v1") else host + "/v1"
        self.model = model
        self.client = OpenAI(base_url=self.host, api_key=api_key or "not-needed")

    def to_wire(self, messages: list[dict]) -> list[dict]:
        wire = []
        for m in messages:
            if m["role"] == "assistant" and m.get("tool_calls"):
                wire.append({
                    "role": "assistant",
                    "content": m["content"] or None,
                    "tool_calls": [{
                        "id": c["id"],
                        "type": "function",
                        "function": {"name": c["name"], "arguments": json.dumps(c["arguments"] or {})},
                    } for c in m["tool_calls"]],
                })
            elif m["role"] == "tool":
                wire.append({"role": "tool", "tool_call_id": m["tool_call_id"], "content": m["content"]})
            else:
                wire.append({"role": m["role"], "content": m["content"]})
        return wire

    def chat(self, messages: list[dict], tools: list[dict], on_text: OnText) -> dict:
        content, partial = "", {}
        kwargs = {"model": self.model, "messages": self.to_wire(messages), "stream": True}
        if tools:
            kwargs["tools"] = tools
        stream = self.client.chat.completions.create(**kwargs)
        for chunk in stream:
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta
            if delta.content:
                content += delta.content
                on_text(delta.content)
            for tc in delta.tool_calls or []:
                slot = partial.setdefault(tc.index, {"id": None, "name": "", "arguments": ""})
                if tc.id:
                    slot["id"] = tc.id
                if tc.function and tc.function.name:
                    slot["name"] += tc.function.name
                if tc.function and tc.function.arguments:
                    slot["arguments"] += tc.function.arguments
        calls = [{
            "id": slot["id"] or new_call_id(),
            "name": slot["name"],
            "arguments": parse_arguments(slot["arguments"]),
        } for _, slot in sorted(partial.items())]
        return {"role": "assistant", "content": content, "tool_calls": calls}

    def context_length(self) -> int | None:
        for m in self.client.models.list():
            if m.id == self.model:
                extra = m.model_extra or {}
                return extra.get("max_model_len") or extra.get("context_length")
        return None


class AnthropicBackend:
    name = "anthropic"

    def __init__(self, host: str, model: str, api_key: str | None, max_tokens: int):
        self.host = host.rstrip("/").removesuffix("/v1")
        self.model = model
        self.max_tokens = int(max_tokens)
        self.client = anthropic.Anthropic(base_url=self.host, api_key=api_key or "not-needed")

    def to_wire_tools(self, tools: list[dict]) -> list[dict]:
        return [{
            "name": t["function"]["name"],
            "description": t["function"].get("description", ""),
            "input_schema": t["function"].get("parameters") or {"type": "object", "properties": {}},
        } for t in tools]

    def to_wire(self, messages: list[dict]) -> tuple[str, list[dict]]:
        system_parts, wire = [], []
        for m in messages:
            if m["role"] == "system":
                system_parts.append(m["content"])
                continue
            if m["role"] == "assistant":
                role, blocks = "assistant", []
                if m["content"]:
                    blocks.append({"type": "text", "text": m["content"]})
                for c in m.get("tool_calls") or []:
                    blocks.append({"type": "tool_use", "id": c["id"], "name": c["name"], "input": c["arguments"] or {}})
            elif m["role"] == "tool":
                role = "user"
                blocks = [{"type": "tool_result", "tool_use_id": m["tool_call_id"], "content": m["content"]}]
            else:
                role, blocks = "user", [{"type": "text", "text": m["content"]}]
            if not blocks:
                continue
            if wire and wire[-1]["role"] == role:
                wire[-1]["content"].extend(blocks)
            else:
                wire.append({"role": role, "content": blocks})
        return "\n\n".join(system_parts), wire

    def chat(self, messages: list[dict], tools: list[dict], on_text: OnText) -> dict:
        system, wire = self.to_wire(messages)
        kwargs = {"model": self.model, "max_tokens": self.max_tokens, "messages": wire}
        if tools:
            kwargs["tools"] = self.to_wire_tools(tools)
        if system:
            kwargs["system"] = system
        content = ""
        with self.client.messages.stream(**kwargs) as stream:
            for text in stream.text_stream:
                content += text
                on_text(text)
            final = stream.get_final_message()
        calls = [{"id": b.id or new_call_id(), "name": b.name, "arguments": parse_arguments(b.input)}
                 for b in final.content if b.type == "tool_use"]
        return {"role": "assistant", "content": content, "tool_calls": calls}

    def context_length(self) -> int | None:
        for m in self.client.models.list():
            if m.id == self.model:
                extra = m.model_extra or {}
                return extra.get("max_model_len") or extra.get("context_length") or extra.get("max_input_tokens")
        return None


PROVIDERS = ("ollama", "openai", "anthropic")


def make_backend(provider: str, host: str, model: str, api_key: str | None = None, max_tokens: int = 8192):
    provider = (provider or "ollama").lower()
    if provider == "ollama":
        return OllamaBackend(host, model)
    if provider in ("openai", "vllm"):
        return OpenAIBackend(host, model, api_key)
    if provider == "anthropic":
        return AnthropicBackend(host, model, api_key, max_tokens)
    raise ValueError(f"Unknown provider '{provider}'. Use one of: {', '.join(PROVIDERS)}.")
