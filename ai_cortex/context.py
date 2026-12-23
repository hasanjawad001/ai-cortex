import json
from typing import Callable

CHARS_PER_TOKEN = 3.5
DEFAULT_CONTEXT_WINDOW = 32768
BUDGET_RATIO = 0.75
REPLY_RESERVE_TOKENS = 4096
MESSAGE_OVERHEAD_CHARS = 16
COMPACT_TOOL_OUTPUT_OVER_CHARS = 1500
COMPACT_TOOL_OUTPUT_KEEP_CHARS = 600
KEEP_RECENT_TOOL_OUTPUTS = 2
SUMMARY_INPUT_CHARS_PER_MESSAGE = 1500
SUMMARY_HEADER = "[Summary of the earlier conversation, written to save context]"

SUMMARY_INSTRUCTIONS = """Summarize the conversation transcript below so the assistant can continue the work without it.
Keep: the user's goals and requests, decisions made, important facts found (file paths, line numbers, names, values, errors), what was already done, and what is still pending.
Write plain bullet points, at most 250 words. Output only the summary."""


def estimate_tokens(messages: list[dict], tools: list[dict] | None = None) -> int:
    chars = len(json.dumps(tools)) if tools else 0
    for m in messages:
        chars += len(m.get("content") or "") + MESSAGE_OVERHEAD_CHARS
        for call in m.get("tool_calls") or []:
            chars += len(call.get("name") or "") + len(json.dumps(call.get("arguments") or {}))
    return int(chars / CHARS_PER_TOKEN)


def is_turn_start(message: dict) -> bool:
    return message["role"] == "user" and message.get("kind") not in ("nudge", "summary")


def turn_starts(messages: list[dict]) -> list[int]:
    return [i for i, m in enumerate(messages) if is_turn_start(m)]


def shorten_tool_output(text: str) -> str:
    removed = len(text) - COMPACT_TOOL_OUTPUT_KEEP_CHARS
    return (text[:COMPACT_TOOL_OUTPUT_KEEP_CHARS]
            + f"\n[... {removed:,} more characters removed to save context. "
              "Run the tool again if you need the full output.]")


def compact_tool_outputs(messages: list[dict], indices: list[int]) -> int:
    saved = 0
    for i in indices:
        m = messages[i]
        if m["role"] == "tool" and not m.get("compacted") and len(m["content"]) > COMPACT_TOOL_OUTPUT_OVER_CHARS:
            before = len(m["content"])
            messages[i] = {**m, "content": shorten_tool_output(m["content"]), "compacted": True}
            saved += before - len(messages[i]["content"])
    return saved


def render_transcript(messages: list[dict]) -> str:
    lines = []
    for m in messages:
        content = (m.get("content") or "")[:SUMMARY_INPUT_CHARS_PER_MESSAGE]
        if m["role"] == "tool":
            lines.append(f"TOOL RESULT ({m.get('name', 'tool')}): {content}")
            continue
        label = "EARLIER SUMMARY" if m.get("kind") == "summary" else m["role"].upper()
        if content:
            lines.append(f"{label}: {content}")
        for call in m.get("tool_calls") or []:
            lines.append(f"ASSISTANT CALLED {call['name']}({json.dumps(call.get('arguments') or {})})")
    return "\n".join(lines)


class ContextManager:
    def __init__(self, context_window: int | None, tools: list[dict] | None = None,
                 summarize: Callable[[list[dict]], str] | None = None):
        self.context_window = int(context_window or DEFAULT_CONTEXT_WINDOW)
        self.tools = tools
        self.summarize = summarize

    @property
    def budget(self) -> int:
        return max(1024, min(int(self.context_window * BUDGET_RATIO), self.context_window - REPLY_RESERVE_TOKENS))

    def usage(self, messages: list[dict]) -> int:
        return estimate_tokens(messages, self.tools)

    def fits(self, messages: list[dict]) -> bool:
        return self.usage(messages) <= self.budget

    def fit(self, messages: list[dict]) -> tuple[list[dict], list[str]]:
        before = self.usage(messages)
        if before <= self.budget:
            return messages, []
        messages = list(messages)
        notes = []

        starts = turn_starts(messages)
        current_turn = starts[-1] if starts else len(messages)
        if compact_tool_outputs(messages, list(range(current_turn))) and self.fits(messages):
            notes.append(self.note("shortened old tool outputs", before, messages))
            return messages, notes

        current_tools = [i for i in range(current_turn, len(messages)) if messages[i]["role"] == "tool"]
        if compact_tool_outputs(messages, current_tools[:-KEEP_RECENT_TOOL_OUTPUTS]) and self.fits(messages):
            notes.append(self.note("shortened tool outputs", before, messages))
            return messages, notes

        if self.summarize:
            for keep_turns in (2, 1):
                starts = turn_starts(messages)
                if len(starts) <= keep_turns:
                    continue
                cut = starts[-keep_turns]
                summarized = self.summarize_prefix(messages, cut)
                if summarized is None:
                    break
                messages = summarized
                if self.fits(messages):
                    notes.append(self.note("summarized earlier conversation", before, messages))
                    return messages, notes

        dropped = False
        while not self.fits(messages):
            starts = turn_starts(messages)
            if len(starts) <= 1:
                break
            keep_head = sum(1 for m in messages[:2] if m["role"] == "system" or m.get("kind") == "summary")
            messages = messages[:keep_head] + messages[starts[1]:]
            dropped = True
        if dropped:
            notes.append(self.note("dropped oldest messages", before, messages))
        if not self.fits(messages):
            notes.append(f"current request alone is ~{self.usage(messages):,} tokens, over the "
                         f"{self.budget:,}-token budget; the model may lose details")
        return messages, notes

    def summarize_prefix(self, messages: list[dict], cut: int) -> list[dict] | None:
        head = 1 if messages and messages[0]["role"] == "system" else 0
        segment = messages[head:cut]
        if not segment:
            return None
        try:
            summary = (self.summarize(segment) or "").strip()
        except Exception:
            return None
        if not summary:
            return None
        summary_message = {"role": "user", "kind": "summary", "content": f"{SUMMARY_HEADER}\n{summary}"}
        return messages[:head] + [summary_message] + messages[cut:]

    def note(self, action: str, before: int, messages: list[dict]) -> str:
        return f"context: {action} (~{before:,} → ~{self.usage(messages):,} tokens, budget {self.budget:,})"


def make_summarizer(chat: Callable[[list[dict]], str]) -> Callable[[list[dict]], str]:
    def summarize(segment: list[dict]) -> str:
        return chat([
            {"role": "system", "content": SUMMARY_INSTRUCTIONS},
            {"role": "user", "content": render_transcript(segment)},
        ])
    return summarize
