import pytest

import ai_cortex.main as main
from ai_cortex.context import ContextManager


class ScriptedBackend:
    name = "fake"
    host = "http://fake"
    model = "fake-model"

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def chat(self, messages, tools, on_text):
        self.calls.append([dict(m) for m in messages])
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        if reply.get("content"):
            on_text(reply["content"])
        return {"role": "assistant", "content": reply.get("content", ""), "tool_calls": reply.get("tool_calls", [])}

    def context_length(self):
        return 32768


def call(id, name, **arguments):
    return {"id": id, "name": name, "arguments": arguments}


@pytest.fixture
def agent(monkeypatch, quiet_console):
    monkeypatch.setattr(main, "console", quiet_console)
    monkeypatch.setattr(main, "yolo_mode", True)
    monkeypatch.setattr(main, "CONTEXT", ContextManager(32768))

    def run(replies, user_input="do it", messages=None):
        backend = ScriptedBackend(replies)
        monkeypatch.setattr(main, "BACKEND", backend)
        history = main.agent_loop(user_input, messages or [{"role": "system", "content": "sys"}])
        return history, backend

    return run


def tool_replies(history):
    return [m for m in history if m["role"] == "tool"]


def test_plain_answer(agent):
    history, backend = agent([{"content": "hello"}])
    assert history[-1] == {"role": "assistant", "content": "hello", "tool_calls": []}
    assert len(backend.calls) == 1


def test_tool_call_then_answer_and_every_call_gets_one_reply(agent, tmp_path):
    (tmp_path / "a.txt").write_text("alpha\n")
    history, backend = agent([
        {"tool_calls": [call("c1", "read_file", path=str(tmp_path / "a.txt")), call("c2", "list_dir", path=str(tmp_path))]},
        {"content": "it says alpha"},
    ])
    replies = tool_replies(history)
    assert [r["tool_call_id"] for r in replies] == ["c1", "c2"]
    assert "alpha" in replies[0]["content"] and "a.txt" in replies[1]["content"]
    assert history[-1]["content"] == "it says alpha"


def test_malformed_arguments_get_an_error_reply(agent):
    history, _ = agent([{"tool_calls": [{"id": "c1", "name": "read_file", "arguments": None}]}, {"content": "sorry"}])
    assert "not valid JSON" in tool_replies(history)[0]["content"]


def test_unknown_tool(agent):
    history, _ = agent([{"tool_calls": [call("c1", "teleport")]}, {"content": "ok"}])
    assert "unknown tool" in tool_replies(history)[0]["content"]


def test_loop_detection_still_replies_to_each_call(agent, tmp_path):
    same = lambda i: {"tool_calls": [call(f"c{i}", "list_dir", path=str(tmp_path))]}
    history, _ = agent([same(1), same(2), same(3), {"content": "giving up"}])
    replies = tool_replies(history)
    assert len(replies) == 3
    assert "loop detected" in replies[2]["content"]


def test_empty_reply_is_nudged_then_answered(agent):
    history, backend = agent([{"content": ""}, {"content": "real answer"}])
    nudges = [m for m in history if m.get("kind") == "nudge"]
    assert len(nudges) == 1
    assert history[-1]["content"] == "real answer"


def test_repeated_empty_replies_stop(agent):
    history, backend = agent([{"content": ""}] * 3)
    assert len(backend.calls) == 3
    assert history[-1].get("kind") == "nudge"


def test_llm_errors_are_retried(agent):
    history, backend = agent([RuntimeError("boom"), {"content": "recovered"}])
    assert history[-1]["content"] == "recovered"
    assert len(backend.calls) == 2


def test_permission_denied(agent, monkeypatch, tmp_path):
    monkeypatch.setattr(main, "yolo_mode", False)
    monkeypatch.setattr(main.console, "input", lambda prompt: "n")
    target = tmp_path / "x.txt"
    history, _ = agent([{"tool_calls": [call("c1", "write_file", path=str(target), content="hi")]}, {"content": "ok"}])
    assert "denied" in tool_replies(history)[0]["content"]
    assert not target.exists()


def test_edit_preview_shows_diff(monkeypatch, quiet_console):
    monkeypatch.setattr(main, "console", quiet_console)
    lines = main.preview_lines("edit_file", {"old_text": "a = 1\nb = 2", "new_text": "a = 1\nb = 3"})
    assert "-b = 2" in lines and "+b = 3" in lines


def test_context_is_fitted_before_model_calls(agent, monkeypatch):
    monkeypatch.setattr(main, "CONTEXT", ContextManager(4000, summarize=lambda segment: "earlier stuff"))
    history = [{"role": "system", "content": "sys"}]
    for i in range(60):
        history += [{"role": "user", "content": f"q{i} " + "w" * 300}, {"role": "assistant", "content": "a" * 300}]
    out, backend = agent([{"content": "fine"}], messages=history)
    sent = backend.calls[0]
    assert sent[1]["kind"] == "summary"
    assert main.CONTEXT.fits(sent)
    assert out[-1]["content"] == "fine"


def test_commands(monkeypatch, quiet_console):
    monkeypatch.setattr(main, "console", quiet_console)
    monkeypatch.setattr(main, "CONTEXT", ContextManager(32768))
    messages = [{"role": "system", "content": "sys"}, {"role": "user", "content": "q"}]
    assert len(main.handle_command("/clear", messages)) == 1
    assert main.handle_command("/context", messages) is messages
    assert "tokens used" in quiet_console.file.getvalue()
    assert main.handle_command("/help", messages) is messages


def test_fetch_url_asks_permission(agent, monkeypatch):
    monkeypatch.setattr(main, "yolo_mode", False)
    asked = []
    monkeypatch.setattr(main.console, "input", lambda prompt: asked.append(prompt) or "n")
    history, _ = agent([{"tool_calls": [call("c1", "fetch_url", url="http://127.0.0.1:9/page")]}, {"content": "ok"}])
    assert asked and "denied" in tool_replies(history)[0]["content"]


def endless_tool_calls(count, tmp_path):
    return [{"tool_calls": [call(f"c{i}", "list_dir", path=str(tmp_path / f"d{i}"))]} for i in range(count)]


def test_max_turns_stops_when_not_interactive(agent, monkeypatch, tmp_path):
    monkeypatch.setattr(main, "MAX_TURNS", 3)
    monkeypatch.setattr(main.sys.stdin, "isatty", lambda: False)
    history, backend = agent(endless_tool_calls(5, tmp_path))
    assert len(backend.calls) == 3
    assert "Stopped after 3 model replies" in main.console.file.getvalue()


def test_max_turns_asks_and_keeps_going(agent, monkeypatch, tmp_path):
    monkeypatch.setattr(main, "MAX_TURNS", 2)
    monkeypatch.setattr(main.sys.stdin, "isatty", lambda: True)
    answers = iter(["y", "n"])
    monkeypatch.setattr(main.console, "input", lambda prompt: next(answers))
    history, backend = agent(endless_tool_calls(10, tmp_path))
    assert len(backend.calls) == 4
    assert "Stopped after 4 model replies" in main.console.file.getvalue()


def test_max_turns_finishing_answer_needs_no_prompt(agent, monkeypatch, tmp_path):
    monkeypatch.setattr(main, "MAX_TURNS", 2)
    monkeypatch.setattr(main.console, "input", lambda prompt: (_ for _ in ()).throw(AssertionError("asked")))
    history, backend = agent(endless_tool_calls(1, tmp_path) + [{"content": "done"}])
    assert history[-1]["content"] == "done"


def test_web_search_asks_permission(agent, monkeypatch):
    monkeypatch.setattr(main, "yolo_mode", False)
    asked = []
    monkeypatch.setattr(main.console, "input", lambda prompt: asked.append(prompt) or "n")
    history, _ = agent([{"tool_calls": [call("c1", "web_search", query="anything")]}, {"content": "ok"}])
    assert asked and "denied" in tool_replies(history)[0]["content"]


def test_disabled_tool_cannot_run(agent, monkeypatch):
    monkeypatch.setattr(main, "ACTIVE_TOOLS", [t for t in main.TOOL_SCHEMAS if t["function"]["name"] != "web_search"])
    history, _ = agent([{"tool_calls": [call("c1", "web_search", query="anything")]}, {"content": "ok"}])
    assert "unknown tool" in tool_replies(history)[0]["content"]
