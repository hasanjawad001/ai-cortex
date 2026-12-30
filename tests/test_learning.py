import json
import os
import time

import pytest

import ai_cortex.main as main
from ai_cortex import learning, sessions
from ai_cortex.context import ContextManager


class FakeModel:
    def __init__(self, reply=None, fail_on=None):
        self.calls = []
        self.reply = reply
        self.fail_on = fail_on

    def __call__(self, messages):
        system, user = messages[0]["content"], messages[1]["content"]
        kind = "local" if system.startswith("You extract") else "merge" if system.startswith("You merge") else "condense"
        self.calls.append((kind, user))
        if self.fail_on and self.fail_on in user:
            raise RuntimeError("model down")
        if self.reply:
            return self.reply(kind, user)
        facts = sorted(set(w for w in user.split() if w.startswith("fact-")))
        return "## Context\n" + "\n".join(f"- {f}" for f in facts) + "\n## Rules\n- rule-from-" + kind + "\n## Mistakes\nNone"

    def count(self, kind):
        return sum(1 for k, _ in self.calls if k == kind)


def add_session(title_fact, extra_turns=0, age=0, cwd="/proj/a"):
    session = sessions.start_session(cwd, "m", "ollama")
    msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": f"remember {title_fact}"},
            {"role": "assistant", "content": "ok", "tool_calls": []}]
    for i in range(extra_turns):
        msgs += [{"role": "user", "content": f"turn {i} " + "x" * 400}, {"role": "assistant", "content": "y" * 400, "tool_calls": []}]
    sessions.save_session(session, msgs)
    if age:
        t = time.time() - age
        os.utime(session.path, (t, t))
    return session


def test_learns_each_session_once_and_builds_global():
    s1, s2 = add_session("fact-alpha", age=20), add_session("fact-beta", age=10)
    model = FakeModel()
    report = learning.run_learning(model, 65536)
    assert sorted(report.learned) == sorted([s1.id, s2.id]) and report.global_rebuilt
    local = open(learning.local_path(s1.id)).read()
    assert local.startswith(f"# Session {s1.id}") and "fact-alpha" in local and "Folder: /proj/a" in local
    assert oct(os.stat(learning.local_path(s1.id)).st_mode & 0o777) == "0o600"
    assert "fact-alpha" in report.global_text and "fact-beta" in report.global_text
    assert model.count("local") == 2 and model.count("merge") == 1

    again = FakeModel()
    report2 = learning.run_learning(again, 65536)
    assert report2.learned == [] and not report2.global_rebuilt
    assert again.calls == []
    assert report2.global_text == report.global_text


def test_newest_session_first_in_merge_input():
    add_session("fact-old", age=100)
    add_session("fact-new", age=1)
    model = FakeModel()
    learning.run_learning(model, 65536)
    merge_input = next(u for k, u in model.calls if k == "merge")
    assert merge_input.index("fact-new") < merge_input.index("fact-old")


def test_resumed_session_is_relearned():
    s1 = add_session("fact-alpha", age=50)
    learning.run_learning(FakeModel(), 65536)
    t = time.time() - 100
    os.utime(learning.local_path(s1.id), (t, t))
    os.utime(s1.path, None)
    model = FakeModel()
    report = learning.run_learning(model, 65536)
    assert report.learned == [s1.id] and report.global_rebuilt


def test_pruned_session_removes_its_learning_and_global_rebuilds():
    old = add_session("fact-gone", age=500)
    learning.run_learning(FakeModel(), 65536)
    assert os.path.exists(learning.local_path(old.id))
    add_session("fact-keep")
    sessions.prune_sessions(1)
    assert not os.path.exists(old.path) and not os.path.exists(learning.local_path(old.id))
    report = learning.run_learning(FakeModel(), 65536)
    assert report.global_rebuilt and "fact-gone" not in report.global_text and "fact-keep" in report.global_text


def test_no_sessions_means_no_global_file():
    report = learning.run_learning(FakeModel(), 65536)
    assert report.global_text == "" and not os.path.exists(learning.global_path())


def test_long_session_is_read_in_chunks_then_merged():
    s = add_session("fact-long", extra_turns=40)
    model = FakeModel()
    learning.run_learning(model, 4000)
    assert model.count("local") > 1
    assert "fact-long" in open(learning.local_path(s.id)).read()


def test_global_merge_runs_in_batches_when_inputs_are_large():
    for i in range(12):
        add_session(f"fact-{i:02d}", age=100 - i)
    model = FakeModel(reply=lambda kind, user: "## Context\n" + "\n".join(
        f"- {w}" for w in sorted(set(x for x in user.split() if x.startswith("fact-")))) + "\n" + "pad " * 300)
    report = learning.run_learning(model, 4000, local_max_tokens=1000, global_max_tokens=5000)
    assert model.count("merge") > 1
    assert all(f"fact-{i:02d}" in report.global_text for i in range(12))


def test_limits_are_enforced_even_if_model_ignores_them():
    add_session("fact-alpha")
    model = FakeModel(reply=lambda kind, user: "## Context\n" + "\n".join(f"- point {i} " + "w" * 60 for i in range(400)))
    report = learning.run_learning(model, 65536, local_max_tokens=200, global_max_tokens=300)
    local_text = open(learning.local_path(sessions.list_sessions()[0]["id"])).read()
    assert learning.estimate_tokens(local_text) <= 200 + 60
    assert learning.estimate_tokens(report.global_text) <= 300
    assert model.count("condense") >= 1


def test_one_failing_session_does_not_stop_the_others():
    bad, good = add_session("fact-bad"), add_session("fact-good")
    report = learning.run_learning(FakeModel(fail_on="fact-bad"), 65536)
    assert report.failed == [bad.id] and report.learned == [good.id]
    assert not os.path.exists(learning.local_path(bad.id))
    assert learning.pending_sessions()[0]["id"] == bad.id


def test_ctrl_c_keeps_progress_so_far():
    first, second = add_session("fact-one", age=20), add_session("fact-two", age=10)
    seen = []

    def progress(i, n, data):
        seen.append(data["id"])
        if i == 2:
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        learning.run_learning(FakeModel(), 65536, on_progress=progress)
    learned = [s for s in (first, second) if os.path.exists(learning.local_path(s.id))]
    assert len(learned) == 1 and len(learning.pending_sessions()) == 1


def test_code_fences_from_model_are_removed():
    add_session("fact-alpha")
    model = FakeModel(reply=lambda kind, user: "```markdown\n## Context\n- fact-alpha\n## Rules\nNone\n## Mistakes\nNone\n```")
    report = learning.run_learning(model, 65536)
    assert not report.global_text.startswith("```") and "## Context" in report.global_text


def test_system_prompt_includes_learning_only_when_present(monkeypatch):
    monkeypatch.setattr(main, "LEARNED", "")
    assert "previous sessions" not in main.build_system_prompt()
    monkeypatch.setattr(main, "LEARNED", "## Rules\n- keep answers short")
    prompt = main.build_system_prompt()
    assert "What you learned from previous sessions" in prompt and "keep answers short" in prompt


def test_learning_command(monkeypatch, quiet_console):
    monkeypatch.setattr(main, "console", quiet_console)
    monkeypatch.setattr(main, "CONTEXT", ContextManager(32768))
    main.handle_command("/learning", [])
    assert "Nothing learned yet" in quiet_console.file.getvalue()
    add_session("fact-alpha")
    learning.run_learning(FakeModel(), 65536)
    main.handle_command("/learning", [])
    assert "fact-alpha" in quiet_console.file.getvalue()
