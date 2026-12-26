import json
import os
import time

import pytest

import ai_cortex.main as main
from ai_cortex import sessions
from ai_cortex.context import ContextManager


def chat(*pairs):
    msgs = [{"role": "system", "content": "sys"}]
    for question, answer in pairs:
        msgs += [{"role": "user", "content": question}, {"role": "assistant", "content": answer, "tool_calls": []}]
    return msgs


def saved(cwd="/proj/a", pairs=(("hello there", "hi"),), max_sessions=50):
    session = sessions.start_session(cwd, "m", "ollama")
    assert sessions.save_session(session, chat(*pairs), max_sessions)
    return session


def test_round_trip_without_system_prompt():
    msgs = chat(("first question about retries", "answer one"), ("second", "answer two"))
    msgs.insert(2, {"role": "user", "kind": "nudge", "content": "continue"})
    session = sessions.start_session("/proj/a", "m", "ollama")
    sessions.save_session(session, msgs)
    data = sessions.load_session(session.id)
    assert data["messages"] == msgs[1:]
    assert data["title"] == "first question about retries"
    assert data["turns"] == 2 and data["cwd"] == "/proj/a" and data["model"] == "m"


def test_session_without_user_turn_is_not_saved():
    session = sessions.start_session("/proj/a", "m", "ollama")
    assert not sessions.save_session(session, [{"role": "system", "content": "sys"}])
    assert sessions.session_files() == []


def test_max_sessions_zero_disables_saving():
    session = sessions.start_session("/proj/a", "m", "ollama")
    assert not sessions.save_session(session, chat(("q", "a")), max_sessions=0)
    assert sessions.session_files() == []


def test_long_titles_are_shortened():
    session = saved(pairs=(("word " * 40, "a"),))
    title = sessions.load_session(session.id)["title"]
    assert len(title) == sessions.TITLE_MAX_CHARS and title.endswith("…")


def test_saving_again_updates_same_file():
    session = sessions.start_session("/proj/a", "m", "ollama")
    sessions.save_session(session, chat(("q1", "a1")))
    sessions.save_session(session, chat(("q1", "a1"), ("q2", "a2")))
    assert len(sessions.session_files()) == 1
    assert sessions.load_session(session.id)["turns"] == 2


def test_files_are_private(isolated_config):
    session = saved()
    assert oct(os.stat(session.path).st_mode & 0o777) == "0o600"
    assert oct(os.stat(sessions.sessions_dir()).st_mode & 0o777) == "0o700"
    assert not [f for f in os.listdir(sessions.sessions_dir()) if f.startswith(".tmp-")]


def age(path, seconds_ago):
    t = time.time() - seconds_ago
    os.utime(path, (t, t))


def test_prune_keeps_newest_by_modified_time():
    olds = [saved(pairs=((f"old {i}", "a"),)) for i in range(4)]
    for i, s in enumerate(olds):
        age(s.path, 1000 - i)
    age(olds[0].path, 1)
    newest = saved(pairs=(("brand new", "a"),), max_sessions=3)
    remaining = {os.path.basename(p) for p in sessions.session_files()}
    assert remaining == {f"{newest.id}.json", f"{olds[0].id}.json", f"{olds[3].id}.json"}


def test_list_filters_by_folder_newest_first_and_skips_corrupt_files():
    a1 = saved("/proj/a", (("a one", "x"),))
    b1 = saved("/proj/b", (("b one", "x"),))
    a2 = saved("/proj/a", (("a two", "x"),))
    age(a1.path, 30)
    age(b1.path, 20)
    with open(os.path.join(sessions.sessions_dir(), "broken.json"), "w") as f:
        f.write("{not json")
    with open(os.path.join(sessions.sessions_dir(), "other.json"), "w") as f:
        json.dump({"hello": 1}, f)
    assert [d["id"] for d in sessions.list_sessions()] == [a2.id, b1.id, a1.id]
    assert [d["id"] for d in sessions.list_sessions(cwd="/proj/a")] == [a2.id, a1.id]
    assert [d["id"] for d in sessions.list_sessions(limit=1)] == [a2.id]
    assert sessions.load_session("missing") is None


def test_last_exchange():
    msgs = chat(("q1", "a1"), ("q2", ""))[1:]
    msgs.append({"role": "assistant", "content": "", "tool_calls": [{"id": "c", "name": "x", "arguments": {}}]})
    assert sessions.last_exchange(msgs) == ("q2", "a1")


@pytest.fixture
def app(monkeypatch, quiet_console, tmp_path):
    class Backend:
        name, host, model = "fake", "http://fake", "fake-model"
    monkeypatch.setattr(main, "console", quiet_console)
    monkeypatch.setattr(main, "BACKEND", Backend())
    monkeypatch.setattr(main, "CONTEXT", ContextManager(32768))
    monkeypatch.chdir(tmp_path)
    main.begin_new_session()
    return quiet_console


def test_persist_and_resume_restore_conversation_with_fresh_system_prompt(app, tmp_path):
    msgs = main.new_conversation() + chat(("remember the codeword", "ok"))[1:]
    main.persist(msgs)
    first_id = main.SESSION.id
    main.begin_new_session()
    data = sessions.list_sessions(cwd=str(tmp_path), limit=1)[0]
    restored = main.resume_from(data)
    assert main.SESSION.id == first_id
    assert restored[0]["role"] == "system" and "Today's date" in restored[0]["content"]
    assert restored[1:] == msgs[1:]
    out = app.file.getvalue()
    assert "Resumed session" in out and "last you> remember the codeword" in out


def test_resume_in_other_folder_warns(app, tmp_path, monkeypatch):
    main.persist(main.new_conversation() + chat(("q", "a"))[1:])
    data = sessions.list_sessions(limit=1)[0]
    other = tmp_path / "elsewhere"
    other.mkdir()
    monkeypatch.chdir(other)
    main.resume_from(data)
    assert "it was started in" in app.file.getvalue()


def test_clear_starts_a_new_session(app):
    main.persist(main.new_conversation() + chat(("q", "a"))[1:])
    before = main.SESSION.id
    assert len(main.handle_command("/clear", [])) == 1
    assert main.SESSION.id != before


def test_resume_command_picks_by_number(app, monkeypatch):
    main.persist(main.new_conversation() + chat(("older topic", "a"))[1:])
    main.begin_new_session()
    current = main.new_conversation() + chat(("current topic", "b"))[1:]
    monkeypatch.setattr(main.console, "input", lambda prompt: "2")
    restored = main.handle_command("/resume", current)
    assert restored[1]["content"] == "older topic"
    assert len(sessions.session_files()) == 2


def test_resume_command_cancel_keeps_conversation(app, monkeypatch):
    main.persist(main.new_conversation() + chat(("q", "a"))[1:])
    monkeypatch.setattr(main.console, "input", lambda prompt: "")
    current = main.new_conversation() + chat(("still here", "b"))[1:]
    assert main.handle_command("/resume", current) is current


def test_resume_with_no_sessions(app):
    assert main.pick_session() is None
    assert "No saved sessions yet" in app.file.getvalue()


def test_resume_list_labels_current_session(app, monkeypatch):
    main.persist(main.new_conversation() + chat(("older topic", "a"))[1:])
    main.begin_new_session()
    current = main.new_conversation() + chat(("current topic", "b"))[1:]
    monkeypatch.setattr(main.console, "input", lambda prompt: "")
    main.handle_command("/resume", current)
    listing = [l for l in app.file.getvalue().splitlines() if ") " in l]
    assert "current topic" in listing[0] and "(current)" in listing[0]
    assert "older topic" in listing[1] and "(current)" not in listing[1]


def test_picking_current_session_keeps_conversation(app, monkeypatch):
    current = main.new_conversation() + chat(("current topic", "b"))[1:]
    monkeypatch.setattr(main.console, "input", lambda prompt: "1")
    assert main.handle_command("/resume", current) is current
    assert "already in this session" in app.file.getvalue()
