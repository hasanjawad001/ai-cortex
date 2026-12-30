import datetime
import json
import os
import secrets
import tempfile
from dataclasses import dataclass, field

import ai_cortex.config as config

DEFAULT_MAX_SESSIONS = 50
TITLE_MAX_CHARS = 60


def sessions_dir() -> str:
    return os.path.join(config.CONFIG_DIR, "sessions")


def now_iso() -> str:
    return datetime.datetime.now().isoformat(timespec="seconds")


def new_session_id() -> str:
    return datetime.datetime.now().strftime("%Y%m%d-%H%M%S-") + secrets.token_hex(2)


def is_user_turn(message: dict) -> bool:
    return message.get("role") == "user" and message.get("kind") is None


def make_title(messages: list[dict]) -> str:
    first = next((m["content"] for m in messages if is_user_turn(m)), "")
    line = " ".join(first.split())
    return line if len(line) <= TITLE_MAX_CHARS else line[:TITLE_MAX_CHARS - 1] + "…"


@dataclass
class Session:
    id: str
    cwd: str
    model: str
    provider: str
    created: str = field(default_factory=now_iso)

    @property
    def path(self) -> str:
        return os.path.join(sessions_dir(), f"{self.id}.json")


def start_session(cwd: str, model: str, provider: str) -> Session:
    return Session(id=new_session_id(), cwd=cwd, model=model, provider=provider)


def conversation_only(messages: list[dict]) -> list[dict]:
    return [m for m in messages if m.get("role") != "system"]


def save_session(session: Session, messages: list[dict], max_sessions: int = DEFAULT_MAX_SESSIONS) -> bool:
    if max_sessions <= 0:
        return False
    convo = conversation_only(messages)
    if not any(is_user_turn(m) for m in convo):
        return False
    directory = sessions_dir()
    os.makedirs(directory, mode=0o700, exist_ok=True)
    data = {
        "id": session.id, "created": session.created, "updated": now_iso(), "cwd": session.cwd,
        "model": session.model, "provider": session.provider, "title": make_title(convo),
        "turns": sum(1 for m in convo if is_user_turn(m)), "messages": convo,
    }
    fd, tmp = tempfile.mkstemp(dir=directory, prefix=".tmp-", suffix=".json")
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(data, f, ensure_ascii=False)
        os.chmod(tmp, 0o600)
        os.replace(tmp, session.path)
    except Exception:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise
    prune_sessions(max_sessions)
    return True


def session_files() -> list[str]:
    directory = sessions_dir()
    if not os.path.isdir(directory):
        return []
    paths = [os.path.join(directory, f) for f in os.listdir(directory)
             if f.endswith(".json") and not f.startswith(".")]
    return sorted(paths, key=os.path.getmtime, reverse=True)


def prune_sessions(max_sessions: int):
    for path in session_files()[max_sessions:]:
        for target in (path, path.removesuffix(".json") + ".learning_local.md"):
            try:
                os.remove(target)
            except OSError:
                pass


def read_session(path: str) -> dict | None:
    try:
        with open(path) as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return None
    if not isinstance(data, dict) or not isinstance(data.get("messages"), list) or not data.get("id"):
        return None
    return data


def list_sessions(cwd: str | None = None, limit: int | None = None) -> list[dict]:
    found = []
    for path in session_files():
        data = read_session(path)
        if data is None or (cwd is not None and data.get("cwd") != cwd):
            continue
        found.append(data)
        if limit and len(found) >= limit:
            break
    return found


def load_session(session_id: str) -> dict | None:
    return read_session(os.path.join(sessions_dir(), f"{session_id}.json"))


def session_from_data(data: dict) -> Session:
    return Session(id=data["id"], cwd=data.get("cwd", ""), model=data.get("model", ""),
                   provider=data.get("provider", ""), created=data.get("created") or now_iso())


def describe(data: dict) -> str:
    when = (data.get("updated") or "").replace("T", " ")[:16]
    turns = data.get("turns", 0)
    return f"{when}  {turns} turn{'s' if turns != 1 else ''}  {data.get('title') or '(untitled)'}"


def last_exchange(messages: list[dict]) -> tuple[str, str]:
    question = next((m["content"] for m in reversed(messages) if is_user_turn(m)), "")
    answer = next((m["content"] for m in reversed(messages)
                   if m.get("role") == "assistant" and (m.get("content") or "").strip()), "")
    return question, answer
