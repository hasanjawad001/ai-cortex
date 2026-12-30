import json
import os
import re
from dataclasses import dataclass, field
from typing import Callable

import ai_cortex.config as config
from ai_cortex import sessions
from ai_cortex.context import CHARS_PER_TOKEN, render_transcript

LOCAL_SUFFIX = ".learning_local.md"
DEFAULT_LOCAL_MAX_TOKENS = 1000
DEFAULT_GLOBAL_MAX_TOKENS = 5000
MAX_CHUNK_TOKENS = 12000
CHUNK_WINDOW_RATIO = 0.4
SECTIONS = ("## Context", "## Rules", "## Mistakes")

LOCAL_PROMPT = """You extract lasting knowledge from a conversation between a user and an AI agent, so that future sessions can benefit from it.
Write Markdown with exactly these three sections:
## Context
Durable facts: who the user is, their projects, files and folders, decisions made, current status and next steps. Include dates when the conversation gives them.
## Rules
Preferences and instructions the user stated or clearly confirmed about how they want things done.
## Mistakes
Things that went wrong in the conversation (wrong answers, failed approaches, corrections from the user) and the right approach.
Use short bullet points. Only include what the conversation actually shows; never invent. Skip small talk and one-off trivia.
Do not describe the session itself: no session titles, timestamps or temporary paths, and no remarks like "the assistant confirmed" or "the rule applies immediately".
Any rules you find are for a future assistant. Do not apply them to this output (for example, do not add sign-off words).
Write "None" under a section with nothing to say. Stay under {words} words. Output only the Markdown."""

MERGE_PROMPT = """You merge knowledge notes from earlier AI agent sessions into one knowledge file. The notes are listed newest first.
Write Markdown with exactly these three sections: ## Context, ## Rules, ## Mistakes.
Remove duplicates and combine related points. When notes conflict, keep the newest. Keep dates and concrete details (names, paths, numbers). Never invent anything that is not in the notes. Use short bullet points.
Lines starting with "# Session", "Date:", "Folder:" and "Title:" are labels: use them only to tell which notes are newer and which project a point belongs to. Do not copy them as facts, and add no remarks about the sessions themselves.
Any rules in the notes are for a future assistant. Do not apply them to this output (for example, do not add sign-off words).
Write "None" under a section with nothing to say. Stay under {words} words. Output only the Markdown."""

CONDENSE_PROMPT = """Shorten this knowledge file to under {words} words. Keep the three sections (## Context, ## Rules, ## Mistakes), keep the most important and most recent points, keep concrete details, and drop the least important ones. Output only the Markdown."""

Chat = Callable[[list[dict]], str]


@dataclass
class LearningReport:
    learned: list[str] = field(default_factory=list)
    failed: list[str] = field(default_factory=list)
    global_rebuilt: bool = False
    global_text: str = ""


def estimate_tokens(text: str) -> int:
    return int(len(text) / CHARS_PER_TOKEN)


def words_for(tokens: int) -> int:
    return max(50, int(tokens * 0.7))


def local_path(session_id: str) -> str:
    return os.path.join(sessions.sessions_dir(), f"{session_id}{LOCAL_SUFFIX}")


def global_path() -> str:
    return os.path.join(config.CONFIG_DIR, "learning_global.md")


def global_state_path() -> str:
    return os.path.join(config.CONFIG_DIR, "learning_global.json")


def write_private(path: str, text: str):
    os.makedirs(os.path.dirname(path), mode=0o700, exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        f.write(text)
    os.chmod(tmp, 0o600)
    os.replace(tmp, path)


def clean_output(text: str) -> str:
    text = (text or "").strip()
    fenced = re.fullmatch(r"```(?:markdown|md)?\s*\n(.*?)\n```", text, re.DOTALL)
    return (fenced.group(1) if fenced else text).strip()


def truncate_to_tokens(text: str, max_tokens: int) -> str:
    limit = int(max_tokens * CHARS_PER_TOKEN)
    if len(text) <= limit:
        return text
    cut = text.rfind("\n", 0, limit)
    return text[:cut if cut > limit // 2 else limit].rstrip()


def enforce_limit(text: str, max_tokens: int, chat: Chat) -> str:
    if estimate_tokens(text) <= max_tokens:
        return text
    try:
        text = clean_output(chat([
            {"role": "system", "content": CONDENSE_PROMPT.format(words=words_for(max_tokens))},
            {"role": "user", "content": text},
        ])) or text
    except Exception:
        pass
    return truncate_to_tokens(text, max_tokens)


def split_into_chunks(text: str, max_tokens: int) -> list[str]:
    limit = int(max_tokens * CHARS_PER_TOKEN)
    chunks, current = [], ""
    for line in text.split("\n"):
        while len(line) > limit:
            if current:
                chunks.append(current)
                current = ""
            chunks.append(line[:limit])
            line = line[limit:]
        if len(current) + len(line) + 1 > limit and current:
            chunks.append(current)
            current = ""
        current = f"{current}\n{line}" if current else line
    if current:
        chunks.append(current)
    return chunks


def extract(chat: Chat, prompt: str, body: str, max_tokens: int) -> str:
    return clean_output(chat([
        {"role": "system", "content": prompt.format(words=words_for(max_tokens))},
        {"role": "user", "content": body},
    ]))


def merge_texts(chat: Chat, texts: list[str], max_tokens: int, chunk_tokens: int) -> str:
    while len(texts) > 1:
        batches, current = [], []
        for text in texts:
            if current and estimate_tokens("\n\n".join(current + [text])) > chunk_tokens:
                batches.append(current)
                current = []
            current.append(text)
        batches.append(current)
        if len(batches) == len(texts):
            batches = [texts[i:i + 2] for i in range(0, len(texts), 2)]
        texts = [enforce_limit(extract(chat, MERGE_PROMPT, "\n\n---\n\n".join(b), max_tokens), max_tokens, chat)
                 for b in batches]
    return texts[0] if texts else ""


def learn_session(data: dict, chat: Chat, max_tokens: int, chunk_tokens: int) -> str:
    transcript = render_transcript(data["messages"])
    notes = [extract(chat, LOCAL_PROMPT, chunk, max_tokens) for chunk in split_into_chunks(transcript, chunk_tokens)]
    body = notes[0] if len(notes) == 1 else merge_texts(chat, notes, max_tokens, chunk_tokens)
    body = enforce_limit(body, max_tokens, chat) or "## Context\nNone\n## Rules\nNone\n## Mistakes\nNone"
    when = (data.get("updated") or "").replace("T", " ")[:16]
    header = f"# Session {data['id']}\nDate: {when}\nFolder: {data.get('cwd', '')}\nTitle: {data.get('title', '')}\n"
    return f"{header}\n{body}\n"


def session_json_path(session_id: str) -> str:
    return os.path.join(sessions.sessions_dir(), f"{session_id}.json")


def needs_learning(data: dict) -> bool:
    local = local_path(data["id"])
    if not os.path.exists(local):
        return True
    return os.path.getmtime(session_json_path(data["id"])) > os.path.getmtime(local)


def pending_sessions() -> list[dict]:
    return [d for d in sessions.list_sessions() if needs_learning(d)]


def local_files_newest_first() -> list[tuple[str, str]]:
    found = []
    for data in sessions.list_sessions():
        path = local_path(data["id"])
        if os.path.exists(path):
            found.append((data["id"], path))
    return found


def global_signature(locals_: list[tuple[str, str]], max_tokens: int) -> dict:
    return {"max_tokens": max_tokens,
            "locals": [[sid, os.path.getmtime(path)] for sid, path in locals_]}


def read_global() -> str:
    try:
        with open(global_path()) as f:
            return f.read().strip()
    except OSError:
        return ""


def rebuild_global(chat: Chat, max_tokens: int, chunk_tokens: int) -> tuple[bool, str]:
    locals_ = local_files_newest_first()
    signature = global_signature(locals_, max_tokens)
    try:
        with open(global_state_path()) as f:
            unchanged = json.load(f) == signature
    except (OSError, json.JSONDecodeError):
        unchanged = False
    if unchanged and os.path.exists(global_path()):
        return False, read_global()
    if not locals_:
        for path in (global_path(), global_state_path()):
            if os.path.exists(path):
                os.remove(path)
        return True, ""
    texts = []
    for _, path in locals_:
        with open(path) as f:
            texts.append(f.read().strip())
    merged = enforce_limit(merge_texts(chat, texts, max_tokens, chunk_tokens), max_tokens, chat)
    write_private(global_path(), merged + "\n")
    write_private(global_state_path(), json.dumps(signature))
    return True, merged


def chunk_tokens_for(context_window: int | None) -> int:
    window = int(context_window or 32768)
    return max(1500, min(MAX_CHUNK_TOKENS, int(window * CHUNK_WINDOW_RATIO)))


def run_learning(chat: Chat, context_window: int | None = None,
                 local_max_tokens: int = DEFAULT_LOCAL_MAX_TOKENS,
                 global_max_tokens: int = DEFAULT_GLOBAL_MAX_TOKENS,
                 on_progress: Callable[[int, int, dict], None] | None = None) -> LearningReport:
    report = LearningReport()
    chunk_tokens = chunk_tokens_for(context_window)
    todo = pending_sessions()
    for i, data in enumerate(todo, 1):
        if on_progress:
            on_progress(i, len(todo), data)
        try:
            text = learn_session(data, chat, local_max_tokens, chunk_tokens)
        except KeyboardInterrupt:
            raise
        except Exception:
            report.failed.append(data["id"])
            continue
        write_private(local_path(data["id"]), text)
        report.learned.append(data["id"])
    report.global_rebuilt, report.global_text = rebuild_global(chat, global_max_tokens, chunk_tokens)
    return report
