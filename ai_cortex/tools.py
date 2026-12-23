import os
import re
import subprocess
import time
import urllib.request

READ_DEFAULT_LIMIT = 200
READ_MAX_CHARS = 20_000
SEARCH_MAX_MATCHES = 30
SEARCH_TIME_LIMIT = 10
SEARCH_MAX_FILE_BYTES = 2_000_000
SKIP_DIRS = {".git", ".venv", "venv", "node_modules", "__pycache__", ".mypy_cache",
             ".pytest_cache", ".tox", "dist", "build", ".idea", ".vscode", "$RECYCLE.BIN"}


def read_file(path: str, offset: int = 1, limit: int = READ_DEFAULT_LIMIT) -> str:
    try:
        with open(path, "r", errors="replace") as f:
            lines = f.read().splitlines()
    except Exception as e:
        return f"Error: {e}"
    total = len(lines)
    if total == 0:
        return "(empty file)"
    offset = max(1, int(offset or 1))
    limit = max(1, int(limit or READ_DEFAULT_LIMIT))
    if offset > total:
        return f"Error: offset {offset} is past the end of the file ({total} lines)."

    out, size, end = [], 0, offset - 1
    for i in range(offset - 1, min(total, offset - 1 + limit)):
        line = f"{i + 1:>5}| {lines[i]}"
        if size + len(line) > READ_MAX_CHARS and out:
            break
        out.append(line)
        size += len(line) + 1
        end = i + 1

    header = f"[{path}: lines {offset}-{end} of {total}]"
    text = header + "\n" + "\n".join(out)
    if end < total:
        text += (f"\n[{total - end} more lines not shown. To find specific info, call "
                 f"search_files(pattern=..., path=\"{path}\"), or read on with offset={end + 1}.]")
    return text


def write_file(path: str, content: str) -> str:
    try:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w") as f:
            f.write(content)
        return f"Successfully wrote to {path}"
    except Exception as e:
        return f"Error: {e}"


def run_bash(command: str) -> str:
    try:
        result = subprocess.run(
            command, shell=True, capture_output=True, text=True, timeout=30
        )
        output = result.stdout
        if result.stderr:
            output += f"\nSTDERR: {result.stderr}"
        if result.returncode != 0:
            output += f"\nExit code: {result.returncode}"
        return output or "(no output)"
    except subprocess.TimeoutExpired:
        return "Error: command timed out after 30 seconds"
    except Exception as e:
        return f"Error: {e}"


def list_dir(path: str = ".") -> str:
    try:
        entries = os.listdir(path)
        if not entries:
            return "(empty directory)"
        return "\n".join(sorted(entries))
    except Exception as e:
        return f"Error: {e}"


def _iter_files(path: str):
    if os.path.isfile(path):
        yield path
        return
    for root, dirs, files in os.walk(path):
        dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS and not d.startswith("."))
        for name in sorted(files):
            yield os.path.join(root, name)


def search_files(pattern: str, path: str = ".", context: int = 2) -> str:
    try:
        rx = re.compile(pattern, re.IGNORECASE)
    except re.error:
        rx = re.compile(re.escape(pattern), re.IGNORECASE)
    if not os.path.exists(path):
        return f"Error: path not found: {path}"

    context = max(0, min(int(context or 0), 10))
    start = time.time()
    blocks, n_matches, files_scanned, timed_out = [], 0, 0, False

    for fp in _iter_files(path):
        if time.time() - start > SEARCH_TIME_LIMIT:
            timed_out = True
            break
        try:
            if os.path.getsize(fp) > SEARCH_MAX_FILE_BYTES:
                continue
            with open(fp, "rb") as f:
                data = f.read()
            if b"\0" in data[:4096]:
                continue
            lines = data.decode("utf-8", errors="replace").splitlines()
        except Exception:
            continue
        files_scanned += 1

        hits = [i for i, l in enumerate(lines) if rx.search(l)]
        if not hits:
            continue
        ranges = []
        for i in hits:
            lo, hi = max(0, i - context), min(len(lines) - 1, i + context)
            if ranges and lo <= ranges[-1][1] + 1:
                ranges[-1][1] = hi
            else:
                ranges.append([lo, hi])
        hit_set = set(hits)
        for lo, hi in ranges:
            body = "\n".join(
                f"{j + 1:>5}{':' if j in hit_set else '-'} {lines[j]}" for j in range(lo, hi + 1)
            )
            blocks.append(f"--- {fp} (lines {lo + 1}-{hi + 1})\n{body}")
        n_matches += len(hits)
        if n_matches >= SEARCH_MAX_MATCHES:
            break

    if not blocks:
        note = " (stopped early: search took too long; use a narrower path)" if timed_out else ""
        return f"No matches for '{pattern}' in {path} ({files_scanned} files searched){note}"

    text = "\n".join(blocks)
    if len(text) > READ_MAX_CHARS:
        text = text[:READ_MAX_CHARS] + "\n...[output cut]"
    notes = []
    if n_matches >= SEARCH_MAX_MATCHES:
        notes.append(f"stopped at {SEARCH_MAX_MATCHES} matches; use a more specific pattern or path")
    if timed_out:
        notes.append("search time limit reached; use a narrower path")
    footer = f"\n[{n_matches} matching lines shown" + (f"; {'; '.join(notes)}" if notes else "") + \
             ". Use read_file(path, offset, limit) to read more around a match.]"
    return text + footer


def fetch_url(url: str) -> str:
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "cortex/0.1"})
        with urllib.request.urlopen(req, timeout=10) as resp:
            content = resp.read().decode("utf-8", errors="replace")
        if len(content) > 2000:
            return content[:2000] + f"\n... (truncated, {len(content)} chars total)"
        return content
    except Exception as e:
        return f"Error: {e}"


TOOL_FUNCTIONS = {
    "read_file": read_file,
    "write_file": write_file,
    "run_bash": run_bash,
    "list_dir": list_dir,
    "search_files": search_files,
    "fetch_url": fetch_url,
}

TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": (
                "Read a text file. Returns numbered lines (max 200 per call by default) and says how many "
                "lines the file has in total. For a big file, or when looking for specific info, call "
                "search_files on the file FIRST, then read_file with offset/limit around the matching line numbers."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path to read"},
                    "offset": {"type": "integer", "description": "First line number to read (1-based). Default 1."},
                    "limit": {"type": "integer", "description": "Number of lines to read. Default 200."},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Write content to a file at the given path",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path to write to"},
                    "content": {"type": "string", "description": "Content to write"},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_bash",
            "description": "Run a bash command and return its output",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Bash command to run"}
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_dir",
            "description": "List files and directories at the given path",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Directory path to list", "default": "."}
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_files",
            "description": (
                "Find text in ONE FILE or a whole directory. Case-insensitive; the pattern is a regex, so use "
                "'timeout|retry|max_attempts' to try several keywords at once. Returns file path, line numbers "
                "and surrounding lines. Best way to find specific info in a large file. Prefer this over "
                "run_bash grep."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Keyword or regex, e.g. 'def main|class Config'"},
                    "path": {"type": "string", "description": "File OR directory to search. Default: current directory."},
                    "context": {"type": "integer", "description": "Lines of context around each match (0-10). Default 2."},
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fetch_url",
            "description": "Fetch content from a URL. Returns first 2000 characters",
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "URL to fetch"}
                },
                "required": ["url"],
            },
        },
    },
]
