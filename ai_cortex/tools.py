import difflib
import os
import re
import signal
import subprocess
import time

from ai_cortex.search import web_search
from ai_cortex.web import fetch_url

BASH_TIMEOUT = 300
BASH_MAX_OUTPUT_CHARS = 20_000
READ_DEFAULT_LIMIT = 200
READ_MAX_CHARS = 20_000
SEARCH_MAX_MATCHES = 30
SUGGEST_READ_PADDING = 5
SUGGEST_READ_MAX_LINES = 80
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


LINE_NUMBER_PREFIX = re.compile(r"^\s*\d+[|:-] ?", re.MULTILINE)
EDIT_SNIPPET_CONTEXT = 3


def strip_line_numbers(text: str) -> str:
    lines = text.split("\n")
    if lines and all(LINE_NUMBER_PREFIX.match(l) for l in lines if l.strip()):
        return LINE_NUMBER_PREFIX.sub("", text)
    return text


def find_ignoring_trailing_space(content: str, old_text: str) -> list[tuple[int, int]]:
    file_lines = content.splitlines(keepends=True)
    want = [l.rstrip() for l in old_text.rstrip("\n").split("\n")]
    offsets, pos = [], 0
    for line in file_lines:
        offsets.append(pos)
        pos += len(line)
    offsets.append(pos)
    spans = []
    for i in range(len(file_lines) - len(want) + 1):
        if all(file_lines[i + j].rstrip() == want[j] for j in range(len(want))):
            end = offsets[i + len(want)]
            if not old_text.endswith("\n") and file_lines[i + len(want) - 1].endswith("\n"):
                end -= len(file_lines[i + len(want) - 1]) - len(file_lines[i + len(want) - 1].rstrip("\r\n"))
            spans.append((offsets[i], end))
    return spans


def closest_lines_hint(content: str, old_text: str) -> str:
    first = next((l.strip() for l in old_text.split("\n") if l.strip()), "")
    lines = content.split("\n")
    candidates = difflib.get_close_matches(first, [l.strip() for l in lines], n=1, cutoff=0.5)
    if not candidates:
        return ""
    idx = next(i for i, l in enumerate(lines) if l.strip() == candidates[0])
    lo, hi = max(0, idx - 2), min(len(lines), idx + 3)
    snippet = "\n".join(f"{n + 1:>5}| {lines[n]}" for n in range(lo, hi))
    return f"\nClosest match in the file:\n{snippet}"


def numbered_snippet(content: str, start: int, end: int) -> str:
    lines = content.split("\n")
    first = content[:start].count("\n")
    last = first + content[start:end].count("\n")
    lo, hi = max(0, first - EDIT_SNIPPET_CONTEXT), min(len(lines), last + EDIT_SNIPPET_CONTEXT + 1)
    return "\n".join(f"{n + 1:>5}| {lines[n]}" for n in range(lo, hi))


def edit_file(path: str, old_text: str, new_text: str, replace_all: bool = False) -> str:
    if not os.path.isfile(path):
        return f"Error: file not found: {path}. Use write_file to create a new file."
    try:
        with open(path, "r", newline="", errors="replace") as f:
            content = f.read()
    except Exception as e:
        return f"Error: {e}"
    if not old_text:
        return "Error: old_text is empty. Give the exact text to replace (use write_file to create files)."
    if old_text == new_text:
        return "Error: old_text and new_text are identical; nothing to change."

    if "\r\n" in content and "\r\n" not in old_text:
        old_text, new_text = old_text.replace("\n", "\r\n"), new_text.replace("\n", "\r\n")

    note = ""
    count = content.count(old_text)
    if count == 0:
        stripped_old = strip_line_numbers(old_text)
        if stripped_old != old_text and content.count(stripped_old):
            old_text, new_text = stripped_old, strip_line_numbers(new_text)
            count = content.count(old_text)
            note = " (line-number prefixes from read_file were removed from old_text/new_text)"
    if count == 0:
        spans = find_ignoring_trailing_space(content, strip_line_numbers(old_text))
        if len(spans) == 1:
            start, end = spans[0]
            updated = content[:start] + strip_line_numbers(new_text) + content[end:]
            return write_edit(path, updated, start, start + len(strip_line_numbers(new_text)), 1,
                              " (matched ignoring trailing whitespace)")
        if len(spans) > 1:
            count = len(spans)
        else:
            return ("Error: old_text was not found in the file. It must match the file exactly, including "
                    "indentation. Read the file again and copy the text without line-number prefixes."
                    + closest_lines_hint(content, old_text))
    if count > 1 and not replace_all:
        first_lines = []
        pos = content.find(old_text)
        while pos != -1 and len(first_lines) < 10:
            first_lines.append(str(content[:pos].count("\n") + 1))
            pos = content.find(old_text, pos + 1)
        where = f" at lines {', '.join(first_lines)}" if first_lines else ""
        return (f"Error: old_text appears {count} times{where}. Include more surrounding lines so it is "
                "unique, or set replace_all to true to change every occurrence.")

    start = content.find(old_text)
    if replace_all:
        updated = content.replace(old_text, new_text)
    else:
        updated = content[:start] + new_text + content[start + len(old_text):]
    return write_edit(path, updated, start, start + len(new_text), count if replace_all else 1, note)


def write_edit(path: str, updated: str, start: int, end: int, replaced: int, note: str) -> str:
    try:
        with open(path, "w", newline="") as f:
            f.write(updated)
    except Exception as e:
        return f"Error: {e}"
    plural = "s" if replaced != 1 else ""
    return (f"Edited {path}: replaced {replaced} occurrence{plural}{note}. The edited area now reads:\n"
            + numbered_snippet(updated, start, end))


def stop_process_tree(proc: subprocess.Popen):
    try:
        if os.name == "nt":
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True)
        else:
            os.killpg(proc.pid, signal.SIGKILL)
    except Exception:
        proc.kill()


def cap_output(text: str) -> str:
    if len(text) <= BASH_MAX_OUTPUT_CHARS:
        return text
    half = BASH_MAX_OUTPUT_CHARS // 2
    removed = len(text) - 2 * half
    return text[:half] + f"\n[... {removed:,} characters of output removed ...]\n" + text[-half:]


def format_command_output(stdout: str, stderr: str) -> str:
    output = stdout or ""
    if stderr:
        output += f"\nSTDERR: {stderr}"
    return output


def run_bash(command: str) -> str:
    extra = {} if os.name == "nt" else {"start_new_session": True}
    try:
        proc = subprocess.Popen(command, shell=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                stdin=subprocess.DEVNULL, text=True, errors="replace", **extra)
    except Exception as e:
        return f"Error: {e}"
    try:
        stdout, stderr = proc.communicate(timeout=BASH_TIMEOUT)
    except subprocess.TimeoutExpired:
        stop_process_tree(proc)
        try:
            stdout, stderr = proc.communicate(timeout=5)
        except Exception:
            stdout, stderr = "", ""
        partial = format_command_output(stdout, stderr).strip()
        note = (f"Error: command timed out after {BASH_TIMEOUT} seconds and was stopped "
                "(the limit is bash_timeout in ~/.ai-cortex/config.yaml).")
        return note + (f"\nOutput before it was stopped:\n{cap_output(partial)}" if partial else "")
    output = format_command_output(stdout, stderr)
    if proc.returncode != 0:
        output += f"\nExit code: {proc.returncode}"
    return cap_output(output) or "(no output)"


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
    first_file, first_ranges = None, []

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
        if first_file is None:
            first_file, first_ranges = fp, ranges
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
             ". These are only short snippets. Before answering, read the full section with " + \
             suggest_read(first_file, first_ranges) + "]"
    return text + footer


def suggest_read(path: str, ranges: list[list[int]]) -> str:
    start = max(0, ranges[0][0] - SUGGEST_READ_PADDING)
    end = start
    for lo, hi in ranges:
        if hi + SUGGEST_READ_PADDING - start > SUGGEST_READ_MAX_LINES:
            break
        end = hi + SUGGEST_READ_PADDING
    end = max(end, min(ranges[0][1] + SUGGEST_READ_PADDING, start + SUGGEST_READ_MAX_LINES))
    return f'read_file(path="{path}", offset={start + 1}, limit={end - start + 1}).'


TOOL_FUNCTIONS = {
    "read_file": read_file,
    "write_file": write_file,
    "edit_file": edit_file,
    "run_bash": run_bash,
    "list_dir": list_dir,
    "search_files": search_files,
    "fetch_url": fetch_url,
    "web_search": web_search,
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
            "description": (
                "Create a new file, or completely replace a file's contents. To change part of an existing "
                "file, use edit_file instead."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path to write to"},
                    "content": {"type": "string", "description": "The full content of the file"},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": (
                "Change part of an existing file by replacing an exact piece of text. Read the file first. "
                "old_text must match the file exactly, including indentation, WITHOUT the line-number "
                "prefixes shown by read_file. Include a few surrounding lines so old_text is unique. "
                "Returns the edited lines so you can check the result."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File to edit"},
                    "old_text": {"type": "string", "description": "Exact existing text to replace"},
                    "new_text": {"type": "string", "description": "Replacement text"},
                    "replace_all": {"type": "boolean", "description": "Replace every occurrence. Default false."},
                },
                "required": ["path", "old_text", "new_text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_bash",
            "description": (
                "Run a shell command and return its output and exit code. Commands are stopped if they run "
                "longer than the configured time limit (default 5 minutes). Very long output is shortened. "
                "Do not start commands that wait for input or never finish (servers, watch modes)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Shell command to run"}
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
            "description": (
                "Fetch a web page (or JSON / plain text URL) and return it as readable text: headings, "
                "paragraphs, lists, tables, code blocks and links, without scripts or menus. Returns "
                "8,000 characters per call; if more remain, call again with offset to continue. Use find "
                "to get only the lines matching a keyword or regex on a long page."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "Full URL starting with http:// or https://"},
                    "offset": {"type": "integer", "description": "Character position to start from (1-based). Default 1."},
                    "find": {"type": "string", "description": "Optional keyword or regex; returns only matching lines with context"},
                },
                "required": ["url"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": (
                "Search the web and get the top results (title, URL, date and a relevant excerpt each). Use it for "
                "current information or anything not in the user's files. The excerpts are partial: when you need "
                "details, read the best result with fetch_url."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "What to search for, in a few keywords or a short question"},
                    "num_results": {"type": "integer", "description": "How many results to return (1-10). Default 5."},
                },
                "required": ["query"],
            },
        },
    },
]
