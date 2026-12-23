import os

from ai_cortex import tools
from ai_cortex.tools import TOOL_FUNCTIONS, TOOL_SCHEMAS, list_dir, read_file, search_files, write_file


def make_file(tmp_path, name, lines):
    path = tmp_path / name
    path.write_text("\n".join(lines) + "\n")
    return str(path)


def test_every_schema_has_a_function_and_vice_versa():
    schema_names = {s["function"]["name"] for s in TOOL_SCHEMAS}
    assert schema_names == set(TOOL_FUNCTIONS)


def test_read_file_numbers_lines_and_reports_total(tmp_path):
    path = make_file(tmp_path, "a.txt", [f"line {i}" for i in range(1, 6)])
    out = read_file(path)
    assert out.splitlines()[0] == f"[{path}: lines 1-5 of 5]"
    assert "    3| line 3" in out
    assert "more lines not shown" not in out


def test_read_file_chunks_big_files_and_points_to_rest(tmp_path):
    path = make_file(tmp_path, "big.txt", [f"row {i}" for i in range(1, 501)])
    out = read_file(path)
    assert f"[{path}: lines 1-200 of 500]" in out
    assert "300 more lines not shown" in out
    assert "offset=201" in out


def test_read_file_offset_and_limit(tmp_path):
    path = make_file(tmp_path, "big.txt", [f"row {i}" for i in range(1, 501)])
    out = read_file(path, offset=450, limit=3)
    assert "  450| row 450" in out and "  452| row 452" in out
    assert "row 453" not in out


def test_read_file_errors(tmp_path):
    assert read_file(str(tmp_path / "missing.txt")).startswith("Error:")
    path = make_file(tmp_path, "a.txt", ["x"])
    assert "past the end" in read_file(path, offset=99)


def test_read_file_respects_char_cap(tmp_path, monkeypatch):
    monkeypatch.setattr(tools, "READ_MAX_CHARS", 200)
    path = make_file(tmp_path, "wide.txt", ["x" * 80 for _ in range(50)])
    out = read_file(path)
    assert "more lines not shown" in out
    assert len(out) < 1000


def test_search_single_file_case_insensitive_with_context(tmp_path):
    path = make_file(tmp_path, "notes.txt", ["alpha", "beta", "Timeout = 30", "gamma", "delta"])
    out = search_files("timeout", path, context=1)
    assert "    3: Timeout = 30" in out
    assert "    2- beta" in out and "    4- gamma" in out
    assert "1 matching lines shown" in out


def test_search_regex_alternatives_and_invalid_regex(tmp_path):
    path = make_file(tmp_path, "c.py", ["retry = 3", "x = (", "max_attempts = 5"])
    out = search_files("retry|max_attempts", path, context=0)
    assert "retry = 3" in out and "max_attempts = 5" in out
    assert "x = (" in search_files("x = (", path, context=0)


def test_search_directory_skips_junk_and_binaries(tmp_path):
    make_file(tmp_path, "keep.py", ["needle here"])
    (tmp_path / ".git").mkdir()
    make_file(tmp_path / ".git", "config", ["needle in git"])
    (tmp_path / "node_modules").mkdir()
    make_file(tmp_path / "node_modules", "lib.js", ["needle in deps"])
    (tmp_path / "blob.bin").write_bytes(b"needle\0\0binary")
    out = search_files("needle", str(tmp_path))
    assert "keep.py" in out
    assert ".git" not in out and "node_modules" not in out and "blob.bin" not in out


def test_search_no_match_and_missing_path(tmp_path):
    path = make_file(tmp_path, "a.txt", ["hello"])
    assert search_files("zzz", path).startswith("No matches")
    assert search_files("x", str(tmp_path / "nope")).startswith("Error: path not found")


def test_search_caps_matches(tmp_path, monkeypatch):
    monkeypatch.setattr(tools, "SEARCH_MAX_MATCHES", 5)
    path = make_file(tmp_path, "many.txt", ["hit"] * 50)
    out = search_files("hit", path, context=0)
    assert "stopped at 5 matches" in out


def test_write_file_and_list_dir(tmp_path):
    target = tmp_path / "sub" / "new.txt"
    assert "Successfully wrote" in write_file(str(target), "hi")
    assert target.read_text() == "hi"
    assert list_dir(str(tmp_path / "sub")) == "new.txt"
    assert list_dir(str(tmp_path / "missing")).startswith("Error:")
    os.makedirs(tmp_path / "empty")
    assert list_dir(str(tmp_path / "empty")) == "(empty directory)"
