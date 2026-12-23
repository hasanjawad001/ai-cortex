from ai_cortex.tools import edit_file

SOURCE = """def connect(host):
    timeout = 30
    retries = 3
    return open_socket(host, timeout)


def close(conn):
    conn.shutdown()
"""


def write(tmp_path, text=SOURCE, name="app.py"):
    path = tmp_path / name
    path.write_bytes(text.encode())
    return path


def test_exact_replace_returns_numbered_snippet(tmp_path):
    path = write(tmp_path)
    out = edit_file(str(path), "    timeout = 30", "    timeout = 60")
    assert out.startswith(f"Edited {path}: replaced 1 occurrence.")
    assert "    2|     timeout = 60" in out
    assert "timeout = 60" in path.read_text() and "timeout = 30" not in path.read_text()


def test_multiline_replace(tmp_path):
    path = write(tmp_path)
    edit_file(str(path), "    timeout = 30\n    retries = 3", "    timeout = 10\n    retries = 5\n    backoff = 2")
    text = path.read_text()
    assert "    retries = 5\n    backoff = 2\n    return" in text


def test_strips_read_file_line_number_prefixes(tmp_path):
    path = write(tmp_path)
    out = edit_file(str(path), "    2|     timeout = 30", "    2|     timeout = 45")
    assert "line-number prefixes" in out
    assert "    timeout = 45\n" in path.read_text()


def test_matches_ignoring_trailing_whitespace(tmp_path):
    path = write(tmp_path, SOURCE.replace("retries = 3", "retries = 3   "))
    out = edit_file(str(path), "    retries = 3\n    return open_socket(host, timeout)", "    retries = 4\n    return open_socket(host, timeout)")
    assert "ignoring trailing whitespace" in out
    text = path.read_text()
    assert "retries = 4\n    return open_socket(host, timeout)\n" in text
    assert "retries = 3" not in text


def test_not_found_gives_closest_match_hint(tmp_path):
    path = write(tmp_path)
    out = edit_file(str(path), "    timeout = 99", "    timeout = 1")
    assert out.startswith("Error: old_text was not found")
    assert "Closest match" in out and "timeout = 30" in out
    assert path.read_text() == SOURCE


def test_ambiguous_match_lists_lines_and_replace_all(tmp_path):
    path = write(tmp_path, "x = 1\ny = 2\nx = 1\n")
    out = edit_file(str(path), "x = 1", "x = 9")
    assert "appears 2 times at lines 1, 3" in out
    assert path.read_text() == "x = 1\ny = 2\nx = 1\n"
    out = edit_file(str(path), "x = 1", "x = 9", replace_all=True)
    assert "replaced 2 occurrences" in out
    assert path.read_text() == "x = 9\ny = 2\nx = 9\n"


def test_keeps_windows_line_endings(tmp_path):
    path = write(tmp_path, "a = 1\r\nb = 2\r\n")
    edit_file(str(path), "a = 1\nb = 2", "a = 1\nb = 3")
    assert path.read_bytes() == b"a = 1\r\nb = 3\r\n"


def test_input_errors(tmp_path):
    path = write(tmp_path)
    assert "file not found" in edit_file(str(tmp_path / "nope.py"), "a", "b")
    assert "old_text is empty" in edit_file(str(path), "", "b")
    assert "identical" in edit_file(str(path), "close", "close")
    assert path.read_text() == SOURCE
