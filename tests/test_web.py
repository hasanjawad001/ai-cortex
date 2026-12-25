import pytest

import ai_cortex.web as web
from ai_cortex.web import fetch_url, html_to_text

ARTICLE = """<!doctype html><html><head><title>Retry Guide &amp; Tips</title>
<style>body { color: red }</style><script>var tracking = "SECRET_SCRIPT";</script></head><body>
<nav><a href="/">Home</a><a href="/docs">NAV_LINK</a></nav>
<main><h1>Configuring   retries</h1>
<p>Set the <b>timeout</b> &lt;in seconds&gt; before each retry. See <a href="/api">the API</a>.</p>
<ul><li>max_attempts: 5</li><li>backoff: 2.0</li></ul>
<table><tr><th>Option</th><th>Default</th></tr><tr><td>timeout</td><td>30</td></tr></table>
<pre>def retry(fn):
    for attempt in range(3):
        fn()</pre>
<img src="d.png" alt="retry diagram">
<p>""" + "Extra detail sentence. " * 40 + """</p></main>
<footer>FOOTER_TEXT</footer></body></html>"""


@pytest.fixture(autouse=True)
def empty_cache():
    web.PAGE_CACHE.clear()
    yield
    web.PAGE_CACHE.clear()


@pytest.fixture
def site(fake_server):
    hits = {}

    def handler(method, path, headers, body):
        hits[path] = hits.get(path, 0) + 1
        if path == "/article":
            return 200, ARTICLE.encode(), "text/html; charset=utf-8"
        if path == "/long":
            lines = "".join(f"<p>Paragraph {i}: " + "word " * 30 + "</p>" for i in range(400))
            return 200, f"<html><body>{lines}</body></html>".encode(), "text/html"
        if path == "/data.json":
            return 200, b'{"name": "demo", "items": [1, 2]}', "application/json"
        if path == "/notes.txt":
            return 200, b"plain line one\nplain line two\n", "text/plain"
        if path == "/doc.pdf":
            return 200, b"%PDF-1.7\n\0\0binary", "application/pdf"
        if path == "/latin":
            return 200, "<html><body><p>Café crème</p></body></html>".encode("latin-1"), "text/html; charset=iso-8859-1"
        if path == "/huge":
            return 200, b"x" * 300, "text/plain"
        if path == "/old":
            return 301, b"", "text/html"
        if path == "/empty":
            return 200, b"<html><body><script>app()</script></body></html>", "text/html"
        return 404, b"<h1>Not Found</h1>", "text/html"

    url = fake_server(handler)
    return url, hits


def test_html_becomes_readable_markdown_like_text(site):
    url, _ = site
    out = fetch_url(url + "/article")
    assert out.splitlines()[0] == f"[Retry Guide & Tips — {url}/article]"
    assert "# Configuring retries" in out
    assert "Set the timeout <in seconds> before each retry." in out
    assert f"[the API]({url}/api)" in out
    assert "- max_attempts: 5" in out
    assert "| Option | Default |" in out and "| timeout | 30 |" in out
    assert "```\ndef retry(fn):\n    for attempt in range(3):\n        fn()\n```" in out
    assert "[image: retry diagram]" in out
    for junk in ("SECRET_SCRIPT", "color: red", "NAV_LINK", "FOOTER_TEXT"):
        assert junk not in out


def test_falls_back_to_full_page_without_main_element():
    title, text = html_to_text("<html><body><div><p>Short page body.</p></div><footer>f</footer></body></html>")
    assert text == "Short page body."


def test_long_page_is_chunked_and_continues_at_offset(site):
    url, hits = site
    first = fetch_url(url + "/long")
    assert "[characters 1-" in first and "more characters. Call fetch_url with offset=" in first
    next_offset = int(first.rsplit("offset=", 1)[1].split()[0])
    second = fetch_url(url + "/long", offset=next_offset)
    assert f"[characters {next_offset:,}-" in second
    assert "Paragraph 0:" in first and "Paragraph 0:" not in second
    assert first.split("\n")[-2] != second.split("\n")[2]
    assert hits["/long"] == 1


def test_chunks_cover_whole_page_without_gaps(site):
    url, _ = site
    total_text = web.get_page(url + "/long")["text"]
    offset, collected = 1, ""
    while True:
        out = fetch_url(url + "/long", offset=offset)
        body = out.split("\n", 2)[2]
        if "more characters. Call fetch_url with offset=" in body:
            body, tail = body.rsplit("\n[", 1)
            collected += body
            offset = int(tail.split("offset=")[1].split()[0])
        else:
            collected += body
            break
    assert collected == total_text


def test_find_returns_matching_lines_with_context(site):
    url, _ = site
    out = fetch_url(url + "/long", find=r"Paragraph 250:")
    assert "1 matching lines" in out
    assert "Paragraph 250:" in out and "Paragraph 10:" not in out
    assert "No lines matching" in fetch_url(url + "/long", find="nonexistent-term")


def test_json_is_pretty_printed_and_text_passes_through(site):
    url, _ = site
    assert '"items": [\n    1,\n    2\n  ]' in fetch_url(url + "/data.json")
    assert "plain line one\nplain line two" in fetch_url(url + "/notes.txt")


def test_declared_charset_is_respected(site):
    url, _ = site
    assert "Café crème" in fetch_url(url + "/latin")


def test_binary_and_http_errors_are_clear(site):
    url, _ = site
    assert "application/pdf, not a web page" in fetch_url(url + "/doc.pdf")
    assert fetch_url(url + "/missing").startswith("Error: HTTP 404")
    assert fetch_url("http://127.0.0.1:9/x").startswith("Error: could not fetch")
    assert fetch_url("ftp://example.org").startswith("Error: url must start with")


def test_size_cap(site, monkeypatch):
    url, _ = site
    monkeypatch.setattr(web, "FETCH_MAX_BYTES", 100)
    out = fetch_url(url + "/huge")
    assert "download stopped at 100 bytes" in out
    assert "x" * 101 not in out


def test_page_without_readable_text(site):
    url, _ = site
    assert "no readable text" in fetch_url(url + "/empty")


def test_offset_past_end_and_errors_are_not_cached(site):
    url, hits = site
    assert "past the end" in fetch_url(url + "/notes.txt", offset=10_000)
    fetch_url(url + "/missing")
    fetch_url(url + "/missing")
    assert hits["/missing"] == 2


def test_cache_is_bounded(site, monkeypatch):
    url, _ = site
    monkeypatch.setattr(web, "CACHE_MAX_PAGES", 2)
    for path in ("/article", "/notes.txt", "/data.json"):
        fetch_url(url + path)
    assert list(web.PAGE_CACHE) == [url + "/notes.txt", url + "/data.json"]
