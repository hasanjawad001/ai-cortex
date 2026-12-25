import json
import re
import socket
import urllib.error
import urllib.request
from html.parser import HTMLParser
from importlib.metadata import PackageNotFoundError, version
from urllib.parse import urljoin

FETCH_CHUNK_CHARS = 8000
FETCH_MAX_BYTES = 5_000_000
FETCH_TIMEOUT = 15
FIND_MAX_MATCHES = 30
FIND_CONTEXT_LINES = 2
CACHE_MAX_PAGES = 20
MAIN_CONTENT_MIN_CHARS = 500

try:
    _VERSION = version("ai-cortex")
except PackageNotFoundError:
    _VERSION = "dev"
USER_AGENT = f"Mozilla/5.0 (compatible; ai-cortex/{_VERSION}; +https://github.com/hasanjawad001/ai-cortex)"

SKIP_TAGS = {"script", "style", "noscript", "svg", "template", "iframe", "canvas", "head",
             "nav", "footer", "aside", "form", "button", "select", "dialog"}
BLOCK_TAGS = {"p", "div", "section", "article", "main", "header", "ul", "ol", "dl", "table",
              "figure", "figcaption", "details", "summary", "address", "hr", "dt", "dd"}
VOID_TAGS = {"br", "hr", "img", "input", "meta", "link", "area", "base", "col", "embed", "source", "track", "wbr"}
MAIN_TAGS = {"main", "article"}
TEXT_TYPES = ("text/", "application/xml", "application/xhtml", "application/javascript", "application/rss",
              "application/atom")

PAGE_CACHE: dict[str, dict] = {}


class TextExtractor(HTMLParser):
    def __init__(self, base_url: str):
        super().__init__(convert_charrefs=True)
        self.base_url = base_url
        self.parts: list[str] = []
        self.main_parts: list[str] = []
        self.title = ""
        self.skip_depth = 0
        self.main_depth = 0
        self.pre_depth = 0
        self.in_title = False
        self.link_href = None
        self.link_text: list[str] = []
        self.cell_index = 0

    def emit(self, text: str):
        if self.link_href is not None:
            self.link_text.append(text)
            return
        self.parts.append(text)
        if self.main_depth:
            self.main_parts.append(text)

    def handle_starttag(self, tag, attrs):
        if tag == "title":
            self.in_title = True
        if tag in SKIP_TAGS:
            if tag not in VOID_TAGS:
                self.skip_depth += 1
            return
        if self.skip_depth:
            return
        if tag in MAIN_TAGS:
            self.main_depth += 1
        if tag == "pre":
            self.pre_depth += 1
            self.emit("\n```\n")
        elif re.fullmatch(r"h[1-6]", tag):
            self.emit("\n\n" + "#" * int(tag[1]) + " ")
        elif tag == "li":
            self.emit("\n- ")
        elif tag == "tr":
            self.cell_index = 0
            self.emit("\n")
        elif tag in ("td", "th"):
            self.emit(" | " if self.cell_index else "| ")
            self.cell_index += 1
        elif tag == "blockquote":
            self.emit("\n> ")
        elif tag == "br":
            self.emit("\n")
        elif tag in BLOCK_TAGS:
            self.emit("\n\n")
        elif tag == "a":
            href = dict(attrs).get("href") or ""
            if href and not href.startswith(("#", "javascript:", "mailto:")):
                self.link_href = urljoin(self.base_url, href)
                self.link_text = []
        elif tag == "img":
            alt = (dict(attrs).get("alt") or "").strip()
            if alt:
                self.emit(f"[image: {alt}]")

    def handle_endtag(self, tag):
        if tag == "title":
            self.in_title = False
        if tag in SKIP_TAGS:
            if self.skip_depth:
                self.skip_depth -= 1
            return
        if self.skip_depth:
            return
        if tag == "a" and self.link_href is not None:
            text = re.sub(r"\s+", " ", "".join(self.link_text)).strip()
            href, self.link_href = self.link_href, None
            if text:
                self.emit(f"[{text}]({href})" if href.startswith("http") else text)
            return
        if tag == "pre":
            self.pre_depth = max(0, self.pre_depth - 1)
            self.emit("\n```\n")
        elif tag in MAIN_TAGS:
            self.main_depth = max(0, self.main_depth - 1)
            self.emit("\n\n")
        elif tag == "tr" and self.cell_index:
            self.emit(" |")
        elif re.fullmatch(r"h[1-6]", tag) or tag in BLOCK_TAGS or tag == "blockquote":
            self.emit("\n\n")

    def handle_data(self, data):
        if self.in_title:
            self.title += data
        if self.skip_depth or not data:
            return
        if self.pre_depth:
            self.emit(data)
        else:
            self.emit(re.sub(r"\s+", " ", data))


def tidy(text: str) -> str:
    pieces = text.split("```")
    for i in range(0, len(pieces), 2):
        lines = [re.sub(r"[ \t]{2,}", " ", line).strip() for line in pieces[i].split("\n")]
        pieces[i] = re.sub(r"\n{3,}", "\n\n", "\n".join(lines))
    for i in range(1, len(pieces), 2):
        pieces[i] = "\n" + pieces[i].strip("\n") + "\n"
    return "```".join(pieces).strip()


def html_to_text(html: str, base_url: str = "") -> tuple[str, str]:
    parser = TextExtractor(base_url)
    try:
        parser.feed(html)
        parser.close()
    except Exception:
        pass
    main_text = tidy("".join(parser.main_parts))
    full_text = tidy("".join(parser.parts))
    text = main_text if len(main_text) >= MAIN_CONTENT_MIN_CHARS else full_text
    return re.sub(r"\s+", " ", parser.title).strip(), text


def looks_like_html(content_type: str, body: str) -> bool:
    if "html" in content_type:
        return True
    head = body.lstrip()[:200].lower()
    return head.startswith("<!doctype html") or head.startswith("<html")


def download(url: str) -> dict:
    req = urllib.request.Request(url, headers={
        "User-Agent": USER_AGENT,
        "Accept": "text/html,application/xhtml+xml,application/json,text/plain;q=0.9,*/*;q=0.5",
    })
    try:
        with urllib.request.urlopen(req, timeout=FETCH_TIMEOUT) as resp:
            raw = resp.read(FETCH_MAX_BYTES + 1)
            final_url = resp.geturl()
            content_type = (resp.headers.get("Content-Type") or "").lower()
            charset = resp.headers.get_content_charset()
    except urllib.error.HTTPError as e:
        return {"error": f"Error: HTTP {e.code} {e.reason} for {url}"}
    except (urllib.error.URLError, socket.timeout, TimeoutError) as e:
        reason = getattr(e, "reason", e)
        return {"error": f"Error: could not fetch {url} ({reason})"}
    except Exception as e:
        return {"error": f"Error: could not fetch {url} ({e})"}

    truncated = len(raw) > FETCH_MAX_BYTES
    raw = raw[:FETCH_MAX_BYTES]
    media_type = content_type.split(";")[0].strip()
    is_text_type = not media_type or media_type.startswith(TEXT_TYPES) or "json" in media_type
    if not is_text_type or b"\0" in raw[:2048]:
        return {"error": f"Error: {url} is {media_type or 'binary data'}, not a web page or text. "
                         "fetch_url can only read HTML, JSON and plain text."}

    body = raw.decode(charset or "utf-8", errors="replace")
    if "json" in media_type:
        try:
            text, title = json.dumps(json.loads(body), indent=2, ensure_ascii=False), ""
        except json.JSONDecodeError:
            text, title = body, ""
    elif looks_like_html(media_type, body):
        title, text = html_to_text(body, final_url)
    else:
        text, title = body.strip(), ""
    if truncated:
        text += f"\n\n[download stopped at {FETCH_MAX_BYTES:,} bytes; the page is larger]"
    return {"url": final_url, "title": title, "text": text}


def get_page(url: str) -> dict:
    if url in PAGE_CACHE:
        return PAGE_CACHE[url]
    page = download(url)
    if "error" not in page:
        if len(PAGE_CACHE) >= CACHE_MAX_PAGES:
            PAGE_CACHE.pop(next(iter(PAGE_CACHE)))
        PAGE_CACHE[url] = page
    return page


def find_in_text(text: str, pattern: str) -> tuple[str, int]:
    try:
        rx = re.compile(pattern, re.IGNORECASE)
    except re.error:
        rx = re.compile(re.escape(pattern), re.IGNORECASE)
    lines = text.split("\n")
    hits = [i for i, line in enumerate(lines) if rx.search(line)][:FIND_MAX_MATCHES]
    ranges = []
    for i in hits:
        lo, hi = max(0, i - FIND_CONTEXT_LINES), min(len(lines) - 1, i + FIND_CONTEXT_LINES)
        if ranges and lo <= ranges[-1][1] + 1:
            ranges[-1][1] = hi
        else:
            ranges.append([lo, hi])
    hit_set = set(hits)
    blocks = ["\n".join(f"{j + 1:>5}{':' if j in hit_set else '-'} {lines[j]}" for j in range(lo, hi + 1))
              for lo, hi in ranges]
    return "\n---\n".join(blocks), len(hits)


def fetch_url(url: str, offset: int = 1, find: str | None = None) -> str:
    url = (url or "").strip()
    if not url.startswith(("http://", "https://")):
        return "Error: url must start with http:// or https://"
    page = get_page(url)
    if "error" in page:
        return page["error"]
    text = page["text"]
    header = f"[{page['title']} — {page['url']}]" if page["title"] else f"[{page['url']}]"
    if not text:
        return header + "\n(the page has no readable text; it may need JavaScript to render)"

    if find:
        found, count = find_in_text(text, find)
        if not count:
            return header + f"\nNo lines matching '{find}' on this page ({len(text):,} characters)."
        more = " (showing the first matches)" if count >= FIND_MAX_MATCHES else ""
        return (header + f"\n[{count} matching lines{more}; numbers are line numbers in the page text]\n"
                + found + "\n[Use fetch_url without find to read the page in order.]")

    total = len(text)
    start = max(1, int(offset or 1))
    if start > total:
        return header + f"\nError: offset {start} is past the end of the page ({total:,} characters)."
    end = min(total, start - 1 + FETCH_CHUNK_CHARS)
    if end < total:
        newline = text.rfind("\n", start - 1, end)
        if newline > start - 1 + FETCH_CHUNK_CHARS // 2:
            end = newline + 1
    chunk = text[start - 1:end]
    out = header + f"\n[characters {start:,}-{end:,} of {total:,}]\n" + chunk
    if end < total:
        out += (f"\n[{total - end:,} more characters. Call fetch_url with offset={end + 1} to continue, "
                "or use find to jump to a topic.]")
    return out
