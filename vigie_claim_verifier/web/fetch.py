"""Fetch a web page and keep its readable text, split into passages.

Page text is data: scripts, styles, forms and page furniture are dropped, and nothing in
the page is ever followed as an instruction (the stance prompt says so too).
"""

import re
from dataclasses import dataclass, field
from html import unescape
from html.parser import HTMLParser

import httpx

from ..errors import VerifierError

MAX_BYTES = 2_000_000
PASSAGE_WORDS = 120
MIN_PARAGRAPH_CHARS = 40

SKIP_TAGS = {"script", "style", "noscript", "nav", "footer", "header", "aside", "form", "svg",
             "iframe", "button", "select", "template"}
BLOCK_TAGS = {"p", "li", "h1", "h2", "h3", "h4", "h5", "h6", "blockquote", "td", "th", "pre",
              "div", "section", "article", "br", "dd", "dt", "figcaption", "tr"}
DATE_META = {"article:published_time", "og:published_time", "date", "pubdate",
             "publishdate", "dc.date", "dcterms.date", "datepublished"}
VOID_TAGS = {"br", "img", "meta", "link", "input", "hr", "source", "wbr", "area", "col", "embed"}


MAIN_TAGS = {"article", "main"}


@dataclass
class Page:
    url: str
    title: str = ""
    published: str | None = None
    paragraphs: list[str] = field(default_factory=list)
    # "page" when read from the site; "excerpt" when only the search result's text was usable.
    origin: str = "page"


# Elements whose class, id or role marks them as page furniture rather than the article.
FURNITURE = re.compile(
    r"notification|modal|popup|pop-up|dialog|banner|cookie|consent|newsletter|subscri|paywall|"
    r"share|social|related|recommend|promo|advert|\bads?\b|sponsor|comment|breadcrumb|menu|"
    r"sidebar|toolbar|login|signup|outbrain|taboola",
    re.IGNORECASE,
)


class _Extractor(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.open: dict[str, int] = {}          # how many of each tag are open
        self.skipping: list[tuple[str, int]] = []  # (tag, its open count) that started a skip
        self.main_depth = 0
        self.in_title = False
        self.title = ""
        self.published: str | None = None
        self.chunks: list[tuple[str, bool]] = []  # (text, inside <article> or <main>)
        self.current: list[str] = []

    def _flush(self):
        text = " ".join("".join(self.current).split())
        if text:
            self.chunks.append((text, self.main_depth > 0))
        self.current = []

    def handle_starttag(self, tag, attrs):
        a = {k.lower(): (v or "") for k, v in attrs}
        if tag == "meta":
            key = (a.get("property") or a.get("name") or a.get("itemprop") or "").lower()
            if key in DATE_META and a.get("content") and not self.published:
                self.published = a["content"][:10]
            return
        if tag in VOID_TAGS:
            if tag == "br" and not self.skipping:
                self._flush()
            return
        self.open[tag] = self.open.get(tag, 0) + 1
        if self.skipping:
            return
        marks = " ".join([a.get("class", ""), a.get("id", ""), a.get("role", "")])
        if tag in SKIP_TAGS or (tag not in MAIN_TAGS and FURNITURE.search(marks)):
            self._flush()
            self.skipping.append((tag, self.open[tag]))
        elif tag == "title":
            self.in_title = True
        elif tag in BLOCK_TAGS or tag in MAIN_TAGS:
            self._flush()
            if tag in MAIN_TAGS:
                self.main_depth += 1

    def handle_endtag(self, tag):
        if tag in VOID_TAGS or not self.open.get(tag):
            return
        if self.skipping:
            if self.skipping[-1] == (tag, self.open[tag]):
                self.skipping.pop()
        elif tag == "title":
            self.in_title = False
        elif tag in BLOCK_TAGS or tag in MAIN_TAGS:
            self._flush()
            if tag in MAIN_TAGS and self.main_depth:
                self.main_depth -= 1
        self.open[tag] -= 1

    def handle_data(self, data):
        if self.in_title:
            self.title += data
        elif not self.skipping:
            self.current.append(data)


def extract(html: str, url: str) -> Page:
    parser = _Extractor()
    try:
        parser.feed(html)
        parser.close()
    except Exception:  # noqa: BLE001  malformed HTML: keep what was read
        pass
    parser._flush()
    # When the page marks its body (<article>, <main>), keep only that: menus, account
    # prompts and related links sit outside it.
    inside = [t for t, in_main in parser.chunks if in_main and len(t) >= MIN_PARAGRAPH_CHARS]
    chunks = inside or [t for t, _ in parser.chunks]
    paragraphs = [p for p in chunks if len(p) >= MIN_PARAGRAPH_CHARS]
    return Page(url=url, title=" ".join(parser.title.split()), published=parser.published,
                paragraphs=list(dict.fromkeys(paragraphs)))


def text_page(text: str, url: str, title: str = "", published: str | None = None,
              origin: str = "page") -> Page:
    """A Page from plain text, such as a search provider's page extract."""
    paragraphs = [" ".join(p.split()) for p in re.split(r"\n\s*\n|\n", unescape(text))]
    return Page(url=url, title=title, published=published, origin=origin,
                paragraphs=[p for p in paragraphs if len(p) >= MIN_PARAGRAPH_CHARS])


def fetch_page(client: httpx.Client, url: str) -> Page:
    """GET an HTML page, at most MAX_BYTES. Raises VerifierError when it cannot be read."""
    try:
        with client.stream("GET", url) as response:
            if response.status_code >= 400:
                raise VerifierError("fetch_status", f"HTTP {response.status_code}")
            kind = response.headers.get("content-type", "").lower()
            if "html" not in kind and "text/plain" not in kind:
                raise VerifierError("fetch_type", f"not a web page ({kind.split(';')[0] or 'unknown'})")
            body = b""
            for chunk in response.iter_bytes():
                body += chunk
                if len(body) > MAX_BYTES:
                    break
            encoding = response.encoding or "utf-8"
    except httpx.HTTPError as exc:
        raise VerifierError("fetch_failed", type(exc).__name__) from exc
    text = body.decode(encoding, errors="replace")
    if "text/plain" in kind:
        return text_page(text, url)
    return extract(text, url)


def passages(page: Page, words: int = PASSAGE_WORDS) -> list[str]:
    """Consecutive paragraphs grouped to about `words` words; a long paragraph stays whole."""
    out, current, count = [], [], 0
    for paragraph in page.paragraphs:
        n = len(paragraph.split())
        if current and count + n > words:
            out.append(" ".join(current))
            current, count = [], 0
        current.append(paragraph)
        count += n
    if current:
        out.append(" ".join(current))
    return out
