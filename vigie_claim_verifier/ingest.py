"""Fill the fact-check index from the RSS feeds of French fact-checkers."""

import html
import os
import re
import tomllib
import xml.etree.ElementTree as ET
from email.utils import parsedate_to_datetime
from importlib.resources import files
from pathlib import Path

import httpx

from .embed import Embedder
from .errors import VerifierError
from .net import get
from .index import FactCheckIndex, FactCheckItem

ATOM = "{http://www.w3.org/2005/Atom}"


def load_feeds(path: str | Path | None = None) -> list[dict]:
    path = path or os.environ.get("VERIFIER_FEEDS")
    raw = (Path(path).read_bytes() if path
           else files("vigie_claim_verifier.sources").joinpath("factcheckers.toml").read_bytes())
    return tomllib.loads(raw.decode("utf-8")).get("feed", [])


def clean_text(text: str | None) -> str:
    """Feed descriptions are HTML: keep the words only."""
    text = re.sub(r"<[^>]+>", " ", text or "")
    return " ".join(html.unescape(text).split())


def _iso_date(value: str | None) -> str | None:
    if not value:
        return None
    try:
        return parsedate_to_datetime(value).date().isoformat()  # RSS: RFC 822
    except (TypeError, ValueError):
        return value.strip()[:10] or None  # Atom: already ISO 8601


def parse_feed(xml_bytes: bytes, publisher: str, language: str | None) -> list[FactCheckItem]:
    """RSS 2.0 items or Atom entries, as index items. Items without a link are skipped."""
    try:
        root = ET.fromstring(xml_bytes)
    except ET.ParseError as exc:
        raise VerifierError("feed_invalid", f"{publisher}: not valid XML") from exc
    items = []
    for node in root.iter("item"):
        link = (node.findtext("link") or "").strip()
        if link:
            items.append(FactCheckItem(
                url=link, title=clean_text(node.findtext("title")),
                summary=clean_text(node.findtext("description")),
                published=_iso_date(node.findtext("pubDate")),
                publisher=publisher, language=language, origin="rss",
            ))
    for node in root.iter(f"{ATOM}entry"):
        link_node = node.find(f"{ATOM}link")
        link = (link_node.get("href") if link_node is not None else "") or ""
        if link:
            items.append(FactCheckItem(
                url=link.strip(), title=clean_text(node.findtext(f"{ATOM}title")),
                summary=clean_text(node.findtext(f"{ATOM}summary")),
                published=_iso_date(node.findtext(f"{ATOM}updated")),
                publisher=publisher, language=language, origin="rss",
            ))
    return items


def ingest_feeds(
    index: FactCheckIndex, embedder: Embedder, client: httpx.Client, feeds: list[dict]
) -> tuple[int, list[str]]:
    """Read every feed into the index. Returns items written and per-feed errors."""
    written, errors = 0, []
    for feed in feeds:
        publisher = feed.get("publisher") or feed["url"]
        try:
            response = get(client, feed["url"], publisher)
            items = parse_feed(response.content, publisher, feed.get("language"))
        except VerifierError as exc:
            errors.append(str(exc))
            continue
        written += index.add(items, embedder)
    return written, errors
