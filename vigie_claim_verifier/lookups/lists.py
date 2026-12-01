"""Regulator warning lists: the AMF blacklists (open data) and IOSCO I-SCAN (CSV you download).

Matching is strict on purpose, because a match can settle a claim alone (tier 1):
- a domain entry matches the same registrable domain (investpro.com, www.investpro.com,
  app.investpro.com);
- a URL entry with a path matches only that host and path; the host alone is a signal;
- an email entry matches only the same address (the AMF lists scam addresses on gmail.com,
  protonmail.com and other shared providers, so their domains prove nothing);
- a name matched without a domain is a signal for the reviewer, never a label.
"""

import csv
import io
import json
import re
import unicodedata
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Literal

import httpx
import tldextract
from rapidfuzz import fuzz

from ..errors import VerifierError
from ..net import get

AMF_DATASET_API = ("https://www.data.gouv.fr/api/1/datasets/"
                   "listes-noires-des-entites-non-autorisees-a-proposer-des-produits-ou-services-financiers-en-france/")
AMF_PAGE = "https://www.amf-france.org/fr/espace-epargnants/proteger-son-epargne/listes-noires-et-mises-en-garde"
NAME_RATIO = 92
MIN_NAME_LEN = 6  # "Plan B" is too common to trust as a name

# The bundled public-suffix snapshot: no download at run time. Private suffixes on, so
# foo.blogspot.com and foo.wixsite.com stay separate sites.
_extract = tldextract.TLDExtract(suffix_list_urls=(), include_psl_private_domains=True)

DOMAIN_RE = re.compile(
    r"(?<![@\w.-])(?:https?://)?((?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z]{2,24})(/[^\s\"'<>)]*)?",
    re.IGNORECASE,
)
EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")

# Domains a video names or links to that say nothing about the advertiser.
PLATFORM_DOMAINS = {
    "youtube.com", "youtu.be", "google.com", "facebook.com", "instagram.com", "tiktok.com",
    "x.com", "twitter.com", "t.me", "wa.me", "whatsapp.com", "linktr.ee", "bit.ly",
}


def registrable(host: str) -> str | None:
    """investpro.com from app.investpro.com, or None when the suffix is unknown."""
    parts = _extract(host.lower())
    if not parts.suffix or not parts.domain:
        return None
    return f"{parts.domain}.{parts.suffix}"


def find_domains(text: str) -> list[tuple[str, str]]:
    """Domains (and paths) written in a text, as (host, path). Unknown suffixes are skipped."""
    found = []
    for match in DOMAIN_RE.finditer(text or ""):
        written = match.group(0).lower()
        host = match.group(1).lower().removeprefix("www.")
        key = registrable(host)
        if not key or key in PLATFORM_DOMAINS:
            continue
        # "M.Dupont" is a name, though .dupont is a real TLD: a one-letter label needs a
        # scheme or "www." before it to count as a domain.
        if len(key.split(".")[0]) < 2 and not written.startswith(("http", "www.")):
            continue
        found.append((host, (match.group(2) or "").rstrip(".,;:!?")))
    return list(dict.fromkeys(found))


def plain_name(text: str) -> str:
    text = unicodedata.normalize("NFKD", text.casefold())
    text = "".join(c for c in text if not unicodedata.combining(c))
    return re.sub(r"[^a-z0-9]+", "", text)


@dataclass
class ListEntry:
    raw: str
    kind: Literal["domain", "url", "email", "name"]
    regulator: str
    list_url: str
    category: str | None = None
    listed: str | None = None
    host: str | None = None
    path: str = ""
    names: list[str] = field(default_factory=list)


@dataclass
class ListMatch:
    entry: ListEntry
    found: str
    strength: Literal["exact", "host_only", "name"]


def _entries_from_cell(raw: str, regulator: str, list_url: str, category: str | None,
                       listed: str | None) -> list[ListEntry]:
    """One list cell can hold an email, URLs, a name, or "www.site.biz (Name)"."""
    raw = raw.strip()
    common = dict(raw=raw, regulator=regulator, list_url=list_url, category=category, listed=listed)
    if EMAIL_RE.fullmatch(raw):
        return [ListEntry(kind="email", host=raw.lower(), **common)]
    entries = []
    for host, path in find_domains(raw):
        path = path.rstrip("/?")
        entries.append(ListEntry(kind="url" if path else "domain", host=host, path=path, **common))
    rest = DOMAIN_RE.sub(" ", raw)
    names = [n.strip(" ()-/,") for n in re.split(r"[()/]", rest)]
    names = [n for n in names if len(plain_name(n)) >= MIN_NAME_LEN]
    if names:
        entries.append(ListEntry(kind="name", names=names, **common))
    return entries


def parse_amf_csv(text: str) -> list[ListEntry]:
    """The AMF open-data export: "nom";"categorie";"date_inscription"."""
    entries = []
    for row in csv.DictReader(io.StringIO(text.lstrip("﻿")), delimiter=";"):
        if row.get("nom"):
            entries += _entries_from_cell(row["nom"], "AMF", AMF_PAGE,
                                          row.get("categorie"), row.get("date_inscription"))
    return entries


def parse_generic_csv(text: str, regulator: str, list_url: str) -> list[ListEntry]:
    """A regulator CSV of unknown layout (I-SCAN). Columns are found by their header words."""
    sample = text[:4096]
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
    except csv.Error:
        dialect = csv.excel
    reader = csv.DictReader(io.StringIO(text.lstrip("﻿")), dialect=dialect)
    headers = [h for h in (reader.fieldnames or []) if h]
    lower = {h: h.lower() for h in headers}
    url_cols = [h for h in headers if re.search(r"url|web|site|domain", lower[h])]
    name_cols = [h for h in headers if re.search(r"name|entity|firm|company|nom", lower[h])
                 and h not in url_cols]
    date_cols = [h for h in headers if "date" in lower[h]]
    cat_cols = [h for h in headers if re.search(r"categor|type", lower[h])]
    if not (url_cols or name_cols):
        raise VerifierError("list_unreadable", f"{regulator}: no URL or name column in {headers}")
    entries = []
    for row in reader:
        listed = row.get(date_cols[0]) if date_cols else None
        category = row.get(cat_cols[0]) if cat_cols else None
        for col in url_cols + name_cols:
            value = row.get(col) or ""
            cells = re.split(r"[\s,;|]+", value) if col in url_cols else [value]
            for cell in cells:
                if cell.strip():
                    entries += _entries_from_cell(cell, regulator, list_url, category, listed)
    return entries


class RegulatorLists:
    def __init__(self, entries: list[ListEntry], sources: list[str] | None = None):
        self.entries = entries
        self.sources = sources or []
        self._by_domain: dict[str, list[ListEntry]] = {}
        self._emails: dict[str, list[ListEntry]] = {}
        self._names: list[tuple[str, ListEntry]] = []
        for e in entries:
            if e.kind in ("domain", "url") and e.host:
                key = registrable(e.host)
                if key and key not in PLATFORM_DOMAINS:
                    self._by_domain.setdefault(key, []).append(e)
            elif e.kind == "email" and e.host:
                self._emails.setdefault(e.host, []).append(e)
            for name in e.names:
                self._names.append((plain_name(name), e))

    def __len__(self) -> int:
        return len(self.entries)

    @classmethod
    def load(cls, folder: str | Path) -> "RegulatorLists":
        folder = Path(folder)
        entries, sources = [], []
        amf = folder / "amf.csv"
        if amf.exists():
            entries += parse_amf_csv(amf.read_text(encoding="utf-8-sig"))
            sources.append("AMF")
        for path in sorted(folder.glob("iscan*.csv")):
            entries += parse_generic_csv(path.read_text(encoding="utf-8-sig"), "IOSCO I-SCAN",
                                         "https://www.iosco.org/i-scan/")
            sources.append(f"I-SCAN ({path.name})")
        return cls(entries, sources)

    def blacklisted_domains(self) -> set[str]:
        return set(self._by_domain)

    def match_url(self, host: str, path: str = "") -> list[ListMatch]:
        key = registrable(host)
        matches = []
        for e in self._by_domain.get(key or "", []):
            if e.kind == "domain":
                matches.append(ListMatch(e, host + path, "exact"))
            elif e.host == host and path.rstrip("/?").startswith(e.path):
                matches.append(ListMatch(e, host + path, "exact"))
            else:
                matches.append(ListMatch(e, host + path, "host_only"))
        return matches

    def match_email(self, address: str) -> list[ListMatch]:
        return [ListMatch(e, address, "exact") for e in self._emails.get(address.lower(), [])]

    def match_name(self, name: str) -> list[ListMatch]:
        """Name-only matches: a list name, or the main label of a listed domain."""
        needle = plain_name(name)
        if len(needle) < MIN_NAME_LEN:
            return []
        matches = [ListMatch(e, name, "name") for listed, e in self._names
                   if fuzz.ratio(needle, listed) >= NAME_RATIO]
        for key, entries in self._by_domain.items():
            if plain_name(key.split(".")[0]) == needle:
                matches += [ListMatch(e, name, "name") for e in entries]
        return matches


def update_amf(client: httpx.Client, folder: str | Path) -> str:
    """Download today's AMF blacklist export into folder/amf.csv. Returns a summary line."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    meta = get(client, AMF_DATASET_API, "data.gouv.fr AMF dataset").json()
    resources = [r for r in meta.get("resources", []) if (r.get("format") or "").lower() == "csv"]
    if not resources:
        raise VerifierError("list_missing", "data.gouv.fr lists no CSV for the AMF blacklists")
    url = resources[0]["url"]
    text = get(client, url, "AMF blacklist CSV").content.decode("utf-8-sig")
    entries = parse_amf_csv(text)
    if not entries:
        raise VerifierError("list_empty", "the AMF blacklist CSV had no entries; kept the old file")
    (folder / "amf.csv").write_text(text, encoding="utf-8")
    (folder / "amf.meta.json").write_text(json.dumps(
        {"source": url, "dataset": AMF_DATASET_API, "downloaded": date.today().isoformat(),
         "entries": len(entries)}, indent=2) + "\n", encoding="utf-8")
    return f"AMF: {len(entries)} entries from {url}"
