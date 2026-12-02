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
from functools import lru_cache
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Literal

import httpx
import tldextract
from rapidfuzz import fuzz, process

from ..errors import VerifierError
from ..net import get
from ..tiers import host_of

AMF_DATASET_API = ("https://www.data.gouv.fr/api/1/datasets/"
                   "listes-noires-des-entites-non-autorisees-a-proposer-des-produits-ou-services-financiers-en-france/")
AMF_PAGE = "https://www.amf-france.org/fr/espace-epargnants/proteger-son-epargne/listes-noires-et-mises-en-garde"
ISCAN_PAGE = "https://www.iosco.org/i-scan/"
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
# Regulator lists cite them too (app store pages, LINE and Telegram groups), so they are
# never matched as a whole domain.
PLATFORM_DOMAINS = {
    "youtube.com", "youtu.be", "google.com", "facebook.com", "instagram.com", "tiktok.com",
    "x.com", "twitter.com", "t.me", "telegram.me", "telegram.org", "wa.me", "whatsapp.com",
    "linktr.ee", "bit.ly", "apple.com", "line.me", "linkedin.com", "discord.gg", "discord.com",
    "medium.com", "github.com", "reddit.com", "pinterest.com", "snapchat.com", "threads.net",
    "vk.com",
}
HOME_MIN_ROWS = 3
HOME_MIN_SHARE = 0.2


@lru_cache(maxsize=200_000)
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


ISCAN_URL_COLUMNS = ("url", "other_urls", "domain_name", "fqdn")
ISCAN_NAME_COLUMNS = ("commercial_name", "other_commercial_names", "corporate_names")


def regulator_homes(rows: list[dict]) -> set[str]:
    """The regulators' own domains: those that hold a fair share of a regulator's warning pages.

    Some rows put the regulator's own page in the entity's url column (the Danish FSA does),
    and impersonation warnings list the real regulator's site, so these must never be
    treated as blacklisted. A regulator that links straight to scam sites spreads its rows
    over many domains, so none of them reaches the share.
    """
    pages: dict[str, dict[str, int]] = {}
    for row in rows:
        domain = registrable(host_of(row.get("nca_url") or ""))
        if domain:
            counts = pages.setdefault(row.get("nca_id") or row.get("nca_name") or "", {})
            counts[domain] = counts.get(domain, 0) + 1
    homes = set()
    for counts in pages.values():
        total = sum(counts.values())
        homes |= {d for d, n in counts.items() if n >= HOME_MIN_ROWS and n / total >= HOME_MIN_SHARE}
    return homes


def parse_iscan_csv(text: str) -> tuple[list[ListEntry], set[str]]:
    """An IOSCO I-SCAN export, as entries and the regulators' own domains.

    Each row is one regulator's warning about one entity. The nca_* columns describe the
    regulator, not the entity, so they become the evidence source (nca_url is the
    regulator's own warning page).
    """
    rows = list(csv.DictReader(io.StringIO(text.lstrip("\ufeff"))))
    entries = []
    for row in rows:
        regulator = row.get("nca_name") or "IOSCO I-SCAN"
        if row.get("nca_jurisdiction"):
            regulator = f"{regulator} ({row['nca_jurisdiction']})"
        common = (regulator, row.get("nca_url") or ISCAN_PAGE,
                  row.get("categories_detailed") or None, row.get("nca_registration_date") or None)
        for col in ISCAN_URL_COLUMNS:
            for cell in re.split(r"[\s,;|]+", row.get(col) or ""):
                if cell.strip():
                    entries += [e for e in _entries_from_cell(cell, *common) if e.kind != "name"]
        for cell in re.split(r"[,;]\s*", row.get("email") or ""):
            if EMAIL_RE.fullmatch(cell.strip()):
                entries += _entries_from_cell(cell, *common)
        for col in ISCAN_NAME_COLUMNS:
            if (row.get(col) or "").strip():
                entries += _entries_from_cell(row[col], *common)
    return entries, regulator_homes(rows)


def parse_generic_csv(text: str, regulator: str, list_url: str) -> list[ListEntry]:
    """A regulator CSV of unknown layout (I-SCAN). Columns are found by their header words."""
    sample = text[:4096]
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
    except csv.Error:
        dialect = csv.excel
    reader = csv.DictReader(io.StringIO(text.lstrip("﻿")), dialect=dialect)
    headers = [h for h in (reader.fieldnames or []) if h]
    # Columns about the regulator itself (its name, its page) are never entries.
    headers = [h for h in headers if not re.match(r"(nca|regulator|authority)", h.lower())]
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
    def __init__(self, entries: list[ListEntry], sources: list[str] | None = None,
                 protected: set[str] | None = None):
        self.entries = entries
        self.sources = sources or []
        # Regulators' own domains: never matched, whatever a list row says.
        self.protected = (protected or set()) | {"amf-france.org", "iosco.org"}
        self._by_domain: dict[str, list[ListEntry]] = {}
        self._emails: dict[str, list[ListEntry]] = {}
        self._names: dict[str, list[ListEntry]] = {}
        self._labels: dict[str, list[ListEntry]] = {}
        for e in entries:
            if e.kind in ("domain", "url") and e.host:
                key = registrable(e.host)
                if key and key not in PLATFORM_DOMAINS and key not in self.protected:
                    self._by_domain.setdefault(key, []).append(e)
            elif e.kind == "email" and e.host:
                self._emails.setdefault(e.host, []).append(e)
            for name in e.names:
                self._names.setdefault(plain_name(name), []).append(e)
        for key, listed in self._by_domain.items():
            self._labels.setdefault(plain_name(key.split(".")[0]), []).extend(listed)
        self._name_keys = list(self._names)

    def __len__(self) -> int:
        return len(self.entries)

    @classmethod
    def load(cls, folder: str | Path) -> "RegulatorLists":
        folder = Path(folder)
        entries, sources, protected = [], [], set()
        amf = folder / "amf.csv"
        if amf.exists():
            entries += parse_amf_csv(amf.read_text(encoding="utf-8-sig"))
            sources.append("AMF")
        for path in sorted(folder.glob("iscan*.csv")):
            text = path.read_text(encoding="utf-8-sig")
            header = text.split("\n", 1)[0]
            if "nca_name" in header:
                found, homes = parse_iscan_csv(text)
                entries += found
                protected |= homes
            else:
                entries += parse_generic_csv(text, "IOSCO I-SCAN", ISCAN_PAGE)
            sources.append(f"I-SCAN ({path.name})")
        return cls(entries, sources, protected)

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
        hits = process.extract(needle, self._name_keys, scorer=fuzz.ratio,
                               score_cutoff=NAME_RATIO, limit=None)
        matches = [ListMatch(e, name, "name") for key, _, _ in hits for e in self._names[key]]
        matches += [ListMatch(e, name, "name") for e in self._labels.get(needle, [])]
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
