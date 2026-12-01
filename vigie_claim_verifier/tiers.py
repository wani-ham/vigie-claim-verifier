"""Source tiers by domain (design note, Part 3, level 1)."""

import os
import tomllib
from dataclasses import dataclass, field
from importlib.resources import files
from pathlib import Path
from urllib.parse import urlsplit


def host_of(url_or_domain: str) -> str:
    """Lowercase host without "www.", from a URL or a bare domain."""
    text = url_or_domain.strip().lower()
    if "://" not in text:
        text = "//" + text
    host = urlsplit(text).hostname or ""
    return host.removeprefix("www.")


def _matches(host: str, domains: set[str]) -> bool:
    return any(host == d or host.endswith("." + d) for d in domains)


@dataclass
class TierList:
    tier1: set[str]
    tier2: set[str]
    excluded: set[str] = field(default_factory=set)

    @classmethod
    def load(cls, path: str | Path | None = None) -> "TierList":
        path = path or os.environ.get("VERIFIER_TIERS")
        raw = (Path(path).read_bytes() if path
               else files("vigie_claim_verifier.sources").joinpath("tiers.toml").read_bytes())
        data = tomllib.loads(raw.decode("utf-8"))
        return cls(
            tier1={host_of(d) for d in data.get("tier1", [])},
            tier2={host_of(d) for d in data.get("tier2", [])},
            excluded={host_of(d) for d in data.get("excluded", [])},
        )

    def with_excluded(self, domains) -> "TierList":
        """A copy that also excludes these domains (the video's own, blacklisted ones)."""
        return TierList(self.tier1, self.tier2, self.excluded | {host_of(d) for d in domains if d})

    def tier_of(self, url: str | None) -> int:
        host = host_of(url or "")
        if not host:
            return 3
        if _matches(host, self.excluded):
            return 4
        if _matches(host, self.tier1):
            return 1
        if _matches(host, self.tier2):
            return 2
        return 3
