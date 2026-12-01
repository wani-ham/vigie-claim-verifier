"""Denials for endorsement and impersonation claims.

Two sources: warnings an outlet or person published on their own site (hand-curated, tier 1),
and fact-checks found by searching "{name} arnaque / deepfake / scam" (through the matcher).
Searching a person's verified accounts needs web retrieval, which is not enabled yet.
"""

import os
import tomllib
from dataclasses import dataclass, field
from importlib.resources import files
from pathlib import Path

from rapidfuzz import fuzz
from vigie_claims_extract.models import Claim

from .lists import plain_name

ALIAS_RATIO = 90
DENIAL_WORDS = {"fr": ["arnaque", "deepfake"], "en": ["scam", "deepfake"]}


@dataclass
class OutletWarning:
    name: str
    url: str
    statement: str
    published: str | None = None
    aliases: list[str] = field(default_factory=list)


def load_warnings(path: str | Path | None = None) -> list[OutletWarning]:
    path = path or os.environ.get("VERIFIER_OUTLET_WARNINGS")
    raw = (Path(path).read_bytes() if path
           else files("vigie_claim_verifier.sources").joinpath("outlet_warnings.toml").read_bytes())
    return [OutletWarning(**w) for w in tomllib.loads(raw.decode("utf-8")).get("warning", [])]


def subjects(claim: Claim) -> list[str]:
    """Who the claim says endorses something, or whose brand it uses."""
    return [e.name for e in claim.entities if e.type in ("person", "organization")]


def matching_warnings(claim: Claim, warnings: list[OutletWarning]) -> list[OutletWarning]:
    found = []
    for name in subjects(claim):
        needle = plain_name(name)
        for w in warnings:
            if any(fuzz.ratio(needle, plain_name(a)) >= ALIAS_RATIO for a in [w.name, *w.aliases]):
                found.append(w)
    return list({w.url: w for w in found}.values())


def denial_queries(claim: Claim) -> list[tuple[str, str]]:
    """(query, language) pairs for the fact-check search."""
    queries = []
    for name in subjects(claim):
        for language, words in DENIAL_WORDS.items():
            queries += [(f"{name} {word}", language) for word in words]
    return list(dict.fromkeys(queries))
