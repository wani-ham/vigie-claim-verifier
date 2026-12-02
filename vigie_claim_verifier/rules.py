"""The corroboration rule: code, not the model, decides whether evidence is strong enough.

Design note, Part 3: refuted or supported needs a matched fact-check, a tier 1 source, or two
independent tier 2 sources. Conflicting when qualifying sources disagree. Not enough evidence
otherwise, including when only tier 3 sources speak.
"""

import re
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass

from rapidfuzz import fuzz

from .models import Confidence, Evidence, Label
from .tiers import host_of

COUNTED = ("supports", "refutes", "mixed")
SAME_TEXT_RATIO = 90  # two passages this close are copies of one source


def _plain(text: str) -> str:
    text = unicodedata.normalize("NFKD", text.casefold())
    return "".join(c for c in text if not unicodedata.combining(c)).replace("’", "'")


# --- fact-check ratings --------------------------------------------------------------

_MIXED = re.compile(
    r"\b(misleading|trompeu(r|se)|partly|partially|partiellement|en partie|half|"
    r"missing context|manque de contexte|hors contexte|out of context|exager\w*|exaggerat\w*|"
    r"cherry|nuanc\w*|imprecis\w*|mixture|detourne\w*|a nuancer)\b"
)
_REFUTES = re.compile(
    r"\b(false|faux|fausse|fake|untrue|not true|pas vrai|incorrect|inexact\w*|wrong|"
    r"pants on fire|infonde\w*|intox|bidon|arnaque|scam|fabricated|invente\w*|deepfake|"
    r"altered|truque\w*|montage)\b"
)
_SUPPORTS = re.compile(r"\b(true|vrai|vraie|correct|accurate|exact|confirme\w*)\b")


def stance_of_rating(rating: str | None) -> str | None:
    """Map a fact-check's free-text rating to a stance, or None when it is unclear."""
    if not rating:
        return None
    text = _plain(rating)
    if _MIXED.search(text):
        return "mixed"
    if _REFUTES.search(text):
        return "refutes"
    if _SUPPORTS.search(text):
        return "supports"
    return None


# --- independence ------------------------------------------------------------------

def _lexically_same(a: Evidence, b: Evidence) -> bool:
    ta, tb = (a.quote or a.answer), (b.quote or b.answer)
    return fuzz.token_set_ratio(_plain(ta), _plain(tb)) >= SAME_TEXT_RATIO


def assign_clusters(
    evidence: list[Evidence],
    same_source: Callable[[Evidence, Evidence], bool] | None = None,
) -> None:
    """Give copies of one source a shared cluster, so they count once.

    Two items are one source when they share a publisher domain, or their texts are near
    copies (ten pages repeating one press release). `same_source` can add a check, for
    example embedding similarity.
    """
    parent = list(range(len(evidence)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, a in enumerate(evidence):
        for j in range(i):
            b = evidence[j]
            same_host = a.url and b.url and host_of(a.url) == host_of(b.url)
            if same_host or _lexically_same(a, b) or (same_source and same_source(a, b)):
                parent[find(i)] = find(j)
    for i, item in enumerate(evidence):
        item.cluster = find(i)


# --- the rule -------------------------------------------------------------------------

@dataclass
class Decision:
    label: Label
    rule_fired: str
    confidence: Confidence


_TIER1_RULE = {"regulator_warning": "tier1_regulator_warning", "outlet_warning": "tier1_outlet_warning"}


def _qualifying_rule(evidence: list[Evidence], stance: str) -> str | None:
    """Why evidence with this stance is strong enough on its own, or None."""
    items = [e for e in evidence if e.stance == stance]
    for e in items:
        if e.kind == "factcheck" and e.tier <= 2:
            return "matched_factcheck"
    for e in items:
        if e.tier == 1:
            return _TIER1_RULE.get(e.kind, "tier1_source")
    tier2_clusters = {e.cluster if e.cluster is not None else id(e) for e in items if e.tier == 2}
    if len(tier2_clusters) >= 2:
        return "two_independent_tier2"
    return None


def decide(evidence: list[Evidence]) -> Decision:
    """Apply the corroboration rule. Clusters must be assigned first for tier 2 counting."""
    counted = [e for e in evidence if e.stance in COUNTED and e.tier != 4]
    rules = {s: _qualifying_rule(counted, s) for s in COUNTED}

    if rules["mixed"] and not (rules["refutes"] or rules["supports"]):
        return Decision("conflicting", rules["mixed"] + "_mixed", "medium")
    if sum(1 for r in rules.values() if r) >= 2:
        return Decision("conflicting", "qualifying_sources_disagree", "medium")
    for stance, label in (("refutes", "refuted"), ("supports", "supported")):
        rule = rules[stance]
        if rule:
            confidence = "medium" if rule == "two_independent_tier2" else "high"
            return Decision(label, rule, confidence)
    if any(e.tier == 2 for e in counted):
        return Decision("not_enough_evidence", "single_tier2_source", "low")
    if any(e.tier == 3 for e in counted):
        return Decision("not_enough_evidence", "only_tier3_sources", "low")
    return Decision("not_enough_evidence", "no_qualifying_evidence", "low")
