"""Data shapes of the verification output: evidence, one verdict per claim, one set per video."""

from typing import Literal

from pydantic import BaseModel, Field
from vigie_claims_extract.models import SourceRef

Label = Literal["supported", "refuted", "not_enough_evidence", "conflicting"]

# How a piece of evidence bears on the claim. "mixed" is a fact-check rated misleading or
# partly true; "signal" is context for the reviewer (domain age, a name-only list match)
# that never counts toward a label.
Stance = Literal["supports", "refutes", "mixed", "irrelevant", "signal"]

EvidenceKind = Literal["factcheck", "regulator_warning", "outlet_warning", "domain_signal", "web"]

# 1 primary, 2 fact-check or established news, 3 unknown, 4 excluded (see tiers.py).
Tier = Literal[1, 2, 3, 4]

Route = Literal["matching", "lookup", "web", "none"]
Confidence = Literal["high", "medium", "low"]


class Evidence(BaseModel):
    kind: EvidenceKind
    question: str = Field(description="The question this evidence answers")
    answer: str
    quote: str | None = Field(None, description="Exact text from the source the answer rests on")
    url: str | None = None
    publisher: str | None = None
    published: str | None = None
    tier: Tier = 3
    stance: Stance
    rating: str | None = Field(None, description="A fact-check's own rating, verbatim")
    # Set by rules.assign_clusters: copies of one source share a cluster.
    cluster: int | None = None


class Verdict(BaseModel):
    claim_id: str
    claim_uid: str = ""
    claim_text_en: str
    route: Route = Field(description="The route that settled the label, or none")
    steps_run: list[str] = Field(default_factory=list)
    suggested_label: Label
    rule_fired: str
    confidence: Confidence
    evidence: list[Evidence] = Field(default_factory=list)
    model: str | None = None
    prompt_version: str | None = None
    notes: list[str] = Field(default_factory=list)


class AccountCheck(BaseModel):
    """The video's sponsor, channel and post links, against regulator warning lists.

    Not a label on any claim: who posted or paid for a video is checked once per video,
    whatever its claims say. Exact domain and email matches also count as evidence for the
    video's financial_promise claims.
    """

    checked: list[str] = Field(default_factory=list, description="What was looked at")
    listed: bool = Field(False, description="True when a domain or email matched a list exactly")
    evidence: list[Evidence] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


class SkippedClaim(BaseModel):
    claim_id: str
    reason: str


class VerdictSet(BaseModel):
    """The output of verification: one per claims.json. Labels are suggestions for a reviewer."""

    schema_version: str = "verdict-set/1"
    verifier_version: str
    claims_file: str | None = None
    media_id: str | None = None
    source: SourceRef = Field(default_factory=SourceRef)
    account: AccountCheck | None = None
    verdicts: list[Verdict] = Field(default_factory=list)
    skipped: list[SkippedClaim] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
