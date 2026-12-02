"""Which verification steps each claim type takes, cheapest decisive step first (Part 2)."""

from vigie_claims_extract.models import Claim

# Step name -> the route it belongs to in the verdict record.
STEP_ROUTE = {
    "regulator_lists": "lookup",
    "domain_age": "lookup",
    "matching": "matching",
    "denials": "lookup",
    "web": "web",
}

STEPS_BY_TYPE: dict[str, list[str]] = {
    "financial_promise": ["regulator_lists", "domain_age", "matching", "web"],
    "endorsement": ["matching", "denials", "web"],
    "impersonation": ["matching", "denials", "web"],
    "event": ["matching", "web"],
    "statistic": ["matching", "web"],
    "statement_attribution": ["matching", "web"],
    "definition_or_fact": ["matching", "web"],
    "prediction": ["matching"],
    "other": ["matching"],
}


def steps_for(claim: Claim) -> list[str]:
    return STEPS_BY_TYPE.get(claim.claim_type, ["matching"])


def skip_reason(claim: Claim) -> str | None:
    """Why a claim is not sent to verification, or None."""
    if not claim.checkable:
        return "marked not checkable at extraction"
    if not (claim.text_en or claim.text).strip():
        return "empty claim text"
    return None
