"""Google Fact Check Tools API, claims:search. Weak on paraphrase, so results are re-ranked."""

import os

import httpx

from .index import FactCheckItem
from .errors import VerifierError

SEARCH_URL = "https://factchecktools.googleapis.com/v1alpha1/claims:search"
MAX_QUERY_CHARS = 250


def items_from_response(data: dict) -> list[FactCheckItem]:
    items = []
    for claim in data.get("claims", []):
        for review in claim.get("claimReview", []):
            if not review.get("url"):
                continue
            publisher = review.get("publisher") or {}
            items.append(FactCheckItem(
                url=review["url"],
                title=review.get("title") or claim.get("text") or "",
                claim_reviewed=claim.get("text"),
                rating=review.get("textualRating"),
                publisher=publisher.get("name") or publisher.get("site"),
                published=(review.get("reviewDate") or claim.get("claimDate") or "")[:10] or None,
                language=review.get("languageCode"),
                origin="factcheck_api",
            ))
    return items


KEY_HINT = ("Check that the Fact Check Tools API is enabled in the key's Google Cloud project, "
            "and that the key's API restrictions include it.")


def _google_reason(response: httpx.Response, key: str) -> str:
    """Google's own error text, with the key removed in case it is echoed back."""
    try:
        error = response.json().get("error", {})
    except ValueError:
        return f"HTTP {response.status_code}"
    reasons = [d.get("reason") for d in error.get("details", []) if d.get("reason")]
    text = f"HTTP {response.status_code} {error.get('status', '')}: {error.get('message', '')}"
    if reasons:
        text += f" ({', '.join(reasons)})"
    return text.replace(key, "<key>") if key else text


class FactCheckAPI:
    def __init__(self, key: str, client: httpx.Client, max_age_days: int | None = None):
        self._key = key
        self._client = client
        self.max_age_days = max_age_days
        # Set when Google rejects the key: no more calls this run, and the reason, once.
        self.disabled: str | None = None

    def search(self, query: str, language: str | None = None, page_size: int = 10) -> list[FactCheckItem]:
        if self.disabled:
            return []
        params = {"query": query[:MAX_QUERY_CHARS], "pageSize": page_size, "key": self._key}
        if language:
            params["languageCode"] = language
        if self.max_age_days:
            params["maxAgeDays"] = self.max_age_days
        try:
            response = self._client.get(SEARCH_URL, params=params)
        except httpx.HTTPError as exc:
            # The key is a query parameter, so errors name the service, never the URL.
            raise VerifierError("http_failed", f"Google Fact Check Tools API: {type(exc).__name__}") from exc
        if response.status_code in (400, 401, 403):
            self.disabled = _google_reason(response, self._key)
            raise VerifierError("factcheck_api_rejected",
                                f"Google Fact Check Tools API: {self.disabled}. {KEY_HINT} "
                                "No further calls to it in this run.")
        if response.status_code >= 400:
            raise VerifierError("http_status", f"Google Fact Check Tools API: HTTP {response.status_code}")
        return items_from_response(response.json())


def api_from_env(client: httpx.Client) -> FactCheckAPI | None:
    key = os.environ.get("GOOGLE_FACTCHECK_API_KEY", "").strip()
    if not key:
        return None
    age = os.environ.get("VERIFIER_FACTCHECK_MAX_AGE_DAYS", "").strip()
    return FactCheckAPI(key, client, int(age) if age.isdigit() else None)
