"""Google Fact Check Tools API, claims:search. Weak on paraphrase, so results are re-ranked."""

import os

import httpx

from .index import FactCheckItem
from .net import get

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


class FactCheckAPI:
    def __init__(self, key: str, client: httpx.Client, max_age_days: int | None = None):
        self._key = key
        self._client = client
        self.max_age_days = max_age_days

    def search(self, query: str, language: str | None = None, page_size: int = 10) -> list[FactCheckItem]:
        params = {"query": query[:MAX_QUERY_CHARS], "pageSize": page_size, "key": self._key}
        if language:
            params["languageCode"] = language
        if self.max_age_days:
            params["maxAgeDays"] = self.max_age_days
        # The key is a query parameter, so errors name the service, never the URL.
        response = get(self._client, SEARCH_URL, "Google Fact Check Tools API", **params)
        return items_from_response(response.json())


def api_from_env(client: httpx.Client) -> FactCheckAPI | None:
    key = os.environ.get("GOOGLE_FACTCHECK_API_KEY", "").strip()
    if not key:
        return None
    age = os.environ.get("VERIFIER_FACTCHECK_MAX_AGE_DAYS", "").strip()
    return FactCheckAPI(key, client, int(age) if age.isdigit() else None)
