"""Web search providers. Bing's API was retired in August 2025; these are the usual choices.

  WEB_SEARCH_PROVIDER=brave   (api.search.brave.com, X-Subscription-Token)
  WEB_SEARCH_PROVIDER=serper  (google.serper.dev, Google results, X-API-KEY)
  WEB_SEARCH_PROVIDER=tavily  (api.tavily.com, Bearer token; returns page extracts too)
  WEB_SEARCH_API_KEY=...
"""

import os
from typing import Protocol

import httpx
from pydantic import BaseModel

from ..errors import VerifierError

RESULTS_PER_QUERY = 5


class SearchResult(BaseModel):
    url: str
    title: str = ""
    snippet: str = ""
    published: str | None = None
    # A page extract from the provider (Tavily). Used only when the page cannot be fetched.
    content: str | None = None


class WebSearch(Protocol):
    name: str
    disabled: str | None

    def search(self, query: str, language: str | None = None) -> list[SearchResult]: ...


class _Provider:
    """Shared request handling: a rejected key stops further calls and is reported once."""

    name = "web search"

    def __init__(self, key: str, client: httpx.Client, count: int = RESULTS_PER_QUERY):
        self._key = key
        self._client = client
        self.count = count
        self.disabled: str | None = None

    def _send(self, method: str, url: str, **kwargs) -> dict:
        if self.disabled:
            return {}
        try:
            response = self._client.request(method, url, **kwargs)
        except httpx.HTTPError as exc:
            raise VerifierError("http_failed", f"{self.name}: {type(exc).__name__}") from exc
        if response.status_code in (401, 403):
            self.disabled = f"HTTP {response.status_code}"
            raise VerifierError("search_rejected", f"{self.name} rejected the key "
                                f"(HTTP {response.status_code}): check WEB_SEARCH_API_KEY. "
                                "No further searches in this run.")
        if response.status_code == 429:
            raise VerifierError("search_rate_limited", f"{self.name}: rate limit hit")
        if response.status_code >= 400:
            raise VerifierError("http_status", f"{self.name}: HTTP {response.status_code}")
        try:
            return response.json()
        except ValueError as exc:
            raise VerifierError("search_invalid", f"{self.name}: not JSON") from exc


class BraveSearch(_Provider):
    name = "Brave Search API"
    URL = "https://api.search.brave.com/res/v1/web/search"

    def search(self, query: str, language: str | None = None) -> list[SearchResult]:
        params = {"q": query, "count": self.count}
        if language:
            params["search_lang"] = language
        data = self._send("GET", self.URL, params=params, headers={
            "X-Subscription-Token": self._key, "Accept": "application/json"})
        return [SearchResult(url=r["url"], title=r.get("title", ""),
                             snippet=r.get("description", ""), published=r.get("page_age"))
                for r in (data.get("web") or {}).get("results", []) if r.get("url")]


class SerperSearch(_Provider):
    name = "Serper API"
    URL = "https://google.serper.dev/search"

    def search(self, query: str, language: str | None = None) -> list[SearchResult]:
        body = {"q": query, "num": self.count}
        if language:
            body["hl"] = language
        data = self._send("POST", self.URL, json=body, headers={"X-API-KEY": self._key})
        return [SearchResult(url=r["link"], title=r.get("title", ""),
                             snippet=r.get("snippet", ""), published=r.get("date"))
                for r in data.get("organic", []) if r.get("link")]


class TavilySearch(_Provider):
    name = "Tavily API"
    URL = "https://api.tavily.com/search"

    def search(self, query: str, language: str | None = None) -> list[SearchResult]:
        body = {"query": query, "max_results": self.count, "search_depth": "basic"}
        data = self._send("POST", self.URL, json=body,
                          headers={"Authorization": f"Bearer {self._key}"})
        return [SearchResult(url=r["url"], title=r.get("title", ""), snippet=r.get("content", ""),
                             published=r.get("published_date"), content=r.get("content"))
                for r in data.get("results", []) if r.get("url")]


PROVIDERS = {"brave": BraveSearch, "serper": SerperSearch, "tavily": TavilySearch}


def search_from_env(client: httpx.Client) -> WebSearch | None:
    """The configured provider, or None when WEB_SEARCH_PROVIDER is not set."""
    name = os.environ.get("WEB_SEARCH_PROVIDER", "").strip().lower()
    if not name:
        return None
    if name not in PROVIDERS:
        raise VerifierError("search_bad_config",
                            f"WEB_SEARCH_PROVIDER must be one of {', '.join(PROVIDERS)}, not {name!r}.")
    key = os.environ.get("WEB_SEARCH_API_KEY", "").strip()
    if not key:
        raise VerifierError("search_bad_config", f"Set WEB_SEARCH_API_KEY for {name}.")
    return PROVIDERS[name](key, client)
