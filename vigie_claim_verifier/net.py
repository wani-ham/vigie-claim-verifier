"""One HTTP client for every outside call, so tests can swap in a mock transport."""

import httpx

from .errors import VerifierError

# Generic on purpose: no user or project details go to outside services.
USER_AGENT = "Mozilla/5.0 (compatible; claim-verifier/0.1)"


def make_client(transport: httpx.BaseTransport | None = None, timeout_s: float = 20.0) -> httpx.Client:
    return httpx.Client(
        headers={"User-Agent": USER_AGENT},
        timeout=timeout_s,
        follow_redirects=True,
        transport=transport,
    )


def get(client: httpx.Client, url: str, what: str, **params) -> httpx.Response:
    """GET, raising VerifierError with a readable message instead of httpx exceptions."""
    try:
        response = client.get(url, params=params or None)
    except httpx.TimeoutException as exc:
        raise VerifierError("http_timeout", f"{what}: timed out") from exc
    except httpx.HTTPError as exc:
        raise VerifierError("http_failed", f"{what}: {type(exc).__name__}") from exc
    if response.status_code >= 400:
        raise VerifierError("http_status", f"{what}: HTTP {response.status_code}")
    return response
