"""Fakes shared by the tests: no network, no API key, no model download."""

import hashlib
import json
import re
from pathlib import Path

import httpx
import numpy as np
import pytest
from vigie_claims_extract.llm import ExtractionError
from vigie_claims_extract.models import ClaimSet

from vigie_claim_verifier.factcheck_api import FactCheckAPI
from vigie_claim_verifier.lookups.lists import RegulatorLists, parse_amf_csv
from vigie_claim_verifier.net import make_client
from vigie_claim_verifier.tiers import TierList

HERE = Path(__file__).parent
SAMPLES = HERE / "samples"
FIXTURES = HERE / "fixtures"


class FakeLLM:
    """Returns answers from a function of (schema name, user message), and records calls."""

    model = "fake-model"

    def __init__(self, answer, fail: bool = False):
        self.answer = answer
        self.fail = fail
        self.calls = []

    def parse(self, system, user, schema, effort="medium"):
        self.calls.append((schema.__name__, user))
        if self.fail:
            raise ExtractionError("llm_api_error", "boom")
        return schema.model_validate(self.answer(user))


class FakeEmbedder:
    """Bag of words hashed into 64 dimensions: similar wording gives similar vectors."""

    name = "fake-embed"

    def _vec(self, text):
        v = np.zeros(64, dtype=np.float32)
        for word in re.findall(r"\w+", text.casefold()):
            v[int(hashlib.md5(word.encode()).hexdigest(), 16) % 64] += 1
        n = np.linalg.norm(v)
        return v / n if n else v

    def embed_queries(self, texts):
        return np.vstack([self._vec(t) for t in texts]) if texts else np.zeros((0, 64), np.float32)

    embed_passages = embed_queries


def mock_handler(request: httpx.Request) -> httpx.Response:
    host = request.url.host
    if host == "factchecktools.googleapis.com":
        query = request.url.params.get("query", "")
        if "macron" in query.casefold():
            return httpx.Response(200, json=json.loads((FIXTURES / "factcheck_macron.json").read_text()))
        return httpx.Response(200, json={})
    if host == "rdap.org":
        return httpx.Response(200, json={"events": [
            {"eventAction": "registration", "eventDate": "2026-10-01T10:00:00Z"},
            {"eventAction": "expiration", "eventDate": "2027-10-01T10:00:00Z"},
        ]})
    return httpx.Response(404)


@pytest.fixture(autouse=True)
def no_real_settings(monkeypatch):
    """Never read the developer's .env files or keys, and never load a real embedding model:
    no test may call a real model or API."""
    monkeypatch.setattr("vigie_claim_verifier.cli.load_settings", lambda: None)
    monkeypatch.setattr("vigie_claim_verifier.cli.embedder_from_env", lambda: None)
    for name in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "CLAIMS_BASE_URL", "CLAIMS_MODEL",
                 "CLAIMS_API_KEY", "CLAIMS_TIMEOUT_S", "CLAIMS_REASONING_EFFORT",
                 "VERIFY_BASE_URL", "VERIFY_MODEL", "VERIFY_API_KEY", "VERIFY_TIMEOUT_S",
                 "VERIFY_REASONING_EFFORT", "GOOGLE_FACTCHECK_API_KEY", "VERIFIER_DATA_DIR",
                 "WEB_SEARCH_PROVIDER", "WEB_SEARCH_API_KEY"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def client():
    with make_client(transport=httpx.MockTransport(mock_handler)) as c:
        yield c


@pytest.fixture
def api(client):
    return FactCheckAPI("test-key", client)


@pytest.fixture
def tiers():
    return TierList.load()


@pytest.fixture
def lists():
    return RegulatorLists(parse_amf_csv((FIXTURES / "amf.csv").read_text(encoding="utf-8-sig")), ["AMF"])


@pytest.fixture
def fr_claims():
    return ClaimSet.model_validate_json((SAMPLES / "fr_scam_ad.json").read_text())


@pytest.fixture
def en_claims():
    return ClaimSet.model_validate_json((SAMPLES / "democrats_roads.json").read_text())
