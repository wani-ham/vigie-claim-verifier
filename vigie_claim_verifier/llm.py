"""The model for the "same claim?" check: VERIFY_* settings, or the claim extractor's.

The verify step can use a different model from claim extraction (a cheaper one, or a local
one). Any VERIFY_* setting switches to them; otherwise the CLAIMS_* settings are used, so one
model setup serves both steps.
"""

import os

from vigie_claims_extract.llm import (
    DEFAULT_MODEL,
    DEFAULT_TIMEOUT_S,
    ClaudeLLM,
    ExtractionError,
    OpenAICompatibleLLM,
    StructuredLLM,
    llm_from_env,
)

VERIFY_VARS = ("VERIFY_BASE_URL", "VERIFY_MODEL", "VERIFY_API_KEY", "VERIFY_TIMEOUT_S",
               "VERIFY_REASONING_EFFORT")


def _env(name: str) -> str:
    return os.environ.get(name, "").strip()


def _timeout() -> float:
    value = _env("VERIFY_TIMEOUT_S") or _env("CLAIMS_TIMEOUT_S")
    if not value:
        return DEFAULT_TIMEOUT_S
    if not value.isdigit() or int(value) < 1:
        raise ExtractionError("llm_bad_config", "VERIFY_TIMEOUT_S must be a positive number.")
    return float(value)


def verify_llm_from_env() -> StructuredLLM:
    """VERIFY_BASE_URL selects an OpenAI-compatible server; VERIFY_MODEL alone a Claude model."""
    if not any(_env(name) for name in VERIFY_VARS):
        return llm_from_env()
    base_url, model = _env("VERIFY_BASE_URL"), _env("VERIFY_MODEL")
    if base_url:
        if not model:
            raise ExtractionError("llm_bad_config", "Set VERIFY_MODEL when VERIFY_BASE_URL is set.")
        return OpenAICompatibleLLM(model, base_url, _env("VERIFY_API_KEY"), timeout_s=_timeout(),
                                   reasoning_effort=_env("VERIFY_REASONING_EFFORT") or None)
    if not (_env("ANTHROPIC_API_KEY") or _env("ANTHROPIC_AUTH_TOKEN")):
        raise ExtractionError("llm_not_configured",
                              "VERIFY_MODEL without VERIFY_BASE_URL is a Claude model, and no "
                              "ANTHROPIC_API_KEY is set.")
    return ClaudeLLM(model or DEFAULT_MODEL, timeout_s=_timeout())
