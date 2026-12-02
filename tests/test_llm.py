"""Which model the verify step uses. No call is made: only the client objects are built."""

import pytest
from vigie_claims_extract.llm import ClaudeLLM, ExtractionError, OpenAICompatibleLLM

from vigie_claim_verifier.llm import verify_llm_from_env


def test_falls_back_to_the_claim_extraction_settings(monkeypatch):
    monkeypatch.setenv("CLAIMS_BASE_URL", "http://localhost:11434/v1")
    monkeypatch.setenv("CLAIMS_MODEL", "gemma4:12b")
    llm = verify_llm_from_env()
    assert isinstance(llm, OpenAICompatibleLLM) and llm.model == "gemma4:12b"


def test_verify_settings_win(monkeypatch):
    monkeypatch.setenv("CLAIMS_BASE_URL", "http://localhost:11434/v1")
    monkeypatch.setenv("CLAIMS_MODEL", "gemma4:12b")
    monkeypatch.setenv("VERIFY_BASE_URL", "https://api.mistral.ai/v1")
    monkeypatch.setenv("VERIFY_API_KEY", "k")
    monkeypatch.setenv("VERIFY_MODEL", "mistral-small-latest")
    monkeypatch.setenv("VERIFY_REASONING_EFFORT", "low")
    llm = verify_llm_from_env()
    assert isinstance(llm, OpenAICompatibleLLM)
    assert (llm.model, llm.reasoning_effort) == ("mistral-small-latest", "low")


def test_verify_model_alone_is_a_claude_model(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    monkeypatch.setenv("VERIFY_MODEL", "claude-sonnet-5-5")
    llm = verify_llm_from_env()
    assert isinstance(llm, ClaudeLLM) and llm.model == "claude-sonnet-5-5"


def test_bad_verify_settings_are_reported(monkeypatch):
    monkeypatch.setenv("VERIFY_BASE_URL", "https://api.openai.com/v1")
    with pytest.raises(ExtractionError, match="VERIFY_MODEL"):
        verify_llm_from_env()
    monkeypatch.setenv("VERIFY_MODEL", "x")
    monkeypatch.setenv("VERIFY_TIMEOUT_S", "soon")
    with pytest.raises(ExtractionError, match="VERIFY_TIMEOUT_S"):
        verify_llm_from_env()


def test_nothing_configured(monkeypatch):
    with pytest.raises(ExtractionError) as exc:
        verify_llm_from_env()
    assert exc.value.code == "llm_not_configured"
