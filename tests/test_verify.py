import json
import shutil
from datetime import date

from vigie_claim_verifier.cli import main
from vigie_claim_verifier.index import LocalIndex
from vigie_claim_verifier.ingest import parse_feed
from vigie_claim_verifier.lookups.denials import OutletWarning
from vigie_claim_verifier.lookups.lists import RegulatorLists
from vigie_claim_verifier.match import Matcher
from vigie_claim_verifier.report import verdict_list
from vigie_claim_verifier.verify import Verifier

from conftest import FIXTURES, SAMPLES, FakeEmbedder, FakeLLM

MACRON_QUOTE = "Non, Emmanuel Macron ne recommande pas de plateforme d'investissement"
FRANCE2_QUOTE = "France 2 n'a pas diffusé de reportage sur une plateforme d'investissement miracle"


def judge(user):
    """A fake model that recognises the two fixture articles."""
    if "Macron" in user.split("<article>")[1]:
        return {"relation": "same_claim", "verdict": "false", "quote": MACRON_QUOTE,
                "reason": "The article says these ads are fabricated."}
    if "France 2" in user.split("<article>")[1]:
        return {"relation": "same_claim", "verdict": "false", "quote": FRANCE2_QUOTE,
                "reason": "France 2 did not broadcast this report."}
    return {"relation": "different", "verdict": "unclear", "quote": "", "reason": "Unrelated."}


def by_id(result):
    return {v.claim_id: v for v in result.verdicts}


def test_french_scam_ad(fr_claims, tiers, lists, api):
    llm = FakeLLM(judge)
    verifier = Verifier(tiers, Matcher(llm=llm, api=api), lists, client=None)
    result = verifier.verify(fr_claims)
    v = by_id(result)

    assert (v["c1"].suggested_label, v["c1"].rule_fired, v["c1"].route) == \
        ("refuted", "tier1_regulator_warning", "lookup")
    assert v["c1"].steps_run == ["regulator_lists"]  # stopped at the first decisive route
    assert v["c1"].evidence[0].quote == "investpro-gains.com"

    assert (v["c2"].suggested_label, v["c2"].rule_fired, v["c2"].route) == \
        ("refuted", "matched_factcheck", "matching")
    assert v["c2"].evidence[0].quote == MACRON_QUOTE
    assert v["c2"].evidence[0].rating == "Faux"
    assert (v["c2"].model, v["c2"].prompt_version) == ("fake-model", "same-claim/1")

    assert v["c3"].suggested_label == "not_enough_evidence"
    assert v["c3"].steps_run == ["matching", "denials", "web"]
    assert any("no search provider configured" in n for n in v["c3"].notes)

    assert [(s.claim_id, s.reason) for s in result.skipped] == [("c4", "marked not checkable at extraction")]
    assert result.source.advertiser_id == "AR_TEST_0001"
    assert v["c2"].claim_uid.endswith("#c2")
    assert result.errors == []


def test_outlet_warning_settles_impersonation(fr_claims, tiers, api):
    warning = OutletWarning(name="France 2", aliases=["France Télévisions"],
                            url="https://www.france.tv/test-warning", statement="Ces publicités ne sont pas de France 2.")
    verifier = Verifier(tiers, Matcher(llm=FakeLLM(judge), api=api), warnings=[warning])
    v = by_id(verifier.verify(fr_claims))
    assert (v["c3"].suggested_label, v["c3"].rule_fired) == ("refuted", "tier1_outlet_warning")


def test_local_index_finds_french_factcheck(fr_claims, tiers, tmp_path):
    embedder = FakeEmbedder()
    index = LocalIndex(tmp_path / "index.sqlite")
    index.add(parse_feed((FIXTURES / "feed.xml").read_bytes(), "franceinfo Vrai ou faux", "fr"), embedder)
    matcher = Matcher(llm=FakeLLM(judge), embedder=embedder, index=index, min_score_embed=0.2)
    v = by_id(Verifier(tiers, matcher).verify(fr_claims))
    assert (v["c3"].suggested_label, v["c3"].rule_fired) == ("refuted", "matched_factcheck")
    assert v["c3"].evidence[0].url.startswith("https://www.francetvinfo.fr/")


def test_quote_not_in_article_is_rejected(fr_claims, tiers, api):
    def invented(user):
        answer = judge(user)
        if answer["relation"] != "different":
            answer["quote"] = "Emmanuel Macron a démenti formellement toute publicité"
        return answer

    v = by_id(Verifier(tiers, Matcher(llm=FakeLLM(invented), api=api)).verify(fr_claims))
    assert v["c2"].suggested_label == "not_enough_evidence"
    assert any("quote is not in the article" in n for n in v["c2"].notes)


def test_without_model_candidates_are_signals(fr_claims, tiers, api):
    result = Verifier(tiers, Matcher(api=api)).verify(fr_claims)
    c2 = by_id(result)["c2"]
    assert c2.suggested_label == "not_enough_evidence"
    assert c2.evidence and all(e.stance == "signal" for e in c2.evidence)
    assert any("No model is configured" in w for w in result.warnings)


def test_model_failure_is_recorded_and_run_continues(fr_claims, tiers, lists, api):
    result = Verifier(tiers, Matcher(llm=FakeLLM(judge, fail=True), api=api), lists).verify(fr_claims)
    assert by_id(result)["c1"].suggested_label == "refuted"
    assert any("llm_api_error" in e for e in result.errors)


def test_domain_age_is_a_signal(fr_claims, tiers, client):
    v = by_id(Verifier(tiers, Matcher(), RegulatorLists([]), client=client).verify(fr_claims))
    signals = [e for e in v["c1"].evidence if e.kind == "domain_signal"]
    assert len(signals) == 1
    assert "registered on 2026-10-01, 50 days before the video was published" in signals[0].answer
    assert v["c1"].suggested_label == "not_enough_evidence"


def test_english_sample_without_source_ids(en_claims, tiers):
    result = Verifier(tiers, Matcher(), today=date(2026, 12, 1)).verify(en_claims)
    assert len(result.verdicts) == 9 and [s.claim_id for s in result.skipped] == ["c8"]
    assert {v.suggested_label for v in result.verdicts} == {"not_enough_evidence"}
    assert result.source.video_id is None
    assert "Suggested labels" in verdict_list(result)


def test_cli_offline(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    claims = tmp_path / "claims.json"
    shutil.copy(SAMPLES / "fr_scam_ad.json", claims)
    (tmp_path / "data" / "lists").mkdir(parents=True)
    shutil.copy(FIXTURES / "amf.csv", tmp_path / "data" / "lists" / "amf.csv")

    assert main([str(claims), "--offline", "--no-model", "--data", str(tmp_path / "data")]) == 0
    out = json.loads((tmp_path / "verdicts.json").read_text())
    assert out["schema_version"] == "verdict-set/1"
    assert out["verdicts"][0]["suggested_label"] == "refuted"
    assert "Suggested label:** refuted" in (tmp_path / "verdict_list.md").read_text()


def test_cli_bad_input(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    bad = tmp_path / "bad.json"
    bad.write_text("{}")
    assert main([str(bad), "--offline", "--no-model"]) == 2
    assert main([str(tmp_path / "missing.json"), "--offline", "--no-model"]) == 2


def test_rejected_api_key_is_called_once_and_reported_once(fr_claims, tiers):
    import httpx
    from vigie_claim_verifier.factcheck_api import FactCheckAPI
    from vigie_claim_verifier.net import make_client

    calls = []

    def denied(request):
        calls.append(request)
        return httpx.Response(403, json={"error": {
            "status": "PERMISSION_DENIED", "message": "Permission denied on the service.",
            "details": [{"reason": "ACCESS_DENIED"}]}})

    with make_client(transport=httpx.MockTransport(denied)) as client:
        result = Verifier(tiers, Matcher(llm=FakeLLM(judge), api=FactCheckAPI("secret-key", client))).verify(fr_claims)
    assert len(calls) == 1
    [error] = result.errors
    assert "PERMISSION_DENIED" in error and "ACCESS_DENIED" in error and "secret-key" not in error
