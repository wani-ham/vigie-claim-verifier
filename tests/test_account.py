"""The account check: sponsor, channel and post links of the video, once per video."""

import json

from vigie_claims_extract.models import DroppedText

from vigie_claim_verifier.match import Matcher
from vigie_claim_verifier.pipeline import full_caption
from vigie_claim_verifier.report import verdict_list
from vigie_claim_verifier.verify import Verifier

LONG_CAPTION = ("Le secret que les banques vous cachent.\n\n" + "Abonnez-vous ! " * 60
                + "\nOuvrez votre compte : https://investpro-gains.com/fr/ouverture")


def without_on_screen_link(claim_set):
    claim_set.units = [u for u in claim_set.units if "investpro-gains" not in u.text]
    return claim_set


def test_link_deep_in_the_caption_is_found_and_settles_the_financial_claim(fr_claims, tiers, lists):
    claim_set = without_on_screen_link(fr_claims)
    result = Verifier(tiers, Matcher(), lists).verify(claim_set, full_caption=LONG_CAPTION)

    assert result.account.listed
    [item] = result.account.evidence
    assert item.stance == "refutes" and item.quote == "investpro-gains.com"
    assert "(in the post)" in item.question
    c1 = next(v for v in result.verdicts if v.claim_id == "c1")
    assert (c1.suggested_label, c1.rule_fired) == ("refuted", "tier1_regulator_warning")


def test_without_the_record_the_kept_boilerplate_is_read(fr_claims, tiers, lists):
    claim_set = without_on_screen_link(fr_claims)
    claim_set.dropped_text.append(DroppedText(
        source="post_caption", text="Inscription : investpro-gains.com",
        reason="post caption boilerplate after the lead"))
    assert Verifier(tiers, Matcher(), lists).verify(claim_set).account.listed


def test_sponsor_and_channel_names_are_signals_only(fr_claims, tiers, lists):
    claim_set = without_on_screen_link(fr_claims)
    claim_set.source.sponsor = "Kuvera France"
    claim_set.source.uploader = "Kuvera LLC"
    account = Verifier(tiers, Matcher(), lists).verify(claim_set).account
    assert not account.listed
    assert {e.stance for e in account.evidence} == {"signal"}
    assert any("(the sponsor)" in e.question for e in account.evidence)
    assert any("(the channel)" in e.question for e in account.evidence)
    assert "sponsor name “Kuvera France”" in account.checked


def test_ordinary_video_has_nothing_listed_and_says_why_sponsor_is_missing(en_claims, tiers, lists):
    result = Verifier(tiers, Matcher(), lists).verify(en_claims)
    assert result.account.evidence == [] and not result.account.listed
    assert any("not an ad" in n for n in result.account.notes)
    assert "nothing found on the lists" in verdict_list(result)


def test_full_caption_is_read_from_the_record(tmp_path):
    claims = tmp_path / "claims.json"
    assert full_caption(claims) is None
    (tmp_path / "record.json").write_text(json.dumps({"source": {"post_caption": LONG_CAPTION}}))
    assert full_caption(claims) == LONG_CAPTION
    (tmp_path / "record.json").write_text("not json")
    assert full_caption(claims) is None


def test_missing_source_fields_come_from_the_record(en_claims, tmp_path):
    from vigie_claim_verifier.pipeline import fill_source_from_record
    (tmp_path / "record.json").write_text(json.dumps({"source": {
        "url": "https://www.youtube.com/shorts/x", "uploader": "The Democrats",
        "upload_date": "20260825", "channel_id": None}}))
    assert en_claims.source.uploader is None
    fill_source_from_record(en_claims, tmp_path / "claims.json")
    assert en_claims.source.uploader == "The Democrats"
    assert en_claims.source.url == "https://www.youtube.com/shorts/x"
    assert en_claims.source.published == "20260825"
