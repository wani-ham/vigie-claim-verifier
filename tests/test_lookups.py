from datetime import date

from vigie_claim_verifier.ingest import parse_feed
from vigie_claim_verifier.lookups.domain import age_sentence, registration_date
from vigie_claim_verifier.lookups.lists import find_domains, parse_generic_csv

from conftest import FIXTURES


def test_domain_entries_match_their_registrable_domain(lists):
    assert [m.strength for m in lists.match_url("investpro-gains.com")] == ["exact"]
    assert [m.strength for m in lists.match_url("app.investpro-gains.com", "/fr")] == ["exact"]
    assert lists.match_url("investpro.com") == []


def test_url_entries_need_the_listed_path(lists):
    assert [m.strength for m in lists.match_url("offeredges.com", "/dassault-aviation-of/")] == ["exact"]
    assert [m.strength for m in lists.match_url("offeredges.com", "/autre")] == ["host_only"]


def test_scam_emails_on_shared_providers_do_not_blacklist_the_provider(lists):
    assert lists.match_url("gmail.com") == []
    assert lists.match_url("faux-conseil.com") == []  # only the address is listed
    assert len(lists.match_email("Contact@faux-conseil.com")) == 1


def test_names_match_as_signals_only(lists):
    assert {m.strength for m in lists.match_name("Kuvera France")} == {"name"}
    assert {m.strength for m in lists.match_name("Plan B")} == set()  # too short to trust
    assert {m.strength for m in lists.match_name("leplanb")} == {"name"}  # label of a listed domain


def test_finding_domains_in_text():
    text = "Inscrivez-vous sur investpro-gains.com/fr/inscription ou https://www.youtube.com/x. M.Dupont"
    assert find_domains(text) == [("investpro-gains.com", "/fr/inscription")]


def test_generic_regulator_csv():
    text = ("Entity name,Website,Regulator,Date of warning\n"
            "Alpha Capital,https://alpha-capital.example.com www.alpha2.com,FCA,2026-01-02\n")
    entries = parse_generic_csv(text, "IOSCO I-SCAN", "https://www.iosco.org/i-scan/")
    kinds = sorted((e.kind, e.host or e.names[0]) for e in entries)
    assert kinds == [("domain", "alpha-capital.example.com"), ("domain", "alpha2.com"),
                     ("name", "Alpha Capital")]


def test_rdap_registration_date(client):
    assert registration_date(client, "investpro-gains.com") == date(2026, 10, 1)
    assert "50 days before" in age_sentence("x.com", date(2026, 10, 1), date(2026, 11, 20), "publication")


def test_rss_feed_is_cleaned():
    items = parse_feed((FIXTURES / "feed.xml").read_bytes(), "franceinfo", "fr")
    assert len(items) == 1  # the item without a link is skipped
    assert items[0].summary == "Des publicités utilisent le logo de France 2 pour vendre des placements."
    assert items[0].published == "2026-11-30"


def test_iscan_export(tmp_path):
    import shutil
    from vigie_claim_verifier.lookups.lists import RegulatorLists
    shutil.copy(FIXTURES / "iscan.csv", tmp_path / "iscan.csv")
    lists = RegulatorLists.load(tmp_path)
    blacklisted = lists.blacklisted_domains()

    # the entity's site is listed, with the regulator's own page as the source
    [match] = [m for m in lists.match_url("investpro-global.net") if m.strength == "exact"][:1]
    assert match.entry.regulator == "Financial Conduct Authority (United Kingdom)"
    assert match.entry.list_url == "https://www.fca.org.uk/news/warnings/investpro"
    assert lists.match_email("support@investpro-global.net")
    assert {m.strength for m in lists.match_name("InvestPro Global")} == {"name"}

    # regulators' own sites never become blacklisted: not the FCA named in an impersonation
    # warning, not the Danish FSA whose rows put its own page in the url column
    assert "fca.org.uk" not in blacklisted and "dfsa.dk" not in blacklisted
    assert "fma.govt.nz" not in blacklisted
    # nor shared platforms the rows link to
    assert "apple.com" not in blacklisted and "line.me" not in blacklisted
    # the regulator's name is not an entity name
    assert lists.match_name("Financial Markets Authority") == []
