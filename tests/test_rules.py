import pytest

from vigie_claim_verifier.models import Evidence
from vigie_claim_verifier.rules import assign_clusters, decide, stance_of_rating
from vigie_claim_verifier.tiers import TierList


def ev(stance, tier, kind="web", url=None, text=None):
    return Evidence(kind=kind, question="q", answer=text or f"{kind} {tier} {stance} {url}",
                    quote=text, url=url, tier=tier, stance=stance)


@pytest.mark.parametrize("rating, stance", [
    ("Faux", "refutes"), ("FAUX", "refutes"), ("False", "refutes"), ("Mostly false", "refutes"),
    ("Pants on Fire!", "refutes"), ("Inexact", "refutes"), ("Montage", "refutes"),
    ("Trompeur", "mixed"), ("Missing context", "mixed"), ("Partiellement vrai", "mixed"),
    ("Half true", "mixed"), ("Exagéré", "mixed"),
    ("Vrai", "supports"), ("True", "supports"), ("Correct", "supports"),
    ("Incorrect", "refutes"), ("Satire", None), ("", None), (None, None),
])
def test_ratings_map_to_stances(rating, stance):
    assert stance_of_rating(rating) == stance


def test_matched_factcheck_settles_alone():
    d = decide([ev("refutes", 2, kind="factcheck", url="https://factuel.afp.com/x")])
    assert (d.label, d.rule_fired, d.confidence) == ("refuted", "matched_factcheck", "high")


def test_factcheck_from_unknown_site_does_not_settle():
    d = decide([ev("refutes", 3, kind="factcheck", url="https://unknown-blog.example/x")])
    assert (d.label, d.rule_fired) == ("not_enough_evidence", "only_tier3_sources")


def test_tier1_regulator_warning_settles_alone():
    d = decide([ev("refutes", 1, kind="regulator_warning")])
    assert (d.label, d.rule_fired) == ("refuted", "tier1_regulator_warning")


def test_one_tier2_source_is_not_enough():
    d = decide([ev("supports", 2, url="https://www.lemonde.fr/a")])
    assert (d.label, d.rule_fired) == ("not_enough_evidence", "single_tier2_source")


def test_two_independent_tier2_sources_settle():
    items = [ev("supports", 2, url="https://www.lemonde.fr/a", text="Le ministère a confirmé le chiffre."),
             ev("supports", 2, url="https://www.liberation.fr/b", text="Une source différente, un autre texte.")]
    assign_clusters(items)
    d = decide(items)
    assert (d.label, d.rule_fired, d.confidence) == ("supported", "two_independent_tier2", "medium")


def test_ten_copies_of_one_press_release_count_once():
    release = "Le groupe annonce un bénéfice record de 3 milliards d'euros pour l'année 2026."
    items = [ev("supports", 2, url=f"https://site{i}.example/a", text=release) for i in range(10)]
    assign_clusters(items)
    assert len({e.cluster for e in items}) == 1
    assert decide(items).label == "not_enough_evidence"


def test_two_articles_from_one_publisher_count_once():
    items = [ev("refutes", 2, url="https://www.lemonde.fr/a", text="Premier texte sans rapport."),
             ev("refutes", 2, url="https://lemonde.fr/b", text="Second article, autre angle.")]
    assign_clusters(items)
    assert decide(items).label == "not_enough_evidence"


def test_tier3_alone_is_never_enough():
    items = [ev("refutes", 3, url=f"https://blog{i}.example/a", text=f"Texte numéro {i} différent {i * 7}")
             for i in range(5)]
    assign_clusters(items)
    assert decide(items).rule_fired == "only_tier3_sources"


def test_qualifying_sources_that_disagree_are_conflicting():
    items = [ev("refutes", 1, kind="regulator_warning"),
             ev("supports", 2, kind="factcheck", url="https://www.francetvinfo.fr/x")]
    d = decide(items)
    assert (d.label, d.rule_fired) == ("conflicting", "qualifying_sources_disagree")


def test_misleading_factcheck_is_conflicting():
    d = decide([ev("mixed", 2, kind="factcheck", url="https://factuel.afp.com/x")])
    assert (d.label, d.rule_fired) == ("conflicting", "matched_factcheck_mixed")


def test_signals_and_excluded_sources_never_count():
    items = [ev("signal", 1, kind="regulator_warning"), ev("refutes", 4, kind="factcheck")]
    assert decide(items).rule_fired == "no_qualifying_evidence"


def test_tiers():
    tiers = TierList.load().with_excluded(["investpro-gains.com"])
    assert tiers.tier_of("https://www.amf-france.org/fr/x") == 1
    assert tiers.tier_of("https://www.economie.gouv.fr/dgccrf") == 1
    assert tiers.tier_of("https://factuel.afp.com/doc") == 2
    assert tiers.tier_of("https://notgouv.fr/x") == 3
    assert tiers.tier_of("https://investpro-gains.com/fr") == 4
    assert tiers.tier_of(None) == 3


def test_one_tier2_among_unknown_sites_is_named_as_such():
    items = [ev("supports", 2, url="https://thehill.com/a", text="He said it on air on Monday."),
             ev("supports", 3, url="https://blog.example/b", text="Another blog repeats the story.")]
    assign_clusters(items)
    assert decide(items).rule_fired == "single_tier2_source"


def test_us_sources_are_tiered():
    tiers = TierList.load()
    assert tiers.tier_of("https://www.sec.gov/litigation") == 1
    assert tiers.tier_of("https://www.michigan.gov/ag") == 1
    assert tiers.tier_of("https://thehill.com/policy/x") == 2
    assert tiers.tier_of("https://apnews.com/article/x") == 2
    assert tiers.tier_of("https://goverment.com/x") == 3
