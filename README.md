# vigie-claim-verifier: suggest fact-check labels, with evidence

Takes the `claims.json` written by [vigie-claims-extract](https://github.com/wani-ham/youtube-shorts-to-claims) and, for each claim, suggests one of four labels: **supported**, **refuted**, **not enough evidence** or **conflicting**. Each label comes with its evidence: the question asked, the answer, the exact quote, the URL and how reliable the source is. The verifier works the way fact-checkers do:

1. **Match first.** Look for an existing fact-check of the same claim.
2. **Primary sources second.** Check regulator warning lists, the advertiser's domain, and an outlet's own warnings.
3. **Web search last.** Not enabled yet.

Code, not the model, decides whether the evidence is strong enough. The model only answers a narrow question: "is this fact-check about this claim?". **A label is a suggestion: a person makes the call.**

## Example

A French scam ad (the test sample `tests/samples/fr_scam_ad.json`) gives this in `verdict_list.md`:

```markdown
## c1. InvestPro lets users earn 2,400 euros a week.

- **Suggested label:** refuted (high confidence, rule `tier1_regulator_warning`)
- **Route:** lookup (steps run: regulator_lists)

1. *refutes*, tier 1, regulator_warning: AMF lists “investpro-gains.com” (Crypto-actifs, listed 2026-11-02)
   among entities not authorised to offer financial products or services in France.

## c2. Emmanuel Macron recommends the investment platform InvestPro.

- **Suggested label:** refuted (high confidence, rule `matched_factcheck`)
- **Route:** matching (steps run: matching)

1. *refutes*, tier 2, factcheck: AFP Factuel: The article says these ads are fabricated. Rated “Faux”.
   - Quote: “Non, Emmanuel Macron ne recommande pas de plateforme d'investissement”
```

The domain, the AMF entry and the AFP article in this sample are test fixtures, not real records.

## Install

You need Python 3.12–3.14 and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/wani-ham/vigie-claim-verifier.git && cd vigie-claim-verifier
uv sync                 # verifier, regulator lists, Fact Check API
uv sync --extra embed   # also the local fact-check index (sentence-transformers, about 2 GB with torch)
```

It needs `vigie-claims-extract` 0.2.0 or later (from PyPI), for the stable source IDs.

Copy `.env.example` to `.env` (or to `~/.vigie-claim-verifier/.env`) and fill in what you have:

- **A model**, for the "same claim?" check. It uses the same settings as vigie-claims-extract: `ANTHROPIC_API_KEY`, or `CLAIMS_BASE_URL` plus `CLAIMS_MODEL` for any OpenAI-compatible server. Without one, fact-check candidates are listed but cannot set a label.
- **`GOOGLE_FACTCHECK_API_KEY`**, for the Google Fact Check Tools API.

## Usage

```bash
vigie-verify lists update     # download today's AMF blacklists (open data, about 3,500 entries)
vigie-verify index ingest     # read French fact-checkers' RSS feeds into the local index (embed extra)

vigie-verify store/<media_id>/claims.json          # writes verdicts.json and verdict_list.md next to it
vigie-verify claims.json --offline                 # no network: local index and lists only
vigie-verify claims.json --no-model                # no model calls
vigie-verify index stats && vigie-verify lists stats
```

`index/` and `lists/` are kept in `./data` (set `--data` or `VERIFIER_DATA_DIR` to change it). Run `lists update` and `index ingest` daily, for example from cron.

The command exits with `0` when every step succeeded, `1` when a step failed but the result was written (errors are listed in it), and `2` for bad input or settings.

## How it works

Each claim takes the steps for its `claim_type`, cheapest decisive step first, and **stops at the first step whose evidence passes the rule**:

| claim_type | Steps |
| --- | --- |
| financial_promise | regulator lists → domain age → matching |
| endorsement, impersonation | matching → denials |
| event, statistic, statement_attribution, definition_or_fact | matching → web (not enabled yet) |
| prediction, other | matching |

Claims marked `checkable: false` at extraction are listed as skipped.

| Step | What it does |
| --- | --- |
| **matching** | Searches the Google Fact Check Tools API with the claim in its own language and in English, and the local index of French fact-checks (Les Décodeurs, CheckNews, franceinfo Vrai ou faux). Ranks candidates by embedding similarity, then asks the model, for the top 3 only, whether the article checks this claim. The model must quote the article: a quote not found in the article text drops the match. The stance comes from the fact-check's own rating ("Faux", "Trompeur", "Mostly false" and so on) and falls back to the model's reading only when there is no rating. |
| **regulator lists** | Domains, email addresses and names in the claim and the video's on-screen text, matched against the AMF blacklists and any I-SCAN CSV. Matching is strict: a domain entry matches its registrable domain, a URL entry only its path, an email entry only that address (the AMF lists scam addresses on gmail.com, so the provider itself proves nothing). A name match without a domain is a signal for the reviewer, never a label. |
| **domain age** | The registration date of the domains the video shows, from RDAP. This is a signal only. |
| **denials** | Outlet warnings you add by hand to `sources/outlet_warnings.toml` (tier 1), plus fact-checks found by searching "{name} arnaque / deepfake / scam". Searching the person's own accounts needs web retrieval, which is not enabled. |

### Source tiers

| Tier | What | Use |
| --- | --- | --- |
| 1 | Regulators, official records, the institution itself (`amf-france.org`, `*.gouv.fr`, `europa.eu`…) | Settles a claim alone |
| 2 | Fact-checkers and established news (`afp.com`, `lemonde.fr`, `francetvinfo.fr`…) | A matched fact-check settles; otherwise two independent sources needed |
| 3 | Anything not listed | Context only, never enough |
| 4 | The video's own domains and any domain on a regulator list | Dropped before the model sees it |

The list is in `vigie_claim_verifier/sources/tiers.toml`. It was picked by hand: review it before relying on it.

### The rule

- **Refuted / supported:** a matched fact-check from a tier 1 or 2 publisher, or one tier 1 source, or two *independent* tier 2 sources. Copies of one press release, or two articles from one publisher, count once.
- **Conflicting:** qualifying sources disagree, or a matched fact-check rates the claim misleading or partly true.
- **Not enough evidence:** anything else, including when only tier 3 sources speak.

`rule_fired` records which case applied. Confidence is rule-based for now: high for tier 1 or a matched fact-check, medium for two tier 2 sources. It will be calibrated once a labelled set of ads exists.

## Output: `verdicts.json`

Schema `verdict-set/1`: `media_id` and `source` (copied from `claims.json`, with video, channel and advertiser IDs), `verdicts`, `skipped`, `warnings` (missing keys or lists) and `errors`. Each verdict has `claim_id`, `claim_uid`, `route` (`matching`, `lookup` or `none`), `steps_run`, `suggested_label`, `rule_fired`, `confidence`, `evidence[]`, `model`, `prompt_version` and `notes`. Each evidence item has `kind`, `question`, `answer`, `quote`, `url`, `publisher`, `published`, `tier`, `stance` (`supports`, `refutes`, `mixed`, `signal`) and `rating`.

## Sources and their limits

- **AMF blacklists:** open data on [data.gouv.fr](https://www.data.gouv.fr/datasets/listes-noires-des-entites-non-autorisees-a-proposer-des-produits-ou-services-financiers-en-france), updated daily. The file URL changes every day, so `lists update` finds it through the data.gouv API.
- **IOSCO I-SCAN:** its site refuses automated downloads. Download the CSV by hand from [iosco.org/i-scan](https://www.iosco.org/i-scan/) and save it as `data/lists/iscan.csv`. Its columns are detected from their headers. That loader was tested on a made-up CSV only, so check it on a real export.
- **AFP Factuel:** refuses automated clients, so it is not in the RSS list. Its fact-checks still come through the Fact Check API, which carries ClaimReview markup. Since Google stopped showing ClaimReview snippets in June 2025, expect thinner coverage of new fact-checks.
- **RSS feeds:** Les Décodeurs publishes more than fact-checks, and feeds carry only a title and a summary. A match is judged on that text alone.

## Not built yet

Web retrieval (route 3), Google Ads Transparency lookups, the image route (`claims:imageSearch`), a pgvector store, and confidence calibration on hand-labelled ads.

## Development

```bash
uv sync --extra dev
uv run pytest
```

The tests need no network, key or model download: they use a fake model, a fake embedder, recorded API responses and a small AMF excerpt.
