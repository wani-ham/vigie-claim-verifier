# vigie-claim-verifier: suggest fact-check labels, with evidence

```bash
vigie-verify "https://www.youtube.com/shorts/VIDEO_ID"
```

One command runs the whole Vigie pipeline on a video: [video-to-context](https://github.com/wani-ham/youtube-shorts-to-text-context) makes a text record of it, [vigie-claims-extract](https://github.com/wani-ham/youtube-shorts-to-claims) finds its checkable claims, and this tool, for each claim, suggests one of four labels: **supported**, **refuted**, **not enough evidence** or **conflicting**. Each label comes with its evidence: the question asked, the answer, the exact quote, the URL and how reliable the source is. The verifier works the way fact-checkers do:

1. **Match first.** Look for an existing fact-check of the same claim.
2. **Primary sources second.** Check regulator warning lists, the advertiser's domain, and an outlet's own warnings.
3. **Web search last**, only for claims the first two leave unsettled, and only through a source-reliability filter.


## Example

A Fox News Short, [youtube.com/shorts/F3Ap9I1BWPY](https://www.youtube.com/shorts/F3Ap9I1BWPY), run with `gemma4:12b` on Ollama and Tavily for web search:

```bash
vigie-verify "https://www.youtube.com/shorts/F3Ap9I1BWPY"
```

Everything lands in `store/<media_id>/`: `record.json`, `claims.json`, `claim_list.md`, `verdicts.json` and `verdict_list.md`. Part of that `verdict_list.md`:

```markdown
## Account check

- **Result:** nothing found on the lists
- **Checked:** links and emails in the post caption, channel URL, channel name “Fox News”

## c4. Abdul El-Sayed tried to equate Canon Law with Sharia Law during an appearance on 'Jesse Watters Primetime.'

- **Suggested label:** not enough evidence (low confidence, rule `single_tier2_source`)
- **Route:** none (steps run: matching, web)
- **Model:** gemma4:12b, prompt web/1

**Evidence**

6. *supports*, tier 3, web: El-Sayed compared Sharia law to the canon law of the Catholic Church.
   (from the search engine's excerpt: the page itself could not be read)
   - Quote: “El-Sayed compared sharia law to canon law within the Catholic Church.”
   - Source: https://www.detroitnews.com/story/news/politics/2026/08/25/abdul-el-sayed-fox-news-sharia-law-... (detroitnews.com)
8. *supports*, tier 2, web: El-Sayed compared the practice of Sharia law to the practice of canon law,
   stating that neither should be pushed on others.
   - Quote: “Nobody is trying to push Sharia law on anyone else, just like, I hope, nobody is trying to push
     canon law on anybody else, because we live in an America where you should have the freedom of your religion."”
   - Source: https://thehill.com/homenews/campaign/6048221-el-sayed-watters-fox-news-clash (thehill.com, 2026-08-24)

**Notes**

- Pages not read: 103weup.com: HTTP 403; detroitnews.com: HTTP 402
```

What the example shows:

- **One command, four claims.** Claim extraction found two from the speech, one from the on-screen headline and one from the post caption. The whole run took about 6 minutes on a laptop with a local model.
- **The account is checked once.** The links in the full post caption, the channel and its name were matched against the AMF and I-SCAN lists, and nothing was found.
- **No fact-check covered this story, so the web was searched.** The model asked targeted questions ("Did Abdul El-Sayed appear on Jesse Watters Primetime?", "What did he say about canon law and Sharia law?"), and every quote was checked against its page. Blocked sites (The Detroit News answered 402) were read from the search engine's excerpt, and the evidence says so.
- **The rule, not the model, decides.** The Hill (tier 2) quotes him directly, but one tier 2 source is not enough, and The Detroit News is not on the tier list, so c4 stays at *not enough evidence* (`single_tier2_source`). Adding The Detroit News to `tiers.toml` would make it *supported*: whether it belongs there is an editorial call.

For what a refuted claim looks like, see the French scam-ad test sample (`tests/samples/fr_scam_ad.json`, with fixture data): its financial promise comes out *refuted* by `tier1_regulator_warning` (its domain is on the AMF blacklist), and its Macron endorsement *refuted* by `matched_factcheck`.

## Install

You need Python 3.12–3.14 and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/wani-ham/vigie-claim-verifier.git && cd vigie-claim-verifier
uv sync                 # verifier for claims.json and record files, regulator lists, Fact Check API
uv sync --extra embed   # also the local fact-check index (sentence-transformers, about 2 GB with torch)
uv sync --extra video   # also YouTube links (video-to-context: Whisper and video tools, about 5 GB)
```

`uv sync` installs `vigie-verify` inside the project's `.venv` only: run it as `uv run vigie-verify …` from this folder, or after `source .venv/bin/activate`. To have the command everywhere, install it as a tool (editable, so code changes apply without reinstalling):

```bash
uv tool install --editable ".[video,embed]"   # drop the extras you don't need
uv tool update-shell                          # once, if the shell can't find it
```

Each tool has its own environment: a video-to-context installed elsewhere on the machine is not seen by `vigie-verify`. If you have a checkout of it, add that instead of a second copy from PyPI (uv reuses its cached torch and Whisper, so this takes seconds):

```bash
uv tool install --editable ".[video]" --with-editable ../youtube-to-txt --force
```

`./data` (lists and index) and `./store` are relative to where you run it: run it from this folder, or set `VERIFIER_DATA_DIR` in `~/.vigie-claim-verifier/.env`.

The `video` extra needs **ffmpeg** (`brew install ffmpeg` on macOS). Its vision settings (`VISION_*`) are read from `./.env` or `~/.video-to-context/.env`, as in video-to-context itself.

Copy `.env.example` to `.env` (or to `~/.vigie-claim-verifier/.env`) and fill in what you have:

- **Models.** The pipeline calls a model at three steps, and each can use a different provider: Claude, or any OpenAI-compatible server (Gemini, OpenAI, Mistral, OpenRouter, Ollama on your own machine). `.env.example` has a ready-made block for each.

  | Step | Settings | Needed for |
  | --- | --- | --- |
  | Describe the video's frames (video-to-context) | `VISION_*` | YouTube links; optional (local OCR still reads on-screen text) |
  | Extract claims (vigie-claims-extract) | `CLAIMS_*` | links and records |
  | "Is this fact-check about this claim?" and web retrieval (this tool) | `VERIFY_*`, or `CLAIMS_*` when none is set | confirming matches, writing search questions, reading passages; without a model, candidates are listed but set no label |

  `ANTHROPIC_API_KEY` serves every step without a `*_BASE_URL`. `~/.vigie-claims-extract/.env` and `~/.video-to-context/.env` are read too, so existing setups work as they are. Each run prints the models it uses, and `verdicts.json` records the verify model per claim.
- **`GOOGLE_FACTCHECK_API_KEY`**, for the Google Fact Check Tools API.
- **`WEB_SEARCH_PROVIDER`** (`brave`, `serper` or `tavily`) and **`WEB_SEARCH_API_KEY`**, for web retrieval. Tavily is the best fit: it also returns page text, which matters because many news sites refuse automated readers.

Each of these is optional. Without one, the step it serves is skipped, and `verdict_list.md` says which under "Run warnings".

## Usage

```bash
vigie-verify lists update     # download today's AMF blacklists (open data, about 3,500 entries)
vigie-verify index ingest     # read French fact-checkers' RSS feeds into the local index (embed extra)

vigie-verify "https://www.youtube.com/shorts/VIDEO_ID"   # video -> record -> claims -> verdicts
vigie-verify store/<media_id>/record.json                 # record -> claims -> verdicts
vigie-verify store/<media_id>/claims.json                 # claims -> verdicts
vigie-verify claims.json --offline                        # no network while verifying
vigie-verify claims.json --no-model                       # no model calls while verifying
vigie-verify index stats && vigie-verify lists stats
```

Everything lands in `store/<media_id>/` (set `--store` to change it): `record.json`, `claims.json`, `claim_list.md`, `verdicts.json` and `verdict_list.md`. A second run reuses the record and the claims and only verifies again; `--force` processes the video and extracts the claims again. `--no-implicit` and `--max-claims` are passed to claim extraction.

`index/` and `lists/` are kept in `./data` (set `--data` or `VERIFIER_DATA_DIR` to change it). Run `lists update` and `index ingest` daily, for example from cron.

The command exits with `0` when every step succeeded, `1` when a step failed but the result was written (errors are listed in it), and `2` for bad input or settings.

## How it works

Each claim takes the steps for its `claim_type`, cheapest decisive step first, and **stops at the first step whose evidence passes the rule**:

| claim_type | Steps |
| --- | --- |
| financial_promise | regulator lists → domain age → matching → web |
| endorsement, impersonation | matching → denials → web |
| event, statistic, statement_attribution, definition_or_fact | matching → web |
| prediction, other | matching |

Claims marked `checkable: false` at extraction are listed as skipped.

**Account check.** Once per video, whatever its claims, the verifier also checks who posted or paid for it against the regulator lists:

- every link and email address in the **whole post caption**, read from `record.json` next to `claims.json` (claims.json keeps only 500 characters after the caption's lead, and scam posts tend to put their links at the end);
- the **channel URL**;
- the **sponsor** and **channel names**, by name only. A name match is a signal for the reviewer, never a finding on its own.

An exact link or address match is reported as `account.listed: true`, and it also counts as evidence for the video's `financial_promise` claims. The sponsor and advertiser ID are filled only for ads, when they are passed to video-to-context (`--sponsor`, `--advertiser-id`): a YouTube link alone does not give them. Fields that an older `claims.json` lacks are taken from its `record.json`.

| Step | What it does |
| --- | --- |
| **matching** | Searches the Google Fact Check Tools API with the claim in its own language and in English, and the local index of French fact-checks (Les Décodeurs, CheckNews, franceinfo Vrai ou faux). Ranks candidates by embedding similarity, then asks the model, for the top 3 only, whether the article checks this claim. The model must quote the article: a quote not found in the article text drops the match. The stance comes from the fact-check's own rating ("Faux", "Trompeur", "Mostly false" and so on) and falls back to the model's reading only when there is no rating. |
| **regulator lists** | Domains, email addresses and names in the claim, the video's on-screen text and the whole post caption, matched against the AMF blacklists and any I-SCAN CSV. Matching is strict: a domain entry matches its registrable domain, a URL entry only its path, an email entry only that address (the AMF lists scam addresses on gmail.com, so the provider itself proves nothing). A name match without a domain is a signal for the reviewer, never a label. |
| **domain age** | The registration date of the domains the video shows, from RDAP. This is a signal only. |
| **denials** | Outlet warnings you add by hand to `sources/outlet_warnings.toml` (tier 1), plus fact-checks found by searching "{name} arnaque / deepfake / scam". |
| **web** | Only when the steps before it leave the claim unsettled, and only with `WEB_SEARCH_PROVIDER` set. The model writes 2 to 3 targeted questions with search queries ("Has Emmanuel Macron publicly endorsed InvestPro?", not the claim repeated). Results on excluded sites (tier 4: the video's own, blacklisted) and social platforms are dropped; up to 8 pages are fetched, best tiers first, and stripped to the article body. Passages are ranked per question by embedding similarity, and one model call per question marks each passage supports, refutes or irrelevant, quoting its sentence: a quote not in the passage is rejected. When a site refuses automated readers (Le Monde and Libération do), the provider's page extract or the result's excerpt is used, and the evidence says so. |

### Source tiers

| Tier | What | Use |
| --- | --- | --- |
| 1 | Regulators, official records, the institution itself (`amf-france.org`, `*.gouv.fr`, `europa.eu`, every `*.gov`, `finra.org`…) | Settles a claim alone |
| 2 | Fact-checkers and established news, French and US (`afp.com`, `lemonde.fr`, `francetvinfo.fr`, `apnews.com`, `nytimes.com`, `wsj.com`, `thehill.com`…) | A matched fact-check settles; otherwise two independent sources needed |
| 3 | Anything not listed | Context only, never enough |
| 4 | The video's own domains and any domain on a regulator list | Dropped before the model sees it |

The list is in `vigie_claim_verifier/sources/tiers.toml`. It was picked by hand: review it before relying on it. Its US part keeps national news organisations with a published corrections policy and leaves out outlets mainly of opinion or advocacy, left or right; that line is an editorial choice, so change it to your newsroom's. Point `VERIFIER_TIERS` at your own copy to keep it across updates.

### The rule

- **Refuted / supported:** a matched fact-check from a tier 1 or 2 publisher, or one tier 1 source, or two *independent* tier 2 sources. Copies of one press release, or two articles from one publisher, count once.
- **Conflicting:** qualifying sources disagree, or a matched fact-check rates the claim misleading or partly true.
- **Not enough evidence:** anything else: one tier 2 source alone (`single_tier2_source`), only tier 3 sources (`only_tier3_sources`), or nothing that qualifies (`no_qualifying_evidence`).

`rule_fired` records which case applied. Confidence is rule-based for now: high for tier 1 or a matched fact-check, medium for two tier 2 sources. It will be calibrated once a labelled set of ads exists.

## Output: `verdicts.json`

Schema `verdict-set/1`: `media_id` and `source` (copied from `claims.json`, with video, channel and advertiser IDs), `account` (`checked`, `listed`, `evidence`, `notes`), `verdicts`, `skipped`, `warnings` (missing keys or lists) and `errors`. Each verdict has `claim_id`, `claim_uid`, `route` (the step that settled it: `matching`, `lookup`, `web`, or `none`), `steps_run`, `suggested_label`, `rule_fired`, `confidence`, `evidence[]`, `model` and `prompt_version` (every model and prompt that produced its evidence, such as `same-claim/1, web/1`) and `notes`. Each evidence item has `kind` (`factcheck`, `regulator_warning`, `outlet_warning`, `domain_signal`, `web`), `question`, `answer`, `quote`, `url`, `publisher`, `published`, `tier`, `stance` (`supports`, `refutes`, `mixed`, `signal`) and `rating`.

`verdict_list.md` shows the same, for a reviewer: run warnings, the account check, then each claim with its suggested label, rule, steps and evidence with quotes and links.

## Sources and their limits

- **AMF blacklists:** open data on [data.gouv.fr](https://www.data.gouv.fr/datasets/listes-noires-des-entites-non-autorisees-a-proposer-des-produits-ou-services-financiers-en-france), updated daily. The file URL changes every day, so `lists update` finds it through the data.gouv API.
- **IOSCO I-SCAN:** its site refuses automated downloads. Download the CSV export by hand from [iosco.org/i-scan](https://www.iosco.org/i-scan/) and save it as `data/lists/iscan.csv` (about 48,000 warnings from 83 regulators). The evidence cites the issuing regulator and its own warning page (`nca_url`). Each regulator's own domain is worked out from where its warning pages live and is never treated as blacklisted: impersonation warnings name the real regulator's site, and some regulators put their own page in the entity's URL column. Shared platforms (Facebook, LINE, the App Store…) are never matched as a whole domain.
- **AFP Factuel:** refuses automated clients, so it is not in the RSS list. Its fact-checks still come through the Fact Check API, which carries ClaimReview markup. Since Google stopped showing ClaimReview snippets in June 2025, expect thinner coverage of new fact-checks.
- **RSS feeds:** Les Décodeurs publishes more than fact-checks, and feeds carry only a title and a summary. A match is judged on that text alone. The feeds carry only recent articles, so the index grows only as `index ingest` keeps running.
- **Web pages:** many news sites refuse automated readers (Le Monde answers 402, Libération and the Washington Times 403). Their text then comes from the search provider's extract or the result's excerpt, and the evidence says so. PDFs are not read.
- **Tier list:** hand-picked, French and US only. A source from elsewhere is tier 3 and cannot settle a claim, however reliable it is: add it to `tiers.toml` (or your own copy) when it matters.
- **Model quality:** reading passages is the hardest model step. With a small local model (`gemma4:12b`), near-identical passages were sometimes judged differently; the tier rule kept that from setting a label, but a stronger `VERIFY_*` model reads passages more consistently.
- **Time:** with a local model, web retrieval costs up to four model calls per unsettled claim (questions, then up to three readings): about 6 minutes for a four-claim video on Ollama.

## Not built yet

Lateral reading of unknown (tier 3) sites, Google Ads Transparency lookups (the advertiser's verified name, location and other ads), the image route (`claims:imageSearch`), a pgvector store, and confidence calibration on hand-labelled ads.

## Development

```bash
uv sync --extra dev
uv run pytest
```

The tests need no network, key or model download: they use a fake model, a fake embedder, a fake search engine with fake pages, recorded API responses, and small AMF and I-SCAN excerpts. They never read your `.env` files.
