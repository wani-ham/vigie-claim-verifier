"""Run each claim down its routes, stopping at the first one whose evidence passes the rule."""

from dataclasses import dataclass, field
from datetime import date

import httpx
from vigie_claims_extract.llm import ExtractionError, StructuredLLM
from vigie_claims_extract.models import Claim, ClaimSet

from . import __version__
from .errors import VerifierError
from .lookups.denials import OutletWarning, denial_queries, matching_warnings
from .lookups.domain import age_sentence, registration_date
from .lookups.lists import EMAIL_RE, ListMatch, RegulatorLists, find_domains, registrable
from .match import PROMPT_VERSION as MATCH_PROMPT
from .match import Matcher
from .web.retrieve import PROMPT_VERSION as WEB_PROMPT
from .web.retrieve import WebRetriever
from .models import AccountCheck, Evidence, SkippedClaim, Verdict, VerdictSet
from .route import STEP_ROUTE, skip_reason, steps_for
from .rules import assign_clusters, decide
from .tiers import TierList

MAX_DOMAINS_CHECKED = 3


@dataclass
class StepResult:
    evidence: list[Evidence] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    used_model: bool = False
    prompt: str | None = None  # which prompt the model was called with, when it was
    model: str | None = None


@dataclass
class RunContext:
    """What one claims.json gives every claim: the video's text, domains and dates."""

    claim_set: ClaimSet
    tiers: TierList
    record_text: str      # what can be quoted, plus the account text below
    account_text: str     # the whole post caption and the channel URL
    reference_date: date
    reference_label: str


class Verifier:
    def __init__(
        self,
        tiers: TierList,
        matcher: Matcher | None = None,
        lists: RegulatorLists | None = None,
        warnings: list[OutletWarning] | None = None,
        client: httpx.Client | None = None,
        today: date | None = None,
        web: WebRetriever | None = None,
    ):
        self.tiers = tiers
        self.matcher = matcher or Matcher()
        self.lists = lists
        self.outlet_warnings = warnings or []
        self.client = client
        self.today = today or date.today()
        self.web = web

    @property
    def llm(self) -> StructuredLLM | None:
        return self.matcher.llm

    # --- set-up -----------------------------------------------------------------------

    def setup_warnings(self) -> list[str]:
        m = self.matcher
        out = []
        if m.llm is None:
            out.append("No model is configured: fact-check candidates are listed as unconfirmed "
                       "signals and cannot set a label.")
        if m.api is None:
            out.append("GOOGLE_FACTCHECK_API_KEY is not set: the Fact Check Tools API was not searched.")
        if m.embedder is None:
            out.append("sentence-transformers is not installed: the local fact-check index was not "
                       "searched, and candidates were ranked by shared words.")
        elif m.index is None or len(m.index) == 0:
            out.append("The local fact-check index is empty: run `vigie-verify index ingest`.")
        if self.lists is None or len(self.lists) == 0:
            out.append("No regulator lists are loaded: run `vigie-verify lists update`.")
        if self.client is None:
            out.append("Network lookups are off: domain registration dates and the web were not checked.")
        elif self.web is None:
            out.append("No web search provider is configured (WEB_SEARCH_PROVIDER): claims that "
                       "matching and lookups left unsettled were not searched on the web.")
        return out

    @staticmethod
    def _account_text(claim_set: ClaimSet, full_caption: str | None) -> str:
        """The post caption in full when the record gives it, else its lead and the
        boilerplate vigie-claims set aside (cut at 500 characters), and the channel URL."""
        parts = [full_caption] if full_caption else (
            [u.text for u in claim_set.units if u.source == "post_caption"]
            + [d.text for d in claim_set.dropped_text if d.source == "post_caption"])
        parts.append(claim_set.source.channel_url or "")
        return "\n".join(p for p in parts if p)

    def _context(self, claim_set: ClaimSet, full_caption: str | None = None) -> RunContext:
        account_text = self._account_text(claim_set, full_caption)
        record_text = "\n".join([u.text for u in claim_set.units] + [account_text])
        own = {registrable(host) for host, _ in find_domains(record_text)}
        blacklisted = self.lists.blacklisted_domains() if self.lists else set()
        # A tier 1 or 2 domain on a list is a list error (an impersonation warning naming
        # the real site): keep it usable as evidence.
        blacklisted = {d for d in blacklisted if self.tiers.tier_of(d) not in (1, 2)}
        published = (claim_set.source.published or "")[:10]
        try:
            reference, label = date.fromisoformat(published), "the video was published"
        except ValueError:
            reference, label = self.today, "this check"
        return RunContext(claim_set, self.tiers.with_excluded(own | blacklisted),
                          record_text, account_text, reference, label)

    # --- steps ------------------------------------------------------------------------

    @staticmethod
    def _claim_text(claim: Claim, ctx: RunContext, with_record: bool) -> str:
        parts = [claim.text, claim.text_en, claim.quote or ""]
        if with_record:  # a scam ad's landing page is often on screen, not in the claim
            parts.append(ctx.record_text)
        return "\n".join(parts)

    def step_regulator_lists(self, claim: Claim, ctx: RunContext) -> StepResult:
        result = StepResult()
        if not self.lists or len(self.lists) == 0:
            result.notes.append("Regulator lists not loaded.")
            return result
        text = self._claim_text(claim, ctx, with_record=True)
        matches = self._text_matches(text)
        for entity in claim.entities:
            if entity.type in ("organization", "product", "other"):
                matches += self.lists.match_name(entity.name)
        result.evidence = self._list_evidence(matches)
        return result

    def _text_matches(self, text: str) -> list[ListMatch]:
        matches = []
        for host, path in find_domains(text):
            matches += self.lists.match_url(host, path)
        for address in EMAIL_RE.findall(text):
            matches += self.lists.match_email(address)
        return matches

    @staticmethod
    def _list_evidence(matches: list[ListMatch], where: str = "") -> list[Evidence]:
        """One evidence item per distinct match. Only exact matches can count toward a label."""
        evidence, seen = [], set()
        for m in matches:
            key = (m.entry.raw, m.found, m.strength)
            if key in seen:
                continue
            seen.add(key)
            e = m.entry
            listed = f", listed {e.listed}" if e.listed else ""
            category = f" ({e.category.replace('_', ' ')}{listed})" if e.category else listed
            what = (f"{e.regulator} lists “{e.raw}”{category} among entities not "
                    "authorised to offer financial products or services in France."
                    if e.regulator == "AMF" else
                    f"{e.regulator} lists “{e.raw}”{category} in a regulator warning.")
            if m.strength != "exact":
                basis = "the same host but not the listed page" if m.strength == "host_only" else "name only"
                what = f"Possible match on {basis}, to check by hand: {what}"
            evidence.append(Evidence(
                kind="regulator_warning",
                question=f"Is “{m.found}”{where} on a regulator's warning list?",
                answer=what, quote=e.raw, url=e.list_url, publisher=e.regulator,
                published=e.listed, tier=1,
                stance="refutes" if m.strength == "exact" else "signal",
            ))
        return evidence

    def check_account(self, ctx: RunContext) -> AccountCheck:
        """Sponsor, uploader, channel and post links of the video, against the lists."""
        source = ctx.claim_set.source
        check = AccountCheck()
        if not self.lists or len(self.lists) == 0:
            check.notes.append("Regulator lists not loaded.")
            return check
        if ctx.account_text.strip() != (source.channel_url or "").strip():
            check.checked.append("links and emails in the post caption")
        if source.channel_url:
            check.checked.append("channel URL")
        evidence = self._list_evidence(self._text_matches(ctx.account_text), " (in the post)")
        for role, name in (("sponsor", source.sponsor), ("channel", source.uploader)):
            if name:
                check.checked.append(f"{role} name “{name}”")
                evidence += self._list_evidence(self.lists.match_name(name), f" (the {role})")
        if not source.sponsor and not source.advertiser_id:
            check.notes.append("No sponsor or advertiser ID in the record (normal for a video "
                               "that is not an ad; for an ad, pass --sponsor and --advertiser-id "
                               "to video-to-context).")
        check.evidence = evidence
        check.listed = any(e.stance == "refutes" for e in evidence)
        return check

    def step_domain_age(self, claim: Claim, ctx: RunContext) -> StepResult:
        result = StepResult()
        if self.client is None:
            return result
        domains = list(dict.fromkeys(
            registrable(host) for host, _ in find_domains(self._claim_text(claim, ctx, True))
        ))[:MAX_DOMAINS_CHECKED]
        for domain in domains:
            try:
                registered = registration_date(self.client, domain)
            except VerifierError as exc:
                if exc.code == "http_status" and "HTTP 404" in exc.message:
                    result.notes.append(f"No RDAP record for {domain}: not registered, or its "
                                        "registry does not publish RDAP.")
                else:
                    result.errors.append(str(exc))
                continue
            if registered is None:
                result.notes.append(f"RDAP gives no registration date for {domain}.")
                continue
            result.evidence.append(Evidence(
                kind="domain_signal", question=f"How old is {domain}?",
                answer=age_sentence(domain, registered, ctx.reference_date, ctx.reference_label),
                url=f"https://rdap.org/domain/{domain}", publisher="RDAP",
                tier=3, stance="signal",
            ))
        return result

    def _run_matcher(self, claim, ctx, queries, question, accept_pattern=False) -> StepResult:
        found = self.matcher.match(claim, queries, ctx.tiers, question, accept_pattern)
        used = found.used_model and self.matcher.llm is not None
        return StepResult(found.evidence, found.notes, found.errors, found.used_model,
                          MATCH_PROMPT if used else None, self.matcher.llm.model if used else None)

    def step_matching(self, claim: Claim, ctx: RunContext) -> StepResult:
        queries = [(claim.text, claim.language)]
        if claim.text_en.strip() and claim.text_en.strip() != claim.text.strip():
            queries.append((claim.text_en, "en"))
        return self._run_matcher(claim, ctx, queries,
                                 "Has a fact-checker already checked this claim?")

    def step_denials(self, claim: Claim, ctx: RunContext) -> StepResult:
        result = StepResult()
        for w in matching_warnings(claim, self.outlet_warnings):
            result.evidence.append(Evidence(
                kind="outlet_warning",
                question=f"Has {w.name} said that content using its name is not its own?",
                answer=f"{w.name} states on its own site that this kind of content is not its own.",
                quote=w.statement, url=w.url, publisher=w.name, published=w.published,
                tier=1, stance="refutes",
            ))
        queries = denial_queries(claim)
        if queries:
            found = self._run_matcher(claim, ctx, queries,
                                      "Has a fact-checker reported this as a scam or a deepfake?",
                                      accept_pattern=True)
            result.evidence += found.evidence
            result.notes += found.notes
            result.errors += found.errors
            result.used_model = found.used_model
            result.prompt = found.prompt
            result.model = found.model
        return result

    def step_web(self, claim: Claim, ctx: RunContext) -> StepResult:
        if self.web is None:
            return StepResult(notes=["Web retrieval was skipped: no search provider configured."])
        found = self.web.run(claim, ctx.tiers)
        used = found.used_model and self.web.llm is not None
        return StepResult(found.evidence, found.notes, found.errors, found.used_model,
                          WEB_PROMPT if used else None, self.web.llm.model if used else None)

    # --- run --------------------------------------------------------------------------

    def verify_claim(self, claim: Claim, ctx: RunContext, errors: list[str]) -> Verdict:
        evidence: list[Evidence] = []
        notes: list[str] = []
        steps_run: list[str] = []
        route, prompts, models = "none", [], []
        for step in steps_for(claim):
            steps_run.append(step)
            try:
                result = getattr(self, f"step_{step}")(claim, ctx)
            except (VerifierError, ExtractionError) as exc:
                errors.append(f"{claim.claim_id} {step}: {exc.code}: {exc.message}")
                continue
            evidence += result.evidence
            notes += result.notes
            errors += [f"{claim.claim_id} {step}: {e}" for e in result.errors]
            if result.prompt:
                prompts.append(result.prompt)
            if result.model:
                models.append(result.model)
            assign_clusters(evidence)
            if decide(evidence).label != "not_enough_evidence":
                route = STEP_ROUTE[step]
                break
        decision = decide(evidence)
        return Verdict(
            claim_id=claim.claim_id, claim_uid=claim.claim_uid, claim_text_en=claim.text_en,
            route=route, steps_run=steps_run, suggested_label=decision.label,
            rule_fired=decision.rule_fired, confidence=decision.confidence, evidence=evidence,
            model=", ".join(dict.fromkeys(models)) or None,
            prompt_version=", ".join(dict.fromkeys(prompts)) or None,
            notes=list(dict.fromkeys(notes)),
        )

    def verify(self, claim_set: ClaimSet, claims_file: str | None = None,
               full_caption: str | None = None) -> VerdictSet:
        """Verify every claim. full_caption is the post caption from record.json, which
        claims.json keeps only in part."""
        out = VerdictSet(
            verifier_version=__version__, claims_file=claims_file, media_id=claim_set.media_id,
            source=claim_set.source, warnings=self.setup_warnings(),
        )
        if claim_set.errors:
            out.warnings.append(f"Claim extraction reported {len(claim_set.errors)} error(s); "
                                "some claims may be missing.")
        ctx = self._context(claim_set, full_caption)
        out.account = self.check_account(ctx)
        for claim in claim_set.claims:
            reason = skip_reason(claim)
            if reason:
                out.skipped.append(SkippedClaim(claim_id=claim.claim_id, reason=reason))
                continue
            out.verdicts.append(self.verify_claim(claim, ctx, out.errors))
        return out
