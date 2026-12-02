"""Command line.

  vigie-verify "https://www.youtube.com/shorts/VIDEO_ID"   # video -> record -> claims -> verdicts
  vigie-verify store/<media_id>/record.json                 # record -> claims -> verdicts
  vigie-verify claims.json [-o verdicts.json] [--offline]   # claims -> verdicts
  vigie-verify index ingest
  vigie-verify lists update
"""

import argparse
import os
import sys
from pathlib import Path

from pydantic import ValidationError
from vigie_claims_extract.llm import ExtractionError, llm_from_env
from vigie_claims_extract.video import is_link

from .embed import embedder_from_env
from .errors import VerifierError
from .factcheck_api import api_from_env
from .index import LocalIndex
from .llm import verify_llm_from_env
from .ingest import ingest_feeds, load_feeds
from .lookups.denials import load_warnings
from .lookups.lists import RegulatorLists, update_amf
from .match import Matcher
from .net import make_client
from .pipeline import claims_from_input, fill_source_from_record, full_caption, needs_extraction
from .report import LIST_NAME, verdict_list
from .tiers import TierList
from .verify import Verifier
from .web.retrieve import WebRetriever
from .web.search import search_from_env

SETTINGS_DIR = Path.home() / ".vigie-claim-verifier"
EXTRACT_SETTINGS_DIR = Path.home() / ".vigie-claims-extract"


def load_settings() -> None:
    """Read ./.env, then ~/.vigie-claim-verifier/.env, then ~/.vigie-claims-extract/.env.

    The first file that sets a value wins, and real environment variables always win.
    """
    from dotenv import load_dotenv

    load_dotenv(Path.cwd() / ".env")
    load_dotenv(SETTINGS_DIR / ".env")
    load_dotenv(EXTRACT_SETTINGS_DIR / ".env")


def data_dir(arg: str | None) -> Path:
    return Path(arg or os.environ.get("VERIFIER_DATA_DIR", "").strip() or "data")


def _index_path(data: Path) -> Path:
    return data / "index" / "factchecks.sqlite"


def _build_verifier(args, llm, client) -> Verifier:
    """Load every source before any long step, so bad settings fail fast."""
    data = data_dir(args.data)
    try:
        tiers = TierList.load()
        warnings = load_warnings()
        lists = RegulatorLists.load(data / "lists")
    except (OSError, ValueError) as exc:
        raise VerifierError("sources_unreadable", f"could not load sources: {exc}") from exc
    embedder = embedder_from_env()
    index = LocalIndex(_index_path(data)) if embedder and _index_path(data).exists() else None
    if index is not None and index.embed_model not in (None, embedder.name):
        raise VerifierError("index_model_mismatch",
                            f"the index was built with {index.embed_model}, not {embedder.name}; "
                            "set VERIFIER_EMBED_MODEL or rebuild it")
    matcher = Matcher(llm=llm, embedder=embedder, index=index,
                      api=api_from_env(client) if client else None)
    search = search_from_env(client) if client else None
    web = WebRetriever(llm, search, client, embedder) if search else None
    return Verifier(tiers, matcher, lists, warnings, client, web=web)


def _models_line(source: str, extract_llm, verify_llm) -> str:
    parts = []
    if is_link(source):
        vision = os.environ.get("VISION_MODEL", "").strip()
        parts.append(f"vision {vision or ('claude-haiku-5-5' if os.environ.get('ANTHROPIC_API_KEY') else 'none (OCR only)')}")
    if extract_llm is not None:
        parts.append(f"claims {extract_llm.model}")
    parts.append(f"verify {verify_llm.model if verify_llm else 'none'}")
    return "models: " + ", ".join(parts)


def cmd_verify(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="vigie-verify",
        description="Suggest a label, with evidence, for each claim of a video. Give a YouTube "
                    "link, a video-to-context record, or a claims.json: the missing steps are run "
                    "first. Also: `vigie-verify index ingest`, `vigie-verify lists update`.",
    )
    parser.add_argument("input", help="YouTube link, record.json / record.md, or claims.json")
    parser.add_argument("-o", "--out", help="where to write verdicts.json (default: next to claims.json)")
    parser.add_argument("--data", help="folder with index/ and lists/ (default: $VERIFIER_DATA_DIR or ./data)")
    parser.add_argument("--offline", action="store_true",
                        help="no network calls while verifying: local index and lists only")
    parser.add_argument("--no-model", action="store_true",
                        help="no model calls while verifying: fact-check candidates are listed, not "
                             "confirmed (a link or record still needs a model for extraction)")
    extraction = parser.add_argument_group("for a link or a record")
    extraction.add_argument("--store", default="store",
                            help="where video records are kept (default: store)")
    extraction.add_argument("--force", action="store_true",
                            help="process the video and extract claims again instead of reusing them")
    extraction.add_argument("--no-implicit", action="store_true", help="skip implicit claims")
    extraction.add_argument("--max-claims", type=int, default=10)
    args = parser.parse_args(argv)
    load_settings()

    extracting = needs_extraction(args.input)
    extract_llm = verify_llm = None
    if extracting:  # CLAIMS_* settings
        try:
            extract_llm = llm_from_env()
        except ExtractionError as exc:
            # Fail before a video download; a record may already have its claims.json.
            if is_link(args.input) or exc.code != "llm_not_configured":
                print(f"error: claim extraction model: {exc.code}: {exc.message}", file=sys.stderr)
                return 2
    if not args.no_model:  # VERIFY_* settings, or CLAIMS_* when none is set
        try:
            verify_llm = verify_llm_from_env()
        except ExtractionError as exc:
            if exc.code != "llm_not_configured":
                print(f"error: verification model: {exc.code}: {exc.message}", file=sys.stderr)
                return 2

    print(_models_line(args.input, extract_llm, verify_llm), file=sys.stderr)

    client = None if args.offline else make_client()
    try:
        verifier = _build_verifier(args, verify_llm, client)
        claim_set, claims_path = claims_from_input(
            args.input, extract_llm, store=args.store, force=args.force,
            implicit=not args.no_implicit, max_claims=args.max_claims)
        fill_source_from_record(claim_set, claims_path)
        if extracting:
            print("3/3 verifying claims...", file=sys.stderr)
        result = verifier.verify(claim_set, claims_file=str(claims_path),
                                 full_caption=full_caption(claims_path))
    except (ExtractionError, VerifierError) as exc:
        print(f"error: {exc.code}: {exc.message}", file=sys.stderr)
        return 2
    except ValidationError as exc:
        print(f"error: {args.input} is not a valid claims.json: {exc.error_count()} problem(s)",
              file=sys.stderr)
        return 2
    finally:
        if client:
            client.close()

    out = Path(args.out) if args.out else claims_path.with_name("verdicts.json")
    out.write_text(result.model_dump_json(indent=2) + "\n", encoding="utf-8")
    listing = out.with_name(LIST_NAME)
    listing.write_text(verdict_list(result), encoding="utf-8")

    print(f"{len(result.verdicts)} verdicts, {len(result.skipped)} skipped -> {out}, {listing.name}")
    if result.account and result.account.evidence:
        state = "LISTED" if result.account.listed else "possible matches to check"
        print(f"  account: {state} ({len(result.account.evidence)} item(s))")
    for v in result.verdicts:
        print(f"  {v.claim_id} [{v.suggested_label}, {v.rule_fired}] {v.claim_text_en}")
    for w in result.warnings:
        print(f"  warning: {w}", file=sys.stderr)
    for e in result.errors:
        print(f"  error: {e}", file=sys.stderr)
    return 1 if (result.errors or claim_set.errors) else 0


def cmd_index(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="vigie-verify index",
                                     description="Read French fact-checkers' RSS feeds into the local index.")
    parser.add_argument("action", choices=["ingest", "stats"])
    parser.add_argument("--data", help="data folder (default: $VERIFIER_DATA_DIR or ./data)")
    args = parser.parse_args(argv)
    load_settings()
    path = _index_path(data_dir(args.data))
    if args.action == "stats":
        if not path.exists():
            print(f"no index at {path}")
            return 0
        index = LocalIndex(path)
        print(f"{len(index)} items, embedded with {index.embed_model}, at {path}")
        return 0
    embedder = embedder_from_env()
    if embedder is None:
        print('error: the index needs embeddings: pip install "vigie-claim-verifier[embed]"', file=sys.stderr)
        return 2
    index = LocalIndex(path)
    with make_client() as client:
        try:
            written, errors = ingest_feeds(index, embedder, client, load_feeds())
        except VerifierError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
    print(f"{written} new or changed items; {len(index)} in {path}")
    for e in errors:
        print(f"  error: {e}", file=sys.stderr)
    return 1 if errors else 0


def cmd_lists(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="vigie-verify lists",
                                     description="Download regulator warning lists.")
    parser.add_argument("action", choices=["update", "stats"])
    parser.add_argument("--data", help="data folder (default: $VERIFIER_DATA_DIR or ./data)")
    args = parser.parse_args(argv)
    folder = data_dir(args.data) / "lists"
    if args.action == "update":
        with make_client(timeout_s=60) as client:
            try:
                print(update_amf(client, folder))
            except VerifierError as exc:
                print(f"error: {exc}", file=sys.stderr)
                return 1
        if not list(folder.glob("iscan*.csv")):
            print("I-SCAN: download the CSV by hand from https://www.iosco.org/i-scan/ "
                  f"and save it as {folder / 'iscan.csv'}")
    lists = RegulatorLists.load(folder)
    print(f"{len(lists)} entries loaded from {', '.join(lists.sources) or 'nothing'}")
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    commands = {"index": cmd_index, "lists": cmd_lists}
    if argv and argv[0] in commands:
        return commands[argv[0]](argv[1:])
    return cmd_verify(argv)


if __name__ == "__main__":
    sys.exit(main())
