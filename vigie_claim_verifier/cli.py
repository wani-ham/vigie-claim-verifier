"""Command line.

  vigie-verify claims.json [-o verdicts.json] [--offline]
  vigie-verify index ingest
  vigie-verify lists update
"""

import argparse
import os
import sys
from pathlib import Path

from pydantic import ValidationError
from vigie_claims_extract.llm import ExtractionError, llm_from_env
from vigie_claims_extract.models import ClaimSet

from .embed import embedder_from_env
from .errors import VerifierError
from .factcheck_api import api_from_env
from .index import LocalIndex
from .ingest import ingest_feeds, load_feeds
from .lookups.denials import load_warnings
from .lookups.lists import RegulatorLists, update_amf
from .match import Matcher
from .net import make_client
from .report import LIST_NAME, verdict_list
from .tiers import TierList
from .verify import Verifier

SETTINGS_DIR = Path.home() / ".vigie-claim-verifier"


def load_settings() -> None:
    """Read ./.env, then ~/.vigie-claim-verifier/.env. Real environment variables always win."""
    from dotenv import load_dotenv

    load_dotenv(Path.cwd() / ".env")
    load_dotenv(SETTINGS_DIR / ".env")


def data_dir(arg: str | None) -> Path:
    return Path(arg or os.environ.get("VERIFIER_DATA_DIR", "").strip() or "data")


def _index_path(data: Path) -> Path:
    return data / "index" / "factchecks.sqlite"


def cmd_verify(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="vigie-verify",
        description="Suggest a label, with evidence, for each claim in a claims.json "
                    "from vigie-claims-extract. Also: `vigie-verify index ingest`, "
                    "`vigie-verify lists update`.",
    )
    parser.add_argument("claims", help="claims.json written by vigie-claims-extract")
    parser.add_argument("-o", "--out", help="where to write verdicts.json (default: next to claims.json)")
    parser.add_argument("--data", help="folder with index/ and lists/ (default: $VERIFIER_DATA_DIR or ./data)")
    parser.add_argument("--offline", action="store_true",
                        help="no network calls: local index and lists only, no Fact Check API or RDAP")
    parser.add_argument("--no-model", action="store_true",
                        help="no model calls: fact-check candidates are listed, not confirmed")
    args = parser.parse_args(argv)
    load_settings()

    try:
        claim_set = ClaimSet.model_validate_json(Path(args.claims).read_text(encoding="utf-8"))
    except FileNotFoundError:
        print(f"error: no such file: {args.claims}", file=sys.stderr)
        return 2
    except ValidationError as exc:
        print(f"error: {args.claims} is not a claims.json: {exc.error_count()} problem(s)", file=sys.stderr)
        return 2

    llm = None
    if not args.no_model:
        try:
            llm = llm_from_env()
        except ExtractionError as exc:
            if exc.code != "llm_not_configured":
                print(f"error: {exc.code}: {exc.message}", file=sys.stderr)
                return 2

    data = data_dir(args.data)
    client = None if args.offline else make_client()
    try:
        tiers = TierList.load()
        warnings = load_warnings()
        lists = RegulatorLists.load(data / "lists")
    except (OSError, ValueError, VerifierError) as exc:
        print(f"error: could not load sources: {exc}", file=sys.stderr)
        return 2
    embedder = embedder_from_env()
    index = LocalIndex(_index_path(data)) if embedder and _index_path(data).exists() else None
    if index is not None and index.embed_model not in (None, embedder.name):
        print(f"error: the index was built with {index.embed_model}, not {embedder.name}; "
              "set VERIFIER_EMBED_MODEL or rebuild it", file=sys.stderr)
        return 2
    matcher = Matcher(llm=llm, embedder=embedder, index=index,
                      api=api_from_env(client) if client else None)
    verifier = Verifier(tiers, matcher, lists, warnings, client)

    try:
        result = verifier.verify(claim_set, claims_file=str(args.claims))
    except VerifierError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    finally:
        if client:
            client.close()

    out = Path(args.out) if args.out else Path(args.claims).with_name("verdicts.json")
    out.write_text(result.model_dump_json(indent=2) + "\n", encoding="utf-8")
    listing = out.with_name(LIST_NAME)
    listing.write_text(verdict_list(result), encoding="utf-8")

    print(f"{len(result.verdicts)} verdicts, {len(result.skipped)} skipped -> {out}, {listing.name}")
    for v in result.verdicts:
        print(f"  {v.claim_id} [{v.suggested_label}, {v.rule_fired}] {v.claim_text_en}")
    for w in result.warnings:
        print(f"  warning: {w}", file=sys.stderr)
    for e in result.errors:
        print(f"  error: {e}", file=sys.stderr)
    return 1 if result.errors else 0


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
