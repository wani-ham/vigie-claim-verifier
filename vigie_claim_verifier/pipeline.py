"""From whatever the user gives (a link, a record, or claims) to a claims.json on disk.

  YouTube link  -> video-to-context record -> claims -> (verify)
  record.json/md ->                            claims -> (verify)
  claims.json   ->                                       (verify)
"""

import json
import sys
from pathlib import Path

from vigie_claims_extract.extract import extract_file
from vigie_claims_extract.llm import ExtractionError, StructuredLLM
from vigie_claims_extract.models import ClaimSet
from vigie_claims_extract.report import LIST_NAME as CLAIM_LIST_NAME
from vigie_claims_extract.report import claim_list
from vigie_claims_extract.video import is_link, record_from_url

VIDEO_HINT = ("YouTube links need video-to-context, the video extra (about 5 GB, and ffmpeg). "
              "In this project: uv sync --extra video. As the vigie-verify command: "
              'uv tool install --editable ".[video]" --force (from this project\'s folder).')
NO_MODEL = ("Extracting claims needs a model: set ANTHROPIC_API_KEY, or CLAIMS_BASE_URL and "
            "CLAIMS_MODEL (see .env.example).")


def is_claims_file(path: Path) -> bool:
    """A claims.json from vigie-claims-extract, as opposed to a video-to-context record."""
    if path.suffix.lower() != ".json":
        return False
    try:
        head = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return isinstance(head, dict) and str(head.get("schema_version", "")).startswith("claim-set/")


# record.json source field -> SourceRef field, where the names differ.
_RECORD_FIELDS = {"url": "url", "upload_date": "published"}


def _record_source(claims_path: Path) -> dict:
    try:
        data = json.loads(claims_path.with_name("record.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    source = data.get("source") if isinstance(data, dict) else None
    return source if isinstance(source, dict) else {}


def full_caption(claims_path: Path) -> str | None:
    """The whole post caption from the record.json next to claims.json, if there is one.

    claims.json keeps the caption's lead and only 500 characters of what follows, which is
    where scam posts tend to put their links.
    """
    caption = _record_source(claims_path).get("post_caption")
    return caption if isinstance(caption, str) and caption.strip() else None


def fill_source_from_record(claim_set: ClaimSet, claims_path: Path) -> None:
    """Fill source fields claims.json lacks (it predates them) from the record next to it."""
    record = _record_source(claims_path)
    for field in type(claim_set.source).model_fields:
        if getattr(claim_set.source, field) is None:
            value = record.get(next((k for k, v in _RECORD_FIELDS.items() if v == field), field))
            if isinstance(value, str) and value.strip():
                setattr(claim_set.source, field, value)


def needs_extraction(source: str) -> bool:
    return is_link(source) or not is_claims_file(Path(source))


def claims_from_input(
    source: str,
    llm: StructuredLLM | None,
    store: str = "store",
    force: bool = False,
    implicit: bool = True,
    max_claims: int = 10,
) -> tuple[ClaimSet, Path]:
    """The claim set for a link, record or claims file, and where its claims.json is.

    Links and records go through video-to-context and claim extraction first; their
    claims.json and claim_list.md are written next to the record, as vigie-claims-extract
    does. A record or claims.json already there is reused unless force is set. Raises
    ExtractionError (from either tool) on failure.
    """
    if not needs_extraction(source):
        path = Path(source)
        return ClaimSet.model_validate_json(path.read_text(encoding="utf-8")), path

    if llm is None and is_link(source) and force:
        raise ExtractionError("llm_not_configured", NO_MODEL)
    record = source
    if is_link(source):
        print("1/3 making the video record (this can take a few minutes)...", file=sys.stderr)
        try:
            record = record_from_url(source, store, force=force)
        except ExtractionError as exc:
            if exc.code == "video_not_installed":  # its hint names the other project's command
                raise ExtractionError(exc.code, VIDEO_HINT) from exc
            raise
        print(f"    record: {record}", file=sys.stderr)
    elif not Path(source).is_file():
        raise ExtractionError("input_missing", f"no such file: {source}")

    path = Path(record).with_name("claims.json")
    if not force and is_claims_file(path):
        print(f"2/3 reusing {path} (--force extracts again)", file=sys.stderr)
        return ClaimSet.model_validate_json(path.read_text(encoding="utf-8")), path

    if llm is None:
        raise ExtractionError("llm_not_configured", NO_MODEL)
    print("2/3 extracting claims...", file=sys.stderr)
    claim_set = extract_file(record, llm, implicit=implicit, max_claims=max_claims)
    path.write_text(claim_set.model_dump_json(indent=2) + "\n", encoding="utf-8")
    path.with_name(CLAIM_LIST_NAME).write_text(claim_list(claim_set), encoding="utf-8")
    print(f"    {len(claim_set.claims)} claims, {len(claim_set.rejected)} rejected -> {path}",
          file=sys.stderr)
    for error in claim_set.errors:
        print(f"    extraction error: {error}", file=sys.stderr)
    return claim_set, path
