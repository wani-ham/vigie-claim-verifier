"""One command from a YouTube link: record -> claims -> verdicts. The video and extraction
steps are replaced by fakes, so no download and no model call happen."""

import json
import shutil

import pytest
from vigie_claims_extract.models import ClaimSet

import vigie_claim_verifier.pipeline as pipeline
from vigie_claim_verifier.cli import main

from conftest import FIXTURES, SAMPLES

LINK = "https://www.youtube.com/shorts/TESTAD00001"


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    """A store with one record, a data folder with the AMF excerpt, and a fake model."""
    monkeypatch.chdir(tmp_path)
    record = tmp_path / "store" / ("ab" * 32) / "record.json"
    record.parent.mkdir(parents=True)
    record.write_text("{}")
    (tmp_path / "data" / "lists").mkdir(parents=True)
    shutil.copy(FIXTURES / "amf.csv", tmp_path / "data" / "lists" / "amf.csv")

    calls = {"video": 0, "extract": 0}

    def fake_record(url, store, force=False):
        calls["video"] += 1
        assert url == LINK and str(store) == "store"
        return record

    def fake_extract(path, llm, **options):
        calls["extract"] += 1
        return ClaimSet.model_validate_json((SAMPLES / "fr_scam_ad.json").read_text())

    monkeypatch.setattr(pipeline, "record_from_url", fake_record)
    monkeypatch.setattr(pipeline, "extract_file", fake_extract)
    class NamedFake:
        model = "fake-extractor"

    monkeypatch.setattr("vigie_claim_verifier.cli.llm_from_env", lambda: NamedFake())
    return tmp_path, record, calls


def run(*extra):
    return main([LINK, "--offline", "--no-model", "--data", "data", *extra])


def test_link_runs_the_whole_pipeline(workspace):
    tmp_path, record, calls = workspace
    assert run() == 0
    folder = record.parent
    for name in ("claims.json", "claim_list.md", "verdicts.json", "verdict_list.md"):
        assert (folder / name).is_file(), name
    verdicts = json.loads((folder / "verdicts.json").read_text())
    assert verdicts["claims_file"].endswith("claims.json")
    assert verdicts["verdicts"][0]["suggested_label"] == "refuted"
    assert calls == {"video": 1, "extract": 1}


def test_second_run_reuses_claims_and_force_extracts_again(workspace):
    _, _, calls = workspace
    assert run() == 0 and run() == 0
    assert calls == {"video": 2, "extract": 1}  # the record step reuses its own store
    assert run("--force") == 0
    assert calls == {"video": 3, "extract": 2}


def test_record_file_is_extracted_then_verified(workspace):
    _, record, calls = workspace
    assert main([str(record), "--offline", "--no-model", "--data", "data"]) == 0
    assert calls == {"video": 0, "extract": 1}
    assert (record.parent / "verdicts.json").is_file()


def test_link_without_a_model_fails_before_any_download(workspace, monkeypatch):
    _, _, calls = workspace
    from vigie_claims_extract.llm import ExtractionError

    def no_model():
        raise ExtractionError("llm_not_configured", "no model")

    monkeypatch.setattr("vigie_claim_verifier.cli.llm_from_env", no_model)
    assert run() == 2
    assert calls == {"video": 0, "extract": 0}


def test_existing_claims_are_verified_without_a_model(workspace, monkeypatch):
    _, record, calls = workspace
    shutil.copy(SAMPLES / "fr_scam_ad.json", record.with_name("claims.json"))
    from vigie_claims_extract.llm import ExtractionError

    def no_model():
        raise ExtractionError("llm_not_configured", "no model")

    monkeypatch.setattr("vigie_claim_verifier.cli.llm_from_env", no_model)
    assert main([str(record), "--offline", "--no-model", "--data", "data"]) == 0
    assert calls["extract"] == 0


def test_missing_video_extra_gives_this_projects_install_command(workspace, monkeypatch):
    from vigie_claims_extract.llm import ExtractionError

    def not_installed(url, store, force=False):
        raise ExtractionError("video_not_installed", 'uv pip install -e ".[video]"')

    monkeypatch.setattr(pipeline, "record_from_url", not_installed)
    with pytest.raises(ExtractionError, match="uv tool install --editable"):
        pipeline.claims_from_input(LINK, object())
