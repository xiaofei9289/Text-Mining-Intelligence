import json
from pathlib import Path

import polars as pl
import pytest

from Common.provenance import file_sha256
from Common.run_manifest import write_run_manifest
from Step01_Data_Processing.corpus_builder import build_corpus


@pytest.fixture
def experiment(tmp_path):
    source = tmp_path / "source.jsonl"

    source.write_text(
        '{"id":"001","text":"Good food."}\n',
        encoding="utf-8",
    )

    build_corpus(
        source,
        tmp_path / "corpus.parquet",
        {"id": pl.String, "text": pl.String},
        id_field="id",
        text_field="text",
        source_id="example",
        metadata_fields=[],
    )

    artifact = tmp_path / "result.json"
    artifact.write_text(
        '{"document_count": 1}',
        encoding="utf-8",
    )

    return {
        "output_path": tmp_path / "run_manifest.json",
        "method": "test_method",
        "parameters": {"sample_size": 1},
        "code_commit": "test-commit",
        "provenance_path": tmp_path / "corpus.provenance.json",
        "artifacts": [artifact],
    }


def test_write_run_manifest(experiment):
    manifest = write_run_manifest(**experiment)

    saved = json.loads(
        experiment["output_path"].read_text(encoding="utf-8")
    )

    assert saved == manifest
    assert manifest["run_id"]
    assert manifest["method"] == "test_method"
    assert manifest["parameters"] == {"sample_size": 1}
    assert manifest["code_commit"] == "test-commit"

    assert manifest["provenance"]["sha256"] == (
        file_sha256(experiment["provenance_path"])
    )

    assert manifest["artifacts"][0]["sha256"] == (
        file_sha256(experiment["artifacts"][0])
    )


def test_reject_modified_corpus(experiment):
    provenance = json.loads(
        experiment["provenance_path"].read_text(encoding="utf-8")
    )

    corpus = Path(provenance["corpus"]["path"])

    with corpus.open("ab") as file:
        file.write(b"modified")

    with pytest.raises(ValueError, match="integrity"):
        write_run_manifest(**experiment)

    assert not experiment["output_path"].exists()


def test_no_overwrite(experiment):
    write_run_manifest(**experiment)

    with pytest.raises(FileExistsError):
        write_run_manifest(**experiment)
