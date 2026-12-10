
import json
import shutil
from pathlib import Path

import polars as pl
import pytest

from Common.document import Document
from Common.evidence_manager import (
    create_source_evidence,
    validate_source_evidence,
)
from Common.provenance import (
    file_sha256,
    verify_provenance,
)
from Step01_Data_Processing.corpus_builder import build_corpus


FIXTURES = Path(__file__).parent / "fixtures"

YELP_SCHEMA = {
    "review_id": pl.String,
    "business_id": pl.String,
    "text": pl.String,
    "stars": pl.Int64,
    "date": pl.String,
}


@pytest.fixture
def built_corpus(tmp_path):
    source = tmp_path / "reviews.jsonl"
    shutil.copyfile(
        FIXTURES / "yelp_reviews.jsonl",
        source,
    )

    output = tmp_path / "corpus.parquet"

    return build_corpus(
        source,
        output,
        YELP_SCHEMA,
        id_field="review_id",
        text_field="text",
        source_id="yelp",
        metadata_fields=["business_id", "stars", "date"],
    )


def test_file_sha256(tmp_path):
    file = tmp_path / "example.txt"
    file.write_bytes(b"abc")

    assert file_sha256(file) == (
        "ba7816bf8f01cfea414140de5dae2223"
        "b00361a396177a9cb410ff61f20015ad"
    )


def test_build_corpus(built_corpus):
    provenance = built_corpus
    output = Path(provenance["corpus"]["path"])

    assert output.exists()
    assert provenance["validation"]["passed"]
    assert provenance["validation"]["document_count"] == 6
    assert verify_provenance(provenance)

    manifest = output.with_suffix(".provenance.json")

    saved = json.loads(manifest.read_text(encoding="utf-8"))
    assert saved == provenance

    source = Path(provenance["source"]["path"])
    records = [
        json.loads(line)
        for line in source.read_text(encoding="utf-8").splitlines()
    ]

    actual = pl.read_parquet(output)

    assert actual["document_id"].to_list() == [
        f"yelp:{record['review_id']}" for record in records
    ]

    assert actual["text"].to_list() == [
        record["text"] for record in records
    ]


def test_modified_source(built_corpus):
    source = Path(built_corpus["source"]["path"])

    with source.open("ab") as file:
        file.write(b"\n")

    assert not verify_provenance(built_corpus)


def test_modified_corpus(built_corpus):
    output = Path(built_corpus["corpus"]["path"])

    with output.open("ab") as file:
        file.write(b"modified")

    assert not verify_provenance(built_corpus)


def test_traced_evidence(built_corpus):
    assert verify_provenance(built_corpus)

    document = Document(
        "yelp:r002",
        "The food was fresh but the service was slow.",
        "yelp",
    )

    evidence = create_source_evidence(document, 23, 43)

    corpus = pl.scan_parquet(
        built_corpus["corpus"]["path"]
    )

    assert validate_source_evidence(evidence, corpus)


def test_invalid_corpus(tmp_path):
    source = tmp_path / "invalid.jsonl"
    output = tmp_path / "corpus.parquet"

    source.write_text(
        '{"review_id":"","text":"Example text."}\n',
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Invalid corpus"):
        build_corpus(
            source,
            output,
            {"review_id": pl.String, "text": pl.String},
            id_field="review_id",
            text_field="text",
            source_id="yelp",
            metadata_fields=[],
        )

    assert not output.with_suffix(".provenance.json").exists()
