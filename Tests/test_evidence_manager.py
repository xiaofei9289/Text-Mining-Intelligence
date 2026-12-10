
from dataclasses import replace
from pathlib import Path

import polars as pl
import pytest

from Common.document import Document
from Common.evidence_manager import (
    create_source_evidence,
    validate_source_evidence,
)
from Step01_Data_Processing.data_loader import standardize_corpus


@pytest.fixture
def document():
    return Document(
        "yelp:r002",
        "The food was fresh but the service was slow.",
        "yelp",
    )


@pytest.fixture
def corpus():
    return pl.LazyFrame({
        "document_id": ["yelp:r002"],
        "source_id": ["yelp"],
        "text": ["The food was fresh but the service was slow."],
    })


def test_create_evidence(document):
    evidence = create_source_evidence(document, 23, 43)

    assert evidence.quote == "the service was slow"


def test_invalid_span(document):
    with pytest.raises(ValueError):
        create_source_evidence(document, 23, 100)


def test_valid_evidence(document, corpus):
    evidence = create_source_evidence(document, 23, 43)

    assert validate_source_evidence(evidence, corpus)


def test_wrong_quote(document, corpus):
    evidence = create_source_evidence(document, 23, 43)
    evidence = replace(evidence, quote="the service was excellent")

    assert not validate_source_evidence(evidence, corpus)


def test_missing_document(document, corpus):
    evidence = create_source_evidence(document, 23, 43)
    evidence = replace(evidence, document_id="yelp:missing")

    assert not validate_source_evidence(evidence, corpus)


def test_wrong_source(document, corpus):
    evidence = create_source_evidence(document, 23, 43)
    evidence = replace(evidence, source_id="papers")

    assert not validate_source_evidence(evidence, corpus)


def test_invalid_evidence_span(document, corpus):
    evidence = create_source_evidence(document, 23, 43)
    evidence = replace(evidence, end=100)

    assert not validate_source_evidence(evidence, corpus)


def test_duplicate_document(document, corpus):
    evidence = create_source_evidence(document, 23, 43)
    duplicated = pl.concat([corpus, corpus])

    assert not validate_source_evidence(evidence, duplicated)


def test_parquet_evidence(document, tmp_path):
    file = Path(__file__).parent / "fixtures/yelp_reviews.jsonl"

    corpus = standardize_corpus(
        pl.scan_ndjson(file),
        "review_id",
        "text",
        "yelp",
        ["stars"],
    )

    output = tmp_path / "corpus.parquet"
    corpus.sink_parquet(output, engine="streaming")

    evidence = create_source_evidence(document, 23, 43)

    assert validate_source_evidence(
        evidence,
        pl.scan_parquet(output),
    )
