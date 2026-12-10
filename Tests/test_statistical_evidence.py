import json
from dataclasses import asdict
from pathlib import Path

import polars as pl
import pytest

from Common.evidence_manager import (
    validate_source_evidence,
)
from Common.run_manifest import write_run_manifest

from Step01_Data_Processing.corpus_builder import (
    build_corpus,
)

from Step03_Text_Mining.ngram_analysis import (
    analyze_ngrams,
)

from Step03_Text_Mining.statistical_evidence import (
    build_ngram_members,
    validate_ngram_statistics,
    sample_source_evidence,
)


FIXTURES = Path(__file__).parent / "fixtures"


def make_corpus() -> pl.LazyFrame:
    return pl.LazyFrame(
        {
            "document_id": ["d1", "d2", "d3"],
            "source_id": ["test", "test", "test"],
            "text": [
                "Good food and good service.",
                "Good food.",
                "Excellent service.",
            ],
        }
    )


def get_result(
    corpus: pl.LazyFrame,
    ngram: str = "good",
    n: int = 1,
) -> dict:
    return (
        analyze_ngrams(corpus, n)
        .filter(pl.col("ngram") == ngram)
        .collect(engine="streaming")
        .row(0, named=True)
    )


def test_build_ngram_members():
    corpus = make_corpus()

    members = (
        build_ngram_members(corpus, "good")
        .sort("document_id")
        .collect(engine="streaming")
    )

    assert members.to_dicts() == [
        {
            "document_id": "d1",
            "ngram": "good",
            "count": 2,
        },
        {
            "document_id": "d2",
            "ngram": "good",
            "count": 1,
        },
    ]


def test_valid_statistics():
    corpus = make_corpus()
    result = get_result(corpus)
    members = build_ngram_members(corpus, "good")

    validation = validate_ngram_statistics(
        corpus,
        members,
        result,
    )

    assert validation["passed"]
    assert validation["members_valid"]
    assert validation["term_frequency"] == 3
    assert validation["document_frequency"] == 2
    assert validation["document_count"] == 3
    assert validation["document_coverage"] == pytest.approx(
        2 / 3
    )


@pytest.mark.parametrize(
    "field",
    [
        "term_frequency",
        "document_frequency",
        "document_count",
        "document_coverage",
    ],
)
def test_invalid_statistics(field):
    corpus = make_corpus()
    result = get_result(corpus)
    members = build_ngram_members(corpus, "good")

    result[field] += 1

    validation = validate_ngram_statistics(
        corpus,
        members,
        result,
    )

    assert not validation["passed"]
    assert not validation[f"{field}_valid"]


def test_missing_member():
    corpus = make_corpus()
    result = get_result(corpus)

    members = build_ngram_members(
        corpus, "good"
    ).filter(
        pl.col("document_id") != "d2"
    )

    validation = validate_ngram_statistics(
        corpus,
        members,
        result,
    )

    assert not validation["passed"]
    assert not validation["members_valid"]


def test_wrong_member_with_correct_statistics():
    corpus = make_corpus()
    result = get_result(corpus)

    members = build_ngram_members(
        corpus, "good"
    ).with_columns(
        pl.when(pl.col("document_id") == "d2")
        .then(pl.lit("d3"))
        .otherwise(pl.col("document_id"))
        .alias("document_id")
    )

    validation = validate_ngram_statistics(
        corpus,
        members,
        result,
    )

    assert validation["term_frequency_valid"]
    assert validation["document_frequency_valid"]
    assert validation["document_count_valid"]
    assert validation["document_coverage_valid"]

    assert not validation["members_valid"]
    assert not validation["passed"]


def test_duplicate_member():
    corpus = make_corpus()
    result = get_result(corpus)

    members = build_ngram_members(corpus, "good")

    duplicated = pl.concat(
        [
            members,
            members.filter(
                pl.col("document_id") == "d2"
            ),
        ]
    )

    validation = validate_ngram_statistics(
        corpus,
        duplicated,
        result,
    )

    assert not validation["members_valid"]
    assert not validation["passed"]


def test_source_evidence():
    corpus = make_corpus()
    members = build_ngram_members(corpus, "good")

    evidence = sample_source_evidence(
        corpus,
        members,
        limit=1,
    )

    assert len(evidence) == 1
    assert evidence[0].document_id == "d1"

    assert validate_source_evidence(
        evidence[0],
        corpus,
    )


@pytest.mark.parametrize(
    "filename,schema,id_field,text_field,source_id,n,ngram,expected",
    [
        (
            "yelp_reviews.jsonl",
            {
                "review_id": pl.String,
                "business_id": pl.String,
                "text": pl.String,
                "stars": pl.Int64,
                "date": pl.String,
            },
            "review_id",
            "text",
            "yelp",
            1,
            "service",
            3,
        ),
        (
            "research_abstracts.jsonl",
            {
                "paper_id": pl.String,
                "abstract": pl.String,
                "year": pl.Int64,
                "journal": pl.String,
            },
            "paper_id",
            "abstract",
            "papers",
            2,
            "transformer models",
            2,
        ),
    ],
)
def test_persisted_statistical_evidence(
    tmp_path,
    filename,
    schema,
    id_field,
    text_field,
    source_id,
    n,
    ngram,
    expected,
):
    corpus_path = tmp_path / "corpus.parquet"

    build_corpus(
        source_path=FIXTURES / filename,
        output_path=corpus_path,
        schema=schema,
        id_field=id_field,
        text_field=text_field,
        source_id=source_id,
        metadata_fields=[],
    )

    corpus = pl.scan_parquet(corpus_path)
    result = get_result(corpus, ngram, n)

    members_path = tmp_path / "members.parquet"

    build_ngram_members(
        corpus, ngram, n
    ).sink_parquet(
        members_path,
        engine="streaming",
    )

    members = pl.scan_parquet(members_path)

    validation = validate_ngram_statistics(
        corpus,
        members,
        result,
        n,
    )

    assert validation["passed"]
    assert validation["document_frequency"] == expected

    evidence = sample_source_evidence(
        corpus,
        members,
    )

    assert len(evidence) == expected

    assert all(
        validate_source_evidence(item, corpus)
        for item in evidence
    )

    report_path = tmp_path / "statistical_evidence.json"

    report_path.write_text(
        json.dumps(
            {
                "result": result,
                "validation": validation,
                "source_evidence": [
                    asdict(item)
                    for item in evidence
                ],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    manifest = write_run_manifest(
        output_path=tmp_path / "run_manifest.json",
        method="ngram_analysis",
        parameters={
            "n": n,
            "ngram": ngram,
        },
        code_commit="test-commit",
        provenance_path=corpus_path.with_suffix(
            ".provenance.json"
        ),
        artifacts=[
            members_path,
            report_path,
        ],
    )

    assert manifest["method"] == "ngram_analysis"
    assert len(manifest["artifacts"]) == 2
