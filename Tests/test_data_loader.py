
from pathlib import Path

import polars as pl
from polars.testing import assert_frame_equal

from Step01_Data_Processing.data_loader import (
    load_jsonl,
    standardize_corpus,
)


FIXTURES = Path(__file__).parent / "fixtures"

YELP_SCHEMA = {
    "review_id": pl.String,
    "business_id": pl.String,
    "text": pl.String,
    "stars": pl.Int64,
    "date": pl.String,
}

RESEARCH_SCHEMA = {
    "paper_id": pl.String,
    "abstract": pl.String,
    "year": pl.Int64,
    "journal": pl.String,
}


def test_load_jsonl():
    data = load_jsonl(
        FIXTURES / "yelp_reviews.jsonl",
        YELP_SCHEMA,
    )

    assert isinstance(data, pl.LazyFrame)
    assert data.collect(engine="streaming").height == 6


def test_yelp_corpus():
    data = load_jsonl(
        FIXTURES / "yelp_reviews.jsonl",
        YELP_SCHEMA,
    )

    corpus = standardize_corpus(
        data,
        "review_id",
        "text",
        "yelp",
        ["business_id", "stars", "date"],
    )

    result = corpus.collect(engine="streaming")

    assert result.height == 6
    assert result["document_id"][0] == "yelp:r001"
    assert result["source_id"][0] == "yelp"
    assert result["stars"][0] == 5

    assert result["text"].to_list() == (
        data.collect()["text"].to_list()
    )


def test_research_corpus():
    data = load_jsonl(
        FIXTURES / "research_abstracts.jsonl",
        RESEARCH_SCHEMA,
    )

    corpus = standardize_corpus(
        data,
        "paper_id",
        "abstract",
        "papers",
        ["year", "journal"],
    )

    result = corpus.collect(engine="streaming")

    assert result.height == 6
    assert result["document_id"][0] == "papers:p001"
    assert result["source_id"][0] == "papers"
    assert result["year"][0] == 2023

    assert result["text"].to_list() == (
        data.collect()["abstract"].to_list()
    )


def test_parquet_roundtrip(tmp_path):
    data = load_jsonl(
        FIXTURES / "yelp_reviews.jsonl",
        YELP_SCHEMA,
    )

    corpus = standardize_corpus(
        data,
        "review_id",
        "text",
        "yelp",
        ["business_id", "stars", "date"],
    )

    output = tmp_path / "corpus.parquet"

    corpus.sink_parquet(output, engine="streaming")

    expected = corpus.collect(engine="streaming")
    actual = pl.read_parquet(output)

    assert_frame_equal(actual, expected)
