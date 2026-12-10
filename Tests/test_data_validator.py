
import polars as pl
import pytest
from Step01_Data_Processing.data_loader import standardize_corpus
from Step01_Data_Processing.data_validator import (
    validate_schema,
    validate_corpus,
)


def test_valid_corpus():
    corpus = pl.LazyFrame({
        "document_id": ["d001", "d002"],
        "text": ["Good food.", "Great service."],
        "source_id": ["example", "example"],
    })

    result = validate_corpus(corpus)

    assert result == {
        "document_count": 2,
        "invalid_ids": 0,
        "invalid_texts": 0,
        "invalid_sources": 0,
        "duplicate_ids": 0,
        "passed": True,
    }


def test_missing_column():
    corpus = pl.LazyFrame({
        "document_id": ["d001"],
        "text": ["Example text."],
    })

    with pytest.raises(ValueError, match="source_id"):
        validate_schema(corpus)


def test_invalid_column_type():
    corpus = pl.LazyFrame({
        "document_id": [1],
        "text": ["Example text."],
        "source_id": ["example"],
    })

    with pytest.raises(ValueError, match="document_id"):
        validate_schema(corpus)


def test_invalid_texts():
    corpus = pl.LazyFrame({
        "document_id": ["d001", "d002", "d003", "d004"],
        "text": ["Good food.", None, "", "   "],
        "source_id": ["example"] * 4,
    })

    result = validate_corpus(corpus)

    assert result["invalid_texts"] == 3
    assert result["passed"] is False


def test_duplicate_ids():
    corpus = pl.LazyFrame({
        "document_id": ["d001", "d001", "d002"],
        "text": ["First.", "Second.", "Third."],
        "source_id": ["example"] * 3,
    })

    result = validate_corpus(corpus)

    assert result["duplicate_ids"] == 1
    assert result["passed"] is False


def test_invalid_identifiers():
    corpus = pl.LazyFrame({
        "document_id": ["", None, "d003"],
        "text": ["First.", "Second.", "Third."],
        "source_id": ["example", "", None],
    })

    result = validate_corpus(corpus)

    assert result["invalid_ids"] == 2
    assert result["invalid_sources"] == 2
    assert result["passed"] is False


def test_empty_corpus():
    corpus = pl.LazyFrame(
        schema={
            "document_id": pl.String,
            "text": pl.String,
            "source_id": pl.String,
        }
    )

    result = validate_corpus(corpus)

    assert result["document_count"] == 0
    assert result["passed"] is False


def test_invalid_raw_ids():
    data = pl.LazyFrame({
        "review_id": ["r001", "", "   ", None],
        "text": ["Example text."] * 4,
    })

    corpus = standardize_corpus(
        data, "review_id", "text", "yelp", []
    )

    result = validate_corpus(corpus)

    assert result["invalid_ids"] == 3
    assert result["passed"] is False
