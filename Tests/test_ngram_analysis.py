
import polars as pl
import pytest

from Step03_Text_Mining.ngram_analysis import (
    analyze_ngrams,
    document_ngram_counts,
)


def make_corpus(texts: list[str]) -> pl.LazyFrame:
    return pl.LazyFrame(
        {
            "document_id": [
                f"d{i + 1}" for i in range(len(texts))
            ],
            "text": texts,
        }
    )


def test_document_ngram_counts():
    corpus = make_corpus(
        ["Good food and good service.", "Good food."]
    )

    result = (
        document_ngram_counts(corpus)
        .filter(pl.col("ngram") == "good")
        .sort("document_id")
        .collect(engine="streaming")
    )

    assert result.to_dicts() == [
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


def test_unigram_statistics():
    corpus = make_corpus(
        [
            "Good food and good service.",
            "Good food.",
            "Excellent service.",
        ]
    )

    result = analyze_ngrams(corpus).collect(
        engine="streaming"
    )

    row = result.row(0, named=True)

    assert row["ngram"] == "good"
    assert row["term_frequency"] == 3
    assert row["document_frequency"] == 2
    assert row["document_count"] == 3
    assert row["document_coverage"] == pytest.approx(
        2 / 3
    )

    assert result["term_frequency"].sum() == 9


@pytest.mark.parametrize(
    "n,expected",
    [
        (2, {"good food", "excellent service"}),
        (3, {"good food today"}),
    ],
)
def test_ngram_sizes(n, expected):
    texts = (
        ["Good food.", "Excellent service."]
        if n == 2
        else ["Good food today.", "Excellent service."]
    )

    corpus = make_corpus(texts)

    result = analyze_ngrams(corpus, n=n).collect(
        engine="streaming"
    )

    assert set(result["ngram"]) == expected


def test_documents_without_ngrams():
    corpus = make_corpus(
        ["Good food.", "Food.", "!!!"]
    )

    result = analyze_ngrams(corpus, n=2).collect(
        engine="streaming"
    )

    assert result.height == 1

    row = result.row(0, named=True)

    assert row["ngram"] == "good food"
    assert row["term_frequency"] == 1
    assert row["document_frequency"] == 1
    assert row["document_count"] == 3
    assert row["document_coverage"] == pytest.approx(
        1 / 3
    )


def test_empty_ngram_result():
    corpus = make_corpus(["Food.", "Service."])

    result = analyze_ngrams(corpus, n=3).collect(
        engine="streaming"
    )

    assert result.is_empty()


def test_invalid_n():
    corpus = make_corpus(["Good food."])

    with pytest.raises(ValueError):
        analyze_ngrams(corpus, n=0)


def test_cross_domain_parquet(cross_domain_corpus):
    source_id, corpus = cross_domain_corpus
    n, keyword, expected = {
        "yelp": (1, "service", 3),
        "papers": (2, "transformer models", 2),
    }[source_id]

    result = (
        analyze_ngrams(corpus, n=n)
        .filter(pl.col("ngram") == keyword)
        .collect(engine="streaming")
    )

    assert result.height == 1

    row = result.row(0, named=True)

    assert row["term_frequency"] == expected
    assert row["document_frequency"] == expected
    assert row["document_count"] == 6
    assert row["document_coverage"] == pytest.approx(
        expected / 6
    )
