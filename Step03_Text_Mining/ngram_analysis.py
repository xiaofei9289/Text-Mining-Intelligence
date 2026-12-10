import polars as pl

from Step02_Text_Representation.text_preprocessing import (
    build_lexical_analyzer,
)


def document_ngram_counts(
    corpus: pl.LazyFrame,
    n: int = 1,
) -> pl.LazyFrame:
    """Count n-gram occurrences in each document."""

    if n < 1:
        raise ValueError("n must be at least 1")

    analyzer = build_lexical_analyzer()

    def generate_ngrams(text: str) -> list[str]:
        tokens = analyzer(text)

        return [
            " ".join(tokens[i:i + n])
            for i in range(len(tokens) - n + 1)
        ]

    def process_batch(texts: pl.Series) -> pl.Series:
        return pl.Series(
            [generate_ngrams(text) for text in texts],
            dtype=pl.List(pl.String),
        )

    return (
        corpus.select(
            "document_id",
            pl.col("text")
            .map_batches(
                process_batch,
                return_dtype=pl.List(pl.String),
                is_elementwise=True,
            )
            .alias("ngram"),
        )
        .explode("ngram")
        .filter(pl.col("ngram").is_not_null())
        .group_by("document_id", "ngram")
        .agg(
            pl.len().cast(pl.UInt64).alias("count")
        )
    )


def analyze_ngrams(
    corpus: pl.LazyFrame,
    n: int = 1,
) -> pl.LazyFrame:
    """Calculate term frequency and document coverage."""

    document_count = corpus.select(
        pl.len().cast(pl.UInt64).alias("document_count")
    )

    return (
        document_ngram_counts(corpus, n)
        .group_by("ngram")
        .agg(
            pl.col("count").sum().alias("term_frequency"),
            pl.len().cast(pl.UInt64).alias("document_frequency"),
        )
        .join(document_count, how="cross")
        .with_columns(
            (
                pl.col("document_frequency")
                / pl.col("document_count")
            ).alias("document_coverage")
        )
        .sort(
            ["term_frequency", "document_frequency", "ngram"],
            descending=[True, True, False],
        )
    )
