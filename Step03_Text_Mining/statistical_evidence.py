import math

import polars as pl

from Common.document import Document
from Common.evidence import SourceEvidence
from Common.evidence_manager import create_source_evidence

from Step02_Text_Representation.text_preprocessing import (
    build_lexical_analyzer,
)

from Step03_Text_Mining.ngram_analysis import (
    document_ngram_counts,
)


def build_ngram_members(
    corpus: pl.LazyFrame,
    ngram: str,
    n: int = 1,
) -> pl.LazyFrame:
    """Return all documents supporting an n-gram result."""

    return document_ngram_counts(corpus, n).filter(
        pl.col("ngram") == ngram
    )


def validate_ngram_statistics(
    corpus: pl.LazyFrame,
    members: pl.LazyFrame,
    result: dict,
    n: int = 1,
) -> dict:
    """Independently verify membership and statistics."""

    ngram = result["ngram"]
    target = ngram.split(" ")
    analyzer = build_lexical_analyzer()

    if n < 1 or len(target) != n:
        raise ValueError("Invalid n-gram size")

    def count_occurrences(text: str) -> int:
        tokens = analyzer(text)

        return sum(
            tokens[i:i + n] == target
            for i in range(len(tokens) - n + 1)
        )

    def count_batch(texts: pl.Series) -> pl.Series:
        return pl.Series(
            [count_occurrences(text) for text in texts],
            dtype=pl.UInt64,
        )

    reference = (
        corpus.select(
            "document_id",
            pl.lit(ngram).alias("ngram"),
            pl.col("text")
            .map_batches(
                count_batch,
                return_dtype=pl.UInt64,
                is_elementwise=True,
            )
            .alias("count"),
        )
        .filter(pl.col("count") > 0)
    )

    columns = ["document_id", "ngram", "count"]

    comparison = pl.concat(
        [
            members.select(columns).with_columns(
                pl.lit(1).alias("actual")
            ),
            reference.select(columns).with_columns(
                pl.lit(0).alias("actual")
            ),
        ]
    )

    mismatches = (
        comparison.group_by(columns)
        .agg(
            pl.len().alias("rows"),
            pl.col("actual").sum().alias("actual_rows"),
        )
        .filter(
            (pl.col("rows") != 2)
            | (pl.col("actual_rows") != 1)
        )
        .select(pl.len())
        .collect(engine="streaming")
        .item()
    )

    statistics = members.select(
        pl.col("count").sum().alias("term_frequency"),
        pl.col("document_id")
        .n_unique()
        .alias("document_frequency"),
    ).collect(engine="streaming").row(0, named=True)

    document_count = (
        corpus.select(pl.len())
        .collect(engine="streaming")
        .item()
    )

    term_frequency = statistics["term_frequency"]
    document_frequency = statistics["document_frequency"]

    coverage = (
        document_frequency / document_count
        if document_count > 0
        else 0.0
    )

    checks = {
        "members_valid": mismatches == 0,
        "term_frequency_valid": (
            term_frequency == result["term_frequency"]
        ),
        "document_frequency_valid": (
            document_frequency == result["document_frequency"]
        ),
        "document_count_valid": (
            document_count == result["document_count"]
        ),
        "document_coverage_valid": math.isclose(
            coverage,
            result["document_coverage"],
            rel_tol=1e-9,
            abs_tol=1e-12,
        ),
    }

    return {
        "ngram": ngram,
        "n": n,
        "term_frequency": term_frequency,
        "document_frequency": document_frequency,
        "document_count": document_count,
        "document_coverage": coverage,
        "membership_mismatches": mismatches,
        **checks,
        "passed": all(checks.values()),
    }


def sample_source_evidence(
    corpus: pl.LazyFrame,
    members: pl.LazyFrame,
    limit: int = 3,
) -> list[SourceEvidence]:
    """Extract original text from supporting documents."""

    documents = (
        members.select("document_id")
        .unique()
        .join(
            corpus.select(
                "document_id",
                "source_id",
                "text",
            ),
            on="document_id",
            how="inner",
        )
        .sort("document_id")
        .head(limit)
        .collect(engine="streaming")
    )

    return [
        create_source_evidence(
            Document(
                document_id=row["document_id"],
                source_id=row["source_id"],
                text=row["text"],
            ),
            start=0,
            end=len(row["text"]),
        )
        for row in documents.iter_rows(named=True)
    ]
