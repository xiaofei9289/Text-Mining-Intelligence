
import polars as pl


def validate_schema(corpus: pl.LazyFrame) -> None:
    """Validate required corpus columns and types."""
    schema = corpus.collect_schema()

    for name in ["document_id", "text", "source_id"]:
        if name not in schema:
            raise ValueError(f"Missing required column: {name}")

        if schema[name] != pl.String:
            raise ValueError(f"Column must be String: {name}")


def validate_corpus(corpus: pl.LazyFrame) -> dict:
    """Calculate basic corpus quality metrics."""
    validate_schema(corpus)

    result = corpus.select(
        pl.len().alias("document_count"),

        (
            pl.col("document_id")
            .str.strip_chars()
            .eq("")
            .fill_null(True)
        ).sum().alias("invalid_ids"),

        (
            pl.col("text")
            .str.strip_chars()
            .eq("")
            .fill_null(True)
        ).sum().alias("invalid_texts"),

        (
            pl.col("source_id")
            .str.strip_chars()
            .eq("")
            .fill_null(True)
        ).sum().alias("invalid_sources"),

        (
            pl.len() - pl.col("document_id").n_unique()
        ).alias("duplicate_ids"),

    ).collect(engine="streaming").row(0, named=True)

    result["passed"] = (
        result["document_count"] > 0
        and result["invalid_ids"] == 0
        and result["invalid_texts"] == 0
        and result["invalid_sources"] == 0
        and result["duplicate_ids"] == 0
    )

    return result
