
from pathlib import Path

import polars as pl


def load_jsonl(
    file_path: str | Path,
    schema: dict,
) -> pl.LazyFrame:
    """Lazily read a JSONL file."""
    return pl.scan_ndjson(file_path, schema=schema)



def standardize_corpus(
    data: pl.LazyFrame,
    id_field: str,
    text_field: str,
    source_id: str,
    metadata_fields: list[str],
) -> pl.LazyFrame:
    """Map source fields to the standard corpus schema."""
    raw_id = pl.col(id_field).cast(pl.String)

    document_id = (
        pl.when(raw_id.str.strip_chars() != "")
        .then(pl.concat_str([pl.lit(source_id), raw_id], separator=":"))
        .otherwise(None)
    )

    return data.select(
        document_id.alias("document_id"),
        pl.col(text_field).alias("text"),
        pl.lit(source_id).alias("source_id"),
        *[pl.col(name) for name in metadata_fields],
    )
