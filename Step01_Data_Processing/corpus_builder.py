
import json
from pathlib import Path

import polars as pl

from Common.provenance import file_sha256
from Step01_Data_Processing.data_loader import (
    load_jsonl,
    standardize_corpus,
)
from Step01_Data_Processing.data_validator import validate_corpus


def build_corpus(
    source_path: str | Path,
    output_path: str | Path,
    schema: dict,
    id_field: str,
    text_field: str,
    source_id: str,
    metadata_fields: list[str],
) -> dict:
    """Build a validated Parquet corpus with provenance."""
    source = Path(source_path).resolve()
    output = Path(output_path).resolve()
    manifest = output.with_suffix(".provenance.json")

    if output.exists() or manifest.exists():
        raise FileExistsError("Corpus output already exists")

    source_hash = file_sha256(source)

    data = load_jsonl(source, schema)

    corpus = standardize_corpus(
        data,
        id_field,
        text_field,
        source_id,
        metadata_fields,
    )

    corpus.sink_parquet(output, engine="streaming")

    validation = validate_corpus(pl.scan_parquet(output))

    if not validation["passed"]:
        raise ValueError(f"Invalid corpus: {validation}")

    if file_sha256(source) != source_hash:
        raise ValueError("Source file changed during processing")

    provenance = {
        "source_id": source_id,
        "source": {
            "path": str(source),
            "sha256": source_hash,
        },
        "corpus": {
            "path": str(output),
            "sha256": file_sha256(output),
        },
        "mapping": {
            "id_field": id_field,
            "text_field": text_field,
            "metadata_fields": metadata_fields,
        },
        "schema": {
            name: str(dtype)
            for name, dtype in schema.items()
        },
        "validation": validation,
    }

    manifest.write_text(
        json.dumps(provenance, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    return provenance
