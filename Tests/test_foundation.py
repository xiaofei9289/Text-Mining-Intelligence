import json
from dataclasses import asdict
from pathlib import Path

import polars as pl
import pytest

from Common.document import Document
from Common.evidence_manager import (
    create_source_evidence,
    validate_source_evidence,
)
from Common.provenance import file_sha256, verify_provenance
from Common.run_manifest import write_run_manifest
from Step01_Data_Processing.corpus_builder import build_corpus


FIXTURES = Path(__file__).parent / "fixtures"


@pytest.mark.parametrize(
    "filename, schema, id_field, text_field, source_id, term, expected",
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
            "Transformer",
            2,
        ),
    ],
)
def test_foundation(
    tmp_path, filename, schema, id_field,
    text_field, source_id, term, expected,
):
    source = FIXTURES / filename
    output = tmp_path / "corpus.parquet"

    # 1. Build and validate corpus
    provenance = build_corpus(
        source,
        output,
        schema,
        id_field=id_field,
        text_field=text_field,
        source_id=source_id,
        metadata_fields=[
            name for name in schema
            if name not in (id_field, text_field)
        ],
    )

    assert provenance["validation"]["passed"]
    assert provenance["validation"]["document_count"] == 6
    assert verify_provenance(provenance)

    # 2. Check original text preservation
    records = [
        json.loads(line)
        for line in source.read_text(encoding="utf-8").splitlines()
    ]

    corpus = pl.scan_parquet(output)
    data = corpus.collect(engine="streaming")

    assert data["text"].to_list() == [
        record[text_field] for record in records
    ]

    # 3. Perform minimal text analysis
    matches = corpus.filter(
        pl.col("text").str.contains(term, literal=True)
    ).collect(engine="streaming")

    assert matches.height == expected

    # 4. Generate and validate source evidence
    row = matches.row(0, named=True)

    document = Document(
        row["document_id"],
        row["text"],
        row["source_id"],
    )

    start = document.text.index(term)

    evidence = create_source_evidence(
        document, start, start + len(term)
    )

    assert validate_source_evidence(evidence, corpus)

    # 5. Save analysis result and evidence
    artifact = tmp_path / "result.json"

    result = {
        "term": term,
        "document_count": data.height,
        "matching_documents": matches.height,
        "evidence": asdict(evidence),
    }

    artifact.write_text(
        json.dumps(result, indent=2),
        encoding="utf-8",
    )

    # 6. Record experiment
    manifest = write_run_manifest(
        output_path=tmp_path / "run_manifest.json",
        method="literal_text_matching",
        parameters={"term": term},
        code_commit="test-commit",
        provenance_path=output.with_suffix(".provenance.json"),
        artifacts=[artifact],
    )

    assert manifest["corpus_sha256"] == file_sha256(output)
    assert manifest["artifacts"][0]["sha256"] == file_sha256(artifact)
    assert (tmp_path / "run_manifest.json").exists()
