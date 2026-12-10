
import polars as pl

from Common.document import Document
from Common.evidence import SourceEvidence


def create_source_evidence(
    document: Document,
    start: int,
    end: int,
) -> SourceEvidence:
    """Create evidence directly from original text."""
    if not 0 <= start < end <= len(document.text):
        raise ValueError("Invalid evidence span")

    return SourceEvidence(
        document_id=document.document_id,
        source_id=document.source_id,
        start=start,
        end=end,
        quote=document.text[start:end],
    )


def validate_source_evidence(
    evidence: SourceEvidence,
    corpus: pl.LazyFrame,
) -> bool:
    """Validate evidence against the actual corpus."""
    records = (
        corpus
        .filter(pl.col("document_id") == evidence.document_id)
        .select("source_id", "text")
        .limit(2)
        .collect(engine="streaming")
    )

    if records.height != 1:
        return False

    source_id, text = records.row(0)

    return (
        source_id == evidence.source_id
        and 0 <= evidence.start < evidence.end <= len(text)
        and text[evidence.start:evidence.end] == evidence.quote
    )
