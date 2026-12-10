
from dataclasses import dataclass


@dataclass
class SourceEvidence:
    """A text span referencing an original document."""

    document_id: str
    source_id: str
    start: int
    end: int
    quote: str
