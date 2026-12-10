
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Document:
    """A standardized text document."""

    document_id: str
    text: str
    source_id: str
    metadata: dict[str, Any] = field(default_factory=dict)
