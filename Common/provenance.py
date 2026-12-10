
import hashlib
from pathlib import Path


def file_sha256(file_path: str | Path) -> str:
    """Calculate the SHA256 hash of a file."""
    with open(file_path, "rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def verify_provenance(provenance: dict) -> bool:
    """Verify source and corpus file hashes."""
    return all(
        file_sha256(provenance[name]["path"])
        == provenance[name]["sha256"]
        for name in ("source", "corpus")
    )
