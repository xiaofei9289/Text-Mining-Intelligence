import json
import platform
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import polars as pl

from Common.provenance import (
    file_sha256,
    verify_provenance,
)


def file_record(file_path: str | Path) -> dict:
    """Record a file's identity and content hash."""
    file = Path(file_path).resolve()

    return {
        "path": str(file),
        "sha256": file_sha256(file),
    }


def write_run_manifest(
    output_path: str | Path,
    method: str,
    parameters: dict,
    code_commit: str,
    provenance_path: str | Path,
    artifacts: list[str | Path],
) -> dict:
    """Record an experiment and its data lineage."""
    provenance_file = Path(provenance_path)

    provenance = json.loads(
        provenance_file.read_text(encoding="utf-8")
    )

    if not provenance["validation"]["passed"]:
        raise ValueError("Corpus validation failed")

    if not verify_provenance(provenance):
        raise ValueError("Data integrity check failed")

    manifest = {
        "run_id": uuid4().hex,
        "recorded_at": datetime.now(timezone.utc).isoformat(),
        "method": method,
        "parameters": parameters,
        "code_commit": code_commit,
        "environment": {
            "python": platform.python_version(),
            "polars": pl.__version__,
        },
        "provenance": file_record(provenance_file),
        "corpus_sha256": provenance["corpus"]["sha256"],
        "artifacts": [
            file_record(file) for file in artifacts
        ],
    }

    with open(output_path, "x", encoding="utf-8") as file:
        json.dump(manifest, file, indent=2, ensure_ascii=False)

    return manifest
