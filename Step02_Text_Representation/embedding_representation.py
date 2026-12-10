import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl


@dataclass
class EmbeddingRepresentation:
    matrix: np.ndarray
    document_ids: list[str]
    parameters: dict
    diagnostics: dict


def _load_encoder(
    model_id: str,
    revision: str,
    device: str,
    dtype: str,
    max_length: int,
):
    """Load a pretrained Sentence Transformer."""

    import torch
    import transformers
    import sentence_transformers

    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(
        model_id,
        revision=revision,
        device=device,
        trust_remote_code=False,
        model_kwargs={
            "torch_dtype": getattr(torch, dtype),
        },
    )

    if max_length > model.max_seq_length:
        raise ValueError(
            "max_length exceeds model context limit"
        )

    model.max_seq_length = max_length

    diagnostics = {
        "actual_method": "sentence_transformers",
        "device": str(model.device),
        "model_dtype": str(
            next(model.parameters()).dtype
        ),
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "sentence_transformers_version": (
            sentence_transformers.__version__
        ),
    }

    return model, diagnostics


def build_embeddings(
    corpus: pl.LazyFrame,
    model_id: str,
    revision: str,
    device: str = "cuda",
    dtype: str = "bfloat16",
    batch_size: int = 32,
    max_length: int = 2048,
    max_documents: int = 100_000,
) -> EmbeddingRepresentation:
    """Encode original documents into dense embeddings."""

    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError(
            "revision must be a full model commit SHA"
        )

    if min(batch_size, max_length, max_documents) < 1:
        raise ValueError(
            "Batch size, max length and document limit "
            "must be positive"
        )

    documents = (
        corpus.select("document_id", "text")
        .limit(max_documents + 1)
        .collect(engine="streaming")
    )

    if documents.is_empty():
        raise ValueError("Cannot encode empty corpus")

    if documents.height > max_documents:
        raise ValueError(
            "Corpus exceeds max_documents"
        )

    model, diagnostics = _load_encoder(
        model_id,
        revision,
        device,
        dtype,
        max_length,
    )

    dimension = model.get_sentence_embedding_dimension()

    matrix = np.empty(
        (documents.height, dimension),
        dtype=np.float32,
    )

    for start in range(
        0,
        documents.height,
        batch_size,
    ):
        texts = (
            documents.slice(start, batch_size)
            .get_column("text")
            .to_list()
        )

        vectors = model.encode(
            texts,
            batch_size=batch_size,
            prompt="",
            convert_to_numpy=True,
            normalize_embeddings=False,
            show_progress_bar=False,
        )

        vectors = np.asarray(
            vectors,
            dtype=np.float32,
        )

        if vectors.shape != (len(texts), dimension):
            raise ValueError(
                "Unexpected embedding shape"
            )

        norms = np.linalg.norm(
            vectors,
            axis=1,
            keepdims=True,
        )

        if (
            not np.isfinite(vectors).all()
            or not np.isfinite(norms).all()
            or (norms == 0).any()
        ):
            raise ValueError(
                "Invalid embedding vectors"
            )

        matrix[start:start + len(texts)] = (
            vectors / norms
        )

    return EmbeddingRepresentation(
        matrix=matrix,
        document_ids=documents[
            "document_id"
        ].to_list(),
        parameters={
            "model_id": model_id,
            "revision": revision,
            "device": device,
            "dtype": dtype,
            "batch_size": batch_size,
            "max_length": max_length,
            "max_documents": max_documents,
            "prompt": "",
            "normalize_embeddings": True,
            "output_dtype": "float32",
            "truncation_policy": "model_max_length",
        },
        diagnostics={
            **diagnostics,
            "document_count": documents.height,
            "embedding_dimension": dimension,
        },
    )


def save_embeddings(
    representation: EmbeddingRepresentation,
    output_dir: str | Path,
) -> list[Path]:
    """Save embeddings and document mappings."""

    output_dir = Path(output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

    matrix_path = output_dir / "embedding_matrix.npy"
    metadata_path = output_dir / "embedding_metadata.json"

    np.save(
        matrix_path,
        representation.matrix,
        allow_pickle=False,
    )

    metadata = {
        "document_ids": representation.document_ids,
        "parameters": representation.parameters,
        "diagnostics": representation.diagnostics,
    }

    metadata_path.write_text(
        json.dumps(
            metadata,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    return [matrix_path, metadata_path]


def load_embeddings(
    input_dir: str | Path,
) -> EmbeddingRepresentation:
    """Load persisted document embeddings."""

    input_dir = Path(input_dir)

    matrix = np.load(
        input_dir / "embedding_matrix.npy",
        allow_pickle=False,
        mmap_mode="r",
    )

    metadata = json.loads(
        (input_dir / "embedding_metadata.json")
        .read_text(encoding="utf-8")
    )

    document_ids = metadata["document_ids"]
    diagnostics = metadata["diagnostics"]

    if matrix.shape != (
        len(document_ids),
        diagnostics["embedding_dimension"],
    ):
        raise ValueError(
            "Embedding shape does not match metadata"
        )

    if matrix.dtype != np.float32:
        raise ValueError(
            "Embedding matrix must use float32"
        )

    return EmbeddingRepresentation(
        matrix=matrix,
        document_ids=document_ids,
        parameters=metadata["parameters"],
        diagnostics=diagnostics,
    )
