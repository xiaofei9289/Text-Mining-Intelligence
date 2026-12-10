import json
from dataclasses import dataclass
from pathlib import Path

import polars as pl

from scipy.sparse import (
    csr_matrix,
    save_npz,
    load_npz,
)

from sklearn.feature_extraction.text import (
    CountVectorizer,
)

from Step02_Text_Representation.text_preprocessing import (
    build_lexical_analyzer,
)


@dataclass
class BoWRepresentation:
    matrix: csr_matrix
    document_ids: list[str]
    vocabulary: list[str]
    parameters: dict


def build_bow(
    corpus: pl.LazyFrame,
    min_df: int | float = 1,
    max_df: int | float = 1.0,
    max_features: int | None = None,
    stop_words: list[str] | None = None,
    max_documents: int = 100_000,
) -> BoWRepresentation:
    """Build a sparse document-term representation."""

    if max_documents < 1:
        raise ValueError(
            "max_documents must be positive"
        )

    documents = (
        corpus.select("document_id", "text")
        .limit(max_documents + 1)
        .collect(engine="streaming")
    )

    if documents.height > max_documents:
        raise ValueError(
            "Corpus exceeds max_documents. "
            "Select a smaller corpus before building BoW."
        )

    if documents.is_empty():
        raise ValueError("Cannot build BoW from empty corpus")

    analyzer = build_lexical_analyzer(
        stop_words=stop_words
    )

    vectorizer = CountVectorizer(
        analyzer=analyzer,
        token_pattern=None,
        min_df=min_df,
        max_df=max_df,
        max_features=max_features,
    )

    matrix = csr_matrix(
        vectorizer.fit_transform(
            text for text in documents["text"]
        )
    )

    return BoWRepresentation(
        matrix=matrix,
        document_ids=documents[
            "document_id"
        ].to_list(),
        vocabulary=vectorizer.get_feature_names_out().tolist(),
        parameters={
            "min_df": min_df,
            "max_df": max_df,
            "max_features": max_features,
            "stop_words": stop_words,
            "max_documents": max_documents,
            "analyzer": "lexical_unigram",
        },
    )


def save_bow(
    representation: BoWRepresentation,
    output_dir: str | Path,
) -> list[Path]:
    """Save matrix, mappings and representation parameters."""

    output_dir = Path(output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

    matrix_path = output_dir / "bow_matrix.npz"
    metadata_path = output_dir / "bow_metadata.json"

    save_npz(
        matrix_path,
        representation.matrix,
    )

    metadata = {
        "document_ids": representation.document_ids,
        "vocabulary": representation.vocabulary,
        "parameters": representation.parameters,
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


def load_bow(
    input_dir: str | Path,
) -> BoWRepresentation:
    """Load a persisted BoW representation."""

    input_dir = Path(input_dir)

    matrix = csr_matrix(
        load_npz(input_dir / "bow_matrix.npz")
    )

    metadata = json.loads(
        (input_dir / "bow_metadata.json").read_text(
            encoding="utf-8"
        )
    )

    document_ids = metadata["document_ids"]
    vocabulary = metadata["vocabulary"]

    if matrix.shape != (
        len(document_ids),
        len(vocabulary),
    ):
        raise ValueError(
            "Matrix shape does not match metadata"
        )

    return BoWRepresentation(
        matrix=matrix,
        document_ids=document_ids,
        vocabulary=vocabulary,
        parameters=metadata["parameters"],
    )
