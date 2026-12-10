import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import sklearn

from sklearn.decomposition import (
    LatentDirichletAllocation,
)

from Step02_Text_Representation.bow_representation import (
    BoWRepresentation,
)


@dataclass
class LDAResult:
    document_topic: np.ndarray
    topic_word: np.ndarray
    valid_document_mask: np.ndarray
    document_ids: list[str]
    vocabulary: list[str]
    parameters: dict
    diagnostics: dict


def fit_lda(
    representation: BoWRepresentation,
    n_topics: int,
    max_iter: int = 20,
    random_state: int = 42,
    learning_method: str = "batch",
    batch_size: int = 128,
) -> LDAResult:
    """Fit LDA using sparse document-term counts."""

    if n_topics < 1:
        raise ValueError("n_topics must be positive")

    matrix = representation.matrix

    if matrix.shape != (
        len(representation.document_ids),
        len(representation.vocabulary),
    ):
        raise ValueError("Matrix shape does not match metadata")

    valid_mask = (
        np.asarray(matrix.sum(axis=1)).ravel() > 0
    )

    if not valid_mask.any():
        raise ValueError("No valid documents for LDA")

    valid_matrix = matrix[valid_mask]

    model = LatentDirichletAllocation(
        n_components=n_topics,
        max_iter=max_iter,
        random_state=random_state,
        learning_method=learning_method,
        batch_size=batch_size,
        n_jobs=1,
    )

    valid_document_topic = model.fit_transform(
        valid_matrix
    )

    document_topic = np.zeros(
        (matrix.shape[0], n_topics),
        dtype=np.float64,
    )

    document_topic[valid_mask] = valid_document_topic

    topic_word = (
        model.components_
        / model.components_.sum(
            axis=1,
            keepdims=True,
        )
    )

    return LDAResult(
        document_topic=document_topic,
        topic_word=topic_word,
        valid_document_mask=valid_mask,
        document_ids=list(
            representation.document_ids
        ),
        vocabulary=list(
            representation.vocabulary
        ),
        parameters={
            "n_topics": n_topics,
            "max_iter": max_iter,
            "random_state": random_state,
            "learning_method": learning_method,
            "batch_size": batch_size,
            "n_jobs": 1,
            "bow_parameters": representation.parameters,
        },
        diagnostics={
            "document_count": matrix.shape[0],
            "valid_document_count": int(
                valid_mask.sum()
            ),
            "excluded_document_count": int(
                (~valid_mask).sum()
            ),
            "vocabulary_size": matrix.shape[1],
            "n_iter": int(model.n_iter_),
            "training_perplexity": float(
                model.bound_
            ),
            "sklearn_version": sklearn.__version__,
        },
    )


def summarize_topics(
    result: LDAResult,
    top_words: int = 10,
    top_documents: int = 3,
) -> list[dict]:
    """Extract ranked topic words and documents."""

    if top_words < 1 or top_documents < 1:
        raise ValueError(
            "Summary limits must be positive"
        )

    valid_indices = np.flatnonzero(
        result.valid_document_mask
    )

    summaries = []

    for topic_id, word_weights in enumerate(
        result.topic_word
    ):
        word_indices = np.argsort(
            -word_weights,
            kind="stable",
        )[:top_words]

        topic_weights = result.document_topic[
            valid_indices,
            topic_id,
        ]

        ranked_indices = np.argsort(
            -topic_weights,
            kind="stable",
        )[:top_documents]

        document_indices = valid_indices[
            ranked_indices
        ]

        summaries.append(
            {
                "topic_id": topic_id,
                "keywords": [
                    {
                        "term": result.vocabulary[i],
                        "weight": float(
                            word_weights[i]
                        ),
                    }
                    for i in word_indices
                ],
                "representative_documents": [
                    {
                        "document_id": result.document_ids[i],
                        "weight": float(
                            result.document_topic[
                                i,
                                topic_id,
                            ]
                        ),
                    }
                    for i in document_indices
                ],
            }
        )

    return summaries


def save_lda(
    result: LDAResult,
    output_dir: str | Path,
) -> list[Path]:
    """Persist LDA matrices and metadata."""

    output_dir = Path(output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

    matrix_path = output_dir / "lda_matrices.npz"
    metadata_path = output_dir / "lda_metadata.json"

    np.savez_compressed(
        matrix_path,
        document_topic=result.document_topic,
        topic_word=result.topic_word,
        valid_document_mask=result.valid_document_mask,
    )

    metadata = {
        "document_ids": result.document_ids,
        "vocabulary": result.vocabulary,
        "parameters": result.parameters,
        "diagnostics": result.diagnostics,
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


def load_lda(
    input_dir: str | Path,
) -> LDAResult:
    """Load persisted LDA results."""

    input_dir = Path(input_dir)

    with np.load(
        input_dir / "lda_matrices.npz",
        allow_pickle=False,
    ) as matrices:
        document_topic = matrices["document_topic"]
        topic_word = matrices["topic_word"]
        valid_mask = matrices["valid_document_mask"]

    metadata = json.loads(
        (input_dir / "lda_metadata.json").read_text(
            encoding="utf-8"
        )
    )

    document_ids = metadata["document_ids"]
    vocabulary = metadata["vocabulary"]
    n_topics = metadata["parameters"]["n_topics"]

    if (
        document_topic.shape
        != (len(document_ids), n_topics)
        or topic_word.shape
        != (n_topics, len(vocabulary))
        or valid_mask.shape != (len(document_ids),)
        or valid_mask.dtype != np.bool_
    ):
        raise ValueError(
            "LDA matrix shape or mask does not match metadata"
        )

    return LDAResult(
        document_topic=document_topic,
        topic_word=topic_word,
        valid_document_mask=valid_mask,
        document_ids=document_ids,
        vocabulary=vocabulary,
        parameters=metadata["parameters"],
        diagnostics=metadata["diagnostics"],
    )
