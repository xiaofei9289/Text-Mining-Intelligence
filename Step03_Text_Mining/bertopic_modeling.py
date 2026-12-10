import json
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path

import numpy as np
import polars as pl

from sklearn.feature_extraction.text import CountVectorizer

from Step02_Text_Representation.text_preprocessing import (
    build_lexical_analyzer,
)

from Step02_Text_Representation.embedding_representation import (
    EmbeddingRepresentation,
)


@dataclass
class BERTopicResult:
    assignments: pl.DataFrame
    topics: list[dict]
    parameters: dict
    diagnostics: dict


def _fit_model(
    texts,
    matrix,
    n_neighbors,
    n_components,
    min_cluster_size,
    min_samples,
    top_words,
    stop_words,
    random_state,
):
    """Run the actual BERTopic algorithm."""

    from bertopic import BERTopic
    from umap import UMAP
    from hdbscan import HDBSCAN

    umap_model = UMAP(
        n_neighbors=n_neighbors,
        n_components=n_components,
        min_dist=0.0,
        metric="cosine",
        init="random",
        random_state=random_state,
        n_jobs=1,
    )

    cluster_model = HDBSCAN(
        min_cluster_size=min_cluster_size,
        min_samples=min_samples,
        metric="euclidean",
        cluster_selection_method="eom",
        prediction_data=True,
        core_dist_n_jobs=1,
    )

    vectorizer = CountVectorizer(
        analyzer=build_lexical_analyzer(
            stop_words=stop_words,
        ),
        token_pattern=None,
    )

    model = BERTopic(
        embedding_model=None,
        umap_model=umap_model,
        hdbscan_model=cluster_model,
        vectorizer_model=vectorizer,
        top_n_words=top_words,
        calculate_probabilities=False,
        verbose=False,
    )

    labels, strengths = model.fit_transform(
        texts,
        embeddings=matrix,
    )

    return labels, strengths, model.get_topics(), {
        "actual_method": "bertopic",
        "bertopic_version": version("bertopic"),
        "umap_version": version("umap-learn"),
        "hdbscan_version": version("hdbscan"),
    }


def fit_bertopic(
    corpus: pl.LazyFrame,
    representation: EmbeddingRepresentation,
    n_neighbors: int = 15,
    n_components: int = 5,
    min_cluster_size: int = 10,
    min_samples: int = 5,
    top_words: int = 10,
    top_documents: int = 3,
    stop_words: list[str] | None = None,
    random_state: int = 42,
) -> BERTopicResult:
    """Discover topics using precomputed embeddings."""

    matrix = representation.matrix
    document_ids = representation.document_ids
    document_count = len(document_ids)

    if (
        matrix.ndim != 2
        or matrix.shape[0] != document_count
        or matrix.shape[1] < 1
    ):
        raise ValueError(
            "Embedding shape does not match document IDs"
        )

    if len(set(document_ids)) != document_count:
        raise ValueError("Duplicate embedding document IDs")

    if not np.isfinite(matrix).all():
        raise ValueError("Invalid embedding values")

    if (np.linalg.norm(matrix, axis=1) == 0).any():
        raise ValueError("Invalid zero embedding vectors")

    if not 2 <= n_neighbors < document_count:
        raise ValueError("Invalid n_neighbors")

    if not 2 <= min_cluster_size <= document_count:
        raise ValueError("Invalid min_cluster_size")

    if not 1 <= min_samples < document_count:
        raise ValueError("Invalid min_samples")

    if min(n_components, top_words, top_documents) < 1:
        raise ValueError("Parameters must be positive")

    documents = (
        corpus.select("document_id", "text")
        .limit(document_count + 1)
        .collect(engine="streaming")
    )

    if (
        documents.height != document_count
        or documents["document_id"].n_unique()
        != document_count
    ):
        raise ValueError(
            "Corpus and embedding document IDs do not match"
        )

    mapping = pl.DataFrame({
        "document_id": document_ids,
        "embedding_row": range(document_count),
    })

    aligned = (
        mapping.join(
            documents,
            on="document_id",
            how="inner",
        )
        .sort("embedding_row")
    )

    if aligned.height != document_count:
        raise ValueError(
            "Corpus and embedding document IDs do not match"
        )

    texts = aligned["text"].to_list()

    labels, strengths, keywords, backend_info = _fit_model(
        texts,
        matrix,
        n_neighbors,
        n_components,
        min_cluster_size,
        min_samples,
        top_words,
        stop_words,
        random_state,
    )

    labels = np.asarray(labels, dtype=np.int64)
    strengths = np.asarray(strengths, dtype=np.float64)

    if (
        labels.shape != (document_count,)
        or strengths.shape != (document_count,)
    ):
        raise ValueError("Invalid BERTopic output shape")

    if (
        (labels < -1).any()
        or not np.isfinite(strengths).all()
        or (strengths < 0).any()
        or (strengths > 1).any()
    ):
        raise ValueError("Invalid BERTopic results")

    assignments = pl.DataFrame({
        "document_id": document_ids,
        "topic_id": labels,
        "membership_strength": strengths,
    })

    counts = (
        assignments
        .group_by("topic_id")
        .agg(pl.len().alias("document_count"))
        .sort("topic_id")
    )

    topics = {}

    for row in counts.iter_rows(named=True):
        topic_id = row["topic_id"]

        if topic_id == -1:
            continue

        count = row["document_count"]

        topics[topic_id] = {
            "topic_id": topic_id,
            "document_count": count,
            "document_coverage": count / document_count,
            "keywords": [
                {
                    "term": term,
                    "weight": float(weight),
                }
                for term, weight in keywords[topic_id][:top_words]
                if term and weight > 0
            ],
            "representative_documents": [],
        }

    ranked = (
        assignments
        .filter(pl.col("topic_id") >= 0)
        .sort(
            [
                "topic_id",
                "membership_strength",
                "document_id",
            ],
            descending=[False, True, False],
        )
    )

    for row in ranked.iter_rows(named=True):
        representatives = topics[row["topic_id"]][
            "representative_documents"
        ]

        if len(representatives) < top_documents:
            representatives.append({
                "document_id": row["document_id"],
                "membership_strength": row[
                    "membership_strength"
                ],
            })

    outlier_count = int((labels == -1).sum())

    return BERTopicResult(
        assignments=assignments,
        topics=list(topics.values()),
        parameters={
            "n_neighbors": n_neighbors,
            "n_components": n_components,
            "min_cluster_size": min_cluster_size,
            "min_samples": min_samples,
            "top_words": top_words,
            "top_documents": top_documents,
            "stop_words": stop_words,
            "random_state": random_state,
            "calculate_probabilities": False,
            "embedding_parameters": representation.parameters,
        },
        diagnostics={
            **backend_info,
            "embedding_actual_method": (
                representation.diagnostics.get(
                    "actual_method", "unknown"
                )
            ),
            "document_count": document_count,
            "embedding_dimension": matrix.shape[1],
            "topic_count": len(topics),
            "outlier_count": outlier_count,
            "outlier_rate": outlier_count / document_count,
            "assigned_document_count": (
                document_count - outlier_count
            ),
            "document_coverage": (
                document_count - outlier_count
            ) / document_count,
        },
    )


def save_bertopic(
    result: BERTopicResult,
    output_dir: str | Path,
) -> list[Path]:
    """Persist topic assignments and metadata."""

    output_dir = Path(output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

    assignments_path = (
        output_dir / "topic_assignments.parquet"
    )

    metadata_path = (
        output_dir / "bertopic_metadata.json"
    )

    result.assignments.write_parquet(
        assignments_path
    )

    metadata = {
        "topics": result.topics,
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

    return [assignments_path, metadata_path]


def load_bertopic(
    input_dir: str | Path,
) -> BERTopicResult:
    """Load persisted semantic topic results."""

    input_dir = Path(input_dir)

    assignments = pl.read_parquet(
        input_dir / "topic_assignments.parquet"
    )

    metadata = json.loads(
        (input_dir / "bertopic_metadata.json")
        .read_text(encoding="utf-8")
    )

    if (
        assignments.height
        != metadata["diagnostics"]["document_count"]
        or assignments["document_id"].n_unique()
        != assignments.height
    ):
        raise ValueError(
            "Topic assignments do not match metadata"
        )

    return BERTopicResult(
        assignments=assignments,
        topics=metadata["topics"],
        parameters=metadata["parameters"],
        diagnostics=metadata["diagnostics"],
    )
