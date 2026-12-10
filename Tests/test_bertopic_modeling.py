import os
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from Step01_Data_Processing.data_loader import (
    standardize_corpus,
)

from Step02_Text_Representation.embedding_representation import (
    EmbeddingRepresentation,
)

from Step03_Text_Mining import (
    bertopic_modeling as topic,
)


FIXTURES = Path(__file__).parent / "fixtures"


def make_corpus():
    return pl.LazyFrame({
        "document_id": ["d1", "d2", "d3", "d4"],
        "text": [
            "Good food",
            "Excellent service",
            "Fresh food",
            "Unrelated text",
        ],
    })


def make_representation():
    return EmbeddingRepresentation(
        matrix=np.array([
            [1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ], dtype=np.float32),
        document_ids=["d3", "d1", "d2", "d4"],
        parameters={
            "model_id": "test-model",
        },
        diagnostics={
            "actual_method": "test_double",
        },
    )


@pytest.fixture
def backend(monkeypatch):
    calls = []

    def mock_fit(texts, matrix, *args):
        calls.append({
            "texts": texts,
            "matrix": matrix.copy(),
        })

        if len(texts) == 4:
            labels = [0, 0, 1, -1]
            strengths = [0.8, 0.9, 0.95, 0.0]
        else:
            labels = [0] * len(texts)
            strengths = [0.9] * len(texts)

        keywords = {
            0: [("food", 0.5)],
            1: [("service", 0.6)],
            -1: [("unrelated", 0.4)],
        }

        return labels, strengths, keywords, {
            "actual_method": "test_double",
        }

    monkeypatch.setattr(
        topic,
        "_fit_model",
        mock_fit,
    )

    return calls


def build(
    corpus=None,
    representation=None,
):
    if corpus is None:
        corpus = make_corpus()

    if representation is None:
        representation = make_representation()

    return topic.fit_bertopic(
        corpus,
        representation,
        n_neighbors=2,
        n_components=2,
        min_cluster_size=2,
        min_samples=1,
        top_documents=1,
    )


def test_document_alignment(backend):
    representation = make_representation()

    result = build(
        representation=representation
    )

    assert backend[0]["texts"] == [
        "Fresh food",
        "Good food",
        "Excellent service",
        "Unrelated text",
    ]

    np.testing.assert_array_equal(
        backend[0]["matrix"],
        representation.matrix,
    )

    assert result.assignments[
        "document_id"
    ].to_list() == representation.document_ids

    assert result.assignments[
        "topic_id"
    ].to_list() == [0, 0, 1, -1]

    assert result.topics[0][
        "document_count"
    ] == 2

    assert result.topics[0][
        "document_coverage"
    ] == pytest.approx(0.5)

    assert result.topics[0][
        "representative_documents"
    ][0]["document_id"] == "d1"

    assert result.diagnostics[
        "outlier_rate"
    ] == pytest.approx(0.25)

    assert result.diagnostics[
        "document_coverage"
    ] == pytest.approx(0.75)

    assert result.diagnostics[
        "actual_method"
    ] == "test_double"


def test_representative_ranking(monkeypatch):
    def mock_fit(texts, matrix, *args):
        return [0, 0, 0, -1], [0.9, 0.9, 0.4, 0.0], {
            0: [("food", 0.5)],
        }, {"actual_method": "test_double"}

    monkeypatch.setattr(topic, "_fit_model", mock_fit)
    result = topic.fit_bertopic(
        make_corpus(), make_representation(), n_neighbors=2,
        n_components=2, min_cluster_size=2, min_samples=1, top_documents=2,
    )
    assert result.topics[0]["document_count"] == 3
    assert result.topics[0]["representative_documents"] == [
        {"document_id": "d1", "membership_strength": 0.9},
        {"document_id": "d3", "membership_strength": 0.9},
    ]


def test_all_outliers(monkeypatch):
    def mock_fit(texts, matrix, *args):
        return (
            [-1] * len(texts),
            [0.0] * len(texts),
            {-1: [("text", 1.0)]},
            {"actual_method": "test_double"},
        )

    monkeypatch.setattr(
        topic,
        "_fit_model",
        mock_fit,
    )

    result = build()

    assert result.topics == []
    assert result.diagnostics["topic_count"] == 0
    assert result.diagnostics["outlier_rate"] == 1.0
    assert result.diagnostics["document_coverage"] == 0.0
    assert result.assignments.height == 4


@pytest.mark.parametrize(
    "case",
    ["missing", "wrong_id"],
)
def test_mismatched_document_ids(backend, case):
    corpus = make_corpus()

    if case == "missing":
        corpus = corpus.limit(3)
    else:
        corpus = corpus.with_columns(
            pl.when(pl.col("document_id") == "d4")
            .then(pl.lit("d5"))
            .otherwise(pl.col("document_id"))
            .alias("document_id")
        )

    with pytest.raises(
        ValueError,
        match="document IDs do not match",
    ):
        build(corpus=corpus)

    assert backend == []


def test_duplicate_embedding_ids(backend):
    representation = make_representation()

    representation.document_ids[1] = "d3"

    with pytest.raises(
        ValueError,
        match="Duplicate embedding",
    ):
        build(representation=representation)


@pytest.mark.parametrize(
    "value",
    [0.0, np.nan],
)
def test_invalid_embeddings(backend, value):
    representation = make_representation()
    representation.matrix[0] = value

    with pytest.raises(
        ValueError,
        match="Invalid",
    ):
        build(representation=representation)


def test_save_and_load(backend, tmp_path):
    original = build()
    output_dir = tmp_path / "bertopic"

    artifacts = topic.save_bertopic(
        original,
        output_dir,
    )

    assert len(artifacts) == 2
    assert all(p.is_file() for p in artifacts)

    restored = topic.load_bertopic(output_dir)

    assert restored.assignments.equals(
        original.assignments
    )

    assert restored.topics == original.topics
    assert restored.parameters == original.parameters
    assert restored.diagnostics == original.diagnostics


def test_no_overwrite(backend, tmp_path):
    result = build()
    output_dir = tmp_path / "bertopic"

    topic.save_bertopic(result, output_dir)

    with pytest.raises(FileExistsError):
        topic.save_bertopic(result, output_dir)


@pytest.mark.parametrize(
    "filename,id_field,text_field,source_id",
    [
        (
            "yelp_reviews.jsonl",
            "review_id",
            "text",
            "yelp",
        ),
        (
            "research_abstracts.jsonl",
            "paper_id",
            "abstract",
            "papers",
        ),
    ],
)
def test_cross_domain_topics(
    backend,
    tmp_path,
    filename,
    id_field,
    text_field,
    source_id,
):
    source = pl.scan_ndjson(
        FIXTURES / filename
    )

    corpus = standardize_corpus(
        source,
        id_field=id_field,
        text_field=text_field,
        source_id=source_id,
        metadata_fields=[],
    )

    path = tmp_path / "corpus.parquet"

    corpus.sink_parquet(
        path,
        engine="streaming",
    )

    corpus = pl.scan_parquet(path)

    documents = corpus.select(
        "document_id",
        "text",
    ).collect(engine="streaming")

    representation = EmbeddingRepresentation(
        matrix=np.ones(
            (6, 3),
            dtype=np.float32,
        ),
        document_ids=documents[
            "document_id"
        ].to_list(),
        parameters={},
        diagnostics={
            "actual_method": "test_double",
        },
    )

    result = build(
        corpus,
        representation,
    )

    assert result.assignments.height == 6

    assert result.assignments[
        "document_id"
    ].to_list() == representation.document_ids

    assert backend[0]["texts"] == documents[
        "text"
    ].to_list()

    assert result.diagnostics[
        "document_coverage"
    ] == 1.0


@pytest.mark.skipif(
    os.getenv("TMI_REAL_BERTOPIC") != "1",
    reason="Real BERTopic integration test is opt-in",
)
def test_real_bertopic_pipeline():
    """Run actual clustering on synthetic vectors."""

    rng = np.random.default_rng(42)

    texts = []
    vectors = []

    for center, text in [
        (
            [1.0, 0.0, 0.0],
            "Food taste delicious fresh",
        ),
        (
            [0.0, 1.0, 0.0],
            "Service staff friendly helpful",
        ),
        (
            [0.0, 0.0, 1.0],
            "Price cost expensive value",
        ),
    ]:
        for i in range(20):
            vector = (
                np.asarray(center)
                + rng.normal(0, 0.02, size=3)
            )

            vector /= np.linalg.norm(vector)

            vectors.append(vector)
            texts.append(f"{text} review {i}")

    document_ids = [
        f"d{i}" for i in range(len(texts))
    ]

    corpus = pl.LazyFrame({
        "document_id": document_ids,
        "text": texts,
    })

    representation = EmbeddingRepresentation(
        matrix=np.asarray(
            vectors,
            dtype=np.float32,
        ),
        document_ids=document_ids,
        parameters={},
        diagnostics={
            "actual_method": "synthetic_vectors",
        },
    )

    result = topic.fit_bertopic(
        corpus,
        representation,
        n_neighbors=10,
        n_components=2,
        min_cluster_size=5,
        min_samples=3,
        random_state=42,
    )

    assert result.diagnostics[
        "actual_method"
    ] == "bertopic"

    assert result.diagnostics[
        "embedding_actual_method"
    ] == "synthetic_vectors"

    assert result.assignments.height == 60

    assert result.diagnostics["topic_count"] >= 1

    assert (
        result.diagnostics["assigned_document_count"]
        + result.diagnostics["outlier_count"]
        == 60
    )

    assert sum(
        item["document_count"]
        for item in result.topics
    ) == result.diagnostics[
        "assigned_document_count"
    ]

    assert all(
        item["keywords"]
        for item in result.topics
    )
