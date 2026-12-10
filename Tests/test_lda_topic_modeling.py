import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from scipy.sparse import csr_matrix

from Step01_Data_Processing.data_loader import (
    standardize_corpus,
)

from Step02_Text_Representation.bow_representation import (
    build_bow,
    BoWRepresentation,
)

from Step03_Text_Mining.lda_topic_modeling import (
    fit_lda,
    summarize_topics,
    save_lda,
    load_lda,
)


FIXTURES = Path(__file__).parent / "fixtures"


def make_bow() -> BoWRepresentation:
    corpus = pl.LazyFrame(
        {
            "document_id": [
                "d1", "d2", "d3",
                "d4", "d5", "d6",
            ],
            "text": [
                "Food taste fresh food",
                "Delicious food fresh taste",
                "Fresh food delicious",
                "Service staff friendly service",
                "Friendly staff excellent service",
                "Excellent service friendly staff",
            ],
        }
    )

    return build_bow(corpus)


def test_topic_distributions():
    bow = make_bow()

    result = fit_lda(
        bow,
        n_topics=2,
    )

    assert result.document_topic.shape == (6, 2)

    assert result.topic_word.shape == (
        2,
        len(bow.vocabulary),
    )

    assert result.document_ids == bow.document_ids
    assert result.vocabulary == bow.vocabulary

    assert result.valid_document_mask.all()

    assert np.isfinite(result.document_topic).all()
    assert np.isfinite(result.topic_word).all()

    assert (result.document_topic >= 0).all()
    assert (result.topic_word >= 0).all()

    np.testing.assert_allclose(
        result.document_topic.sum(axis=1),
        np.ones(6),
    )

    np.testing.assert_allclose(
        result.topic_word.sum(axis=1),
        np.ones(2),
    )

    assert result.diagnostics[
        "training_perplexity"
    ] > 0

    assert np.isfinite(
        result.diagnostics["training_perplexity"]
    )


def test_zero_feature_document():
    corpus = pl.LazyFrame(
        {
            "document_id": ["d1", "d2", "d3"],
            "text": [
                "Good food",
                "Good service",
                "Excellent",
            ],
        }
    )

    bow = build_bow(
        corpus,
        min_df=2,
    )

    result = fit_lda(
        bow,
        n_topics=2,
    )

    assert result.document_ids == [
        "d1", "d2", "d3",
    ]

    assert result.valid_document_mask.tolist() == [
        True, True, False,
    ]

    assert result.document_topic[2].tolist() == [
        0.0, 0.0,
    ]

    assert result.diagnostics[
        "excluded_document_count"
    ] == 1

    summaries = summarize_topics(result)

    for topic in summaries:
        ids = [
            item["document_id"]
            for item in topic[
                "representative_documents"
            ]
        ]

        assert "d3" not in ids


def test_all_zero_documents():
    bow = BoWRepresentation(
        matrix=csr_matrix((3, 2)),
        document_ids=["d1", "d2", "d3"],
        vocabulary=["food", "service"],
        parameters={},
    )

    with pytest.raises(
        ValueError,
        match="No valid documents",
    ):
        fit_lda(bow, n_topics=2)


def test_invalid_topic_count():
    with pytest.raises(
        ValueError,
        match="n_topics",
    ):
        fit_lda(
            make_bow(),
            n_topics=0,
        )


def test_reproducibility():
    bow = make_bow()

    first = fit_lda(
        bow,
        n_topics=2,
        random_state=42,
    )

    second = fit_lda(
        bow,
        n_topics=2,
        random_state=42,
    )

    np.testing.assert_allclose(
        first.document_topic,
        second.document_topic,
    )

    np.testing.assert_allclose(
        first.topic_word,
        second.topic_word,
    )


def test_online_learning():
    result = fit_lda(
        make_bow(),
        n_topics=2,
        learning_method="online",
        batch_size=2,
        max_iter=5,
    )

    assert result.parameters[
        "learning_method"
    ] == "online"

    assert result.document_topic.shape == (6, 2)

    np.testing.assert_allclose(
        result.document_topic.sum(axis=1),
        np.ones(6),
    )


def test_topic_summary():
    result = fit_lda(
        make_bow(),
        n_topics=2,
    )

    summaries = summarize_topics(
        result,
        top_words=3,
        top_documents=2,
    )

    assert len(summaries) == 2

    for topic in summaries:
        topic_id = topic["topic_id"]

        keywords = topic["keywords"]
        documents = topic[
            "representative_documents"
        ]

        assert len(keywords) == 3
        assert len(documents) == 2

        expected_weights = sorted(
            result.topic_word[topic_id],
            reverse=True,
        )[:3]

        np.testing.assert_allclose(
            [item["weight"] for item in keywords],
            expected_weights,
        )

        for item in keywords:
            column = result.vocabulary.index(
                item["term"]
            )

            assert item["weight"] == pytest.approx(
                result.topic_word[topic_id, column]
            )

        for item in documents:
            row = result.document_ids.index(
                item["document_id"]
            )

            assert item["weight"] == pytest.approx(
                result.document_topic[row, topic_id]
            )

        expected_documents = sorted(
            result.document_topic[:, topic_id],
            reverse=True,
        )[:2]

        np.testing.assert_allclose(
            [item["weight"] for item in documents],
            expected_documents,
        )


def test_save_and_load(tmp_path):
    original = fit_lda(
        make_bow(),
        n_topics=2,
    )

    output_dir = tmp_path / "lda"

    artifacts = save_lda(
        original,
        output_dir,
    )

    assert len(artifacts) == 2

    assert all(
        path.is_file()
        for path in artifacts
    )

    restored = load_lda(output_dir)

    np.testing.assert_array_equal(
        restored.document_topic,
        original.document_topic,
    )

    np.testing.assert_array_equal(
        restored.topic_word,
        original.topic_word,
    )

    np.testing.assert_array_equal(
        restored.valid_document_mask,
        original.valid_document_mask,
    )

    assert restored.document_ids == original.document_ids
    assert restored.vocabulary == original.vocabulary
    assert restored.parameters == original.parameters
    assert restored.diagnostics == original.diagnostics

    assert (
        summarize_topics(restored)
        == summarize_topics(original)
    )


def test_no_overwrite(tmp_path):
    result = fit_lda(
        make_bow(),
        n_topics=2,
    )

    output_dir = tmp_path / "lda"

    save_lda(result, output_dir)

    with pytest.raises(FileExistsError):
        save_lda(result, output_dir)


def test_invalid_metadata_shape(tmp_path):
    result = fit_lda(
        make_bow(),
        n_topics=2,
    )

    output_dir = tmp_path / "lda"

    save_lda(result, output_dir)

    metadata_path = (
        output_dir / "lda_metadata.json"
    )

    metadata = json.loads(
        metadata_path.read_text(
            encoding="utf-8"
        )
    )

    metadata["vocabulary"].pop()

    metadata_path.write_text(
        json.dumps(metadata),
        encoding="utf-8",
    )

    with pytest.raises(
        ValueError,
        match="LDA matrix shape",
    ):
        load_lda(output_dir)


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
def test_cross_domain_lda(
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

    corpus_path = tmp_path / "corpus.parquet"

    corpus.sink_parquet(
        corpus_path,
        engine="streaming",
    )

    bow = build_bow(
        pl.scan_parquet(corpus_path)
    )

    result = fit_lda(
        bow,
        n_topics=2,
    )

    assert result.document_topic.shape == (6, 2)

    assert result.topic_word.shape == (
        2,
        len(bow.vocabulary),
    )

    assert result.valid_document_mask.all()

    assert all(
        document_id.startswith(
            f"{source_id}:"
        )
        for document_id in result.document_ids
    )

    np.testing.assert_allclose(
        result.document_topic.sum(axis=1),
        np.ones(6),
    )

    summaries = summarize_topics(
        result,
        top_words=3,
        top_documents=2,
    )

    assert len(summaries) == 2

    assert all(
        len(topic["keywords"]) == 3
        for topic in summaries
    )
