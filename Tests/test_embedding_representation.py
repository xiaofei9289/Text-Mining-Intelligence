import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from Step01_Data_Processing.data_loader import (
    standardize_corpus,
)

from Step02_Text_Representation import (
    embedding_representation as embedding,
)


FIXTURES = Path(__file__).parent / "fixtures"
TEST_REVISION = "a" * 40


class MockEncoder:
    def __init__(self):
        self.calls = []

    def get_sentence_embedding_dimension(self):
        return 3

    def encode(self, texts, **kwargs):
        self.calls.append((list(texts), kwargs))

        return np.array(
            [
                [len(text), 1, 2]
                for text in texts
            ],
            dtype=np.float32,
        )


@pytest.fixture
def encoder(monkeypatch):
    model = MockEncoder()

    def load_mock(*args, **kwargs):
        return model, {
            "actual_method": "test_double",
            "device": "test",
        }

    monkeypatch.setattr(
        embedding,
        "_load_encoder",
        load_mock,
    )

    return model


def make_corpus():
    return pl.LazyFrame(
        {
            "document_id": ["d1", "d2", "d3"],
            "text": [
                "Good food!",
                "Excellent Service.",
                "The price is not high.",
            ],
        }
    )


def build(corpus=None, **kwargs):
    if corpus is None:
        corpus = make_corpus()

    return embedding.build_embeddings(
        corpus,
        model_id="test-model",
        revision=TEST_REVISION,
        **kwargs,
    )


def test_embedding_shape_and_mapping(encoder):
    result = build()

    assert result.matrix.shape == (3, 3)
    assert result.matrix.dtype == np.float32

    assert result.document_ids == [
        "d1", "d2", "d3",
    ]

    expected = np.array(
        [10, 1, 2],
        dtype=np.float32,
    )

    expected /= np.linalg.norm(expected)

    np.testing.assert_allclose(
        result.matrix[0],
        expected,
    )

    assert result.diagnostics[
        "actual_method"
    ] == "test_double"


def test_original_text_preserved(encoder):
    build(batch_size=2)

    assert encoder.calls == [(
        ["Good food!", "Excellent Service.", "The price is not high."],
        {
            "batch_size": 2,
            "prompt": "",
            "convert_to_numpy": True,
            "normalize_embeddings": False,
            "show_progress_bar": False,
        },
    )]


def test_normalization(encoder):
    result = build()

    np.testing.assert_allclose(
        np.linalg.norm(
            result.matrix,
            axis=1,
        ),
        np.ones(3),
        atol=1e-6,
    )


def test_model_configuration(encoder):
    result = build(
        device="cuda:0",
        dtype="bfloat16",
        batch_size=2,
        max_length=4096,
    )

    assert result.parameters["model_id"] == (
        "test-model"
    )

    assert result.parameters["revision"] == (
        TEST_REVISION
    )

    assert result.parameters["batch_size"] == 2
    assert result.parameters["max_length"] == 4096
    assert result.parameters["dtype"] == "bfloat16"


def test_document_limit(encoder):
    with pytest.raises(
        ValueError,
        match="max_documents",
    ):
        build(max_documents=2)

    assert encoder.calls == []


def test_empty_corpus(encoder):
    with pytest.raises(
        ValueError,
        match="empty corpus",
    ):
        build(make_corpus().limit(0))


def test_invalid_revision(encoder):
    with pytest.raises(
        ValueError,
        match="commit SHA",
    ):
        embedding.build_embeddings(
            make_corpus(),
            model_id="test-model",
            revision="main",
        )


@pytest.mark.parametrize(
    "value",
    [0.0, np.nan, np.inf],
)
def test_invalid_vectors(
    encoder,
    monkeypatch,
    value,
):
    def invalid_encode(texts, **kwargs):
        return np.full(
            (len(texts), 3),
            value,
            dtype=np.float32,
        )

    monkeypatch.setattr(
        encoder,
        "encode",
        invalid_encode,
    )

    with pytest.raises(
        ValueError,
        match="Invalid embedding",
    ):
        build()


def test_save_and_load(
    encoder,
    tmp_path,
):
    original = build()

    output_dir = tmp_path / "embedding"

    artifacts = embedding.save_embeddings(
        original,
        output_dir,
    )

    assert len(artifacts) == 2

    assert all(
        file.is_file()
        for file in artifacts
    )

    restored = embedding.load_embeddings(
        output_dir
    )

    np.testing.assert_array_equal(
        restored.matrix,
        original.matrix,
    )

    assert isinstance(
        restored.matrix,
        np.memmap,
    )

    assert (
        restored.document_ids
        == original.document_ids
    )

    assert (
        restored.parameters
        == original.parameters
    )

    assert (
        restored.diagnostics
        == original.diagnostics
    )


def test_no_overwrite(
    encoder,
    tmp_path,
):
    result = build()

    output_dir = tmp_path / "embedding"

    embedding.save_embeddings(
        result,
        output_dir,
    )

    with pytest.raises(FileExistsError):
        embedding.save_embeddings(
            result,
            output_dir,
        )


def test_invalid_metadata_shape(
    encoder,
    tmp_path,
):
    result = build()

    output_dir = tmp_path / "embedding"

    embedding.save_embeddings(
        result,
        output_dir,
    )

    metadata_path = (
        output_dir / "embedding_metadata.json"
    )

    metadata = json.loads(
        metadata_path.read_text(
            encoding="utf-8"
        )
    )

    metadata["document_ids"].pop()

    metadata_path.write_text(
        json.dumps(metadata),
        encoding="utf-8",
    )

    with pytest.raises(
        ValueError,
        match="Embedding shape",
    ):
        embedding.load_embeddings(
            output_dir
        )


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
def test_cross_domain_embeddings(
    encoder,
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

    parquet_path = tmp_path / "corpus.parquet"

    corpus.sink_parquet(
        parquet_path,
        engine="streaming",
    )

    corpus = pl.scan_parquet(parquet_path)

    result = build(
        corpus,
        batch_size=2,
    )

    assert result.matrix.shape == (6, 3)

    expected_ids = (
        corpus.select("document_id")
        .collect(engine="streaming")
        .get_column("document_id")
        .to_list()
    )

    assert result.document_ids == expected_ids

    assert len(encoder.calls) == 1
    texts, options = encoder.calls[0]
    assert texts == corpus.select("text").collect(engine="streaming")["text"].to_list()
    assert options["batch_size"] == 2

    np.testing.assert_allclose(
        np.linalg.norm(
            result.matrix,
            axis=1,
        ),
        np.ones(6),
        atol=1e-6,
    )
