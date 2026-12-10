import json
from pathlib import Path

import polars as pl
import pytest

from scipy.sparse import isspmatrix_csr

from Step01_Data_Processing.data_loader import (
    standardize_corpus,
)

from Step02_Text_Representation.bow_representation import (
    build_bow,
    save_bow,
    load_bow,
)


FIXTURES = Path(__file__).parent / "fixtures"


def make_corpus(
    texts: list[str] | None = None,
) -> pl.LazyFrame:
    if texts is None:
        texts = [
            "Good food good service.",
            "Good food.",
            "Excellent service.",
        ]

    return pl.LazyFrame(
        {
            "document_id": [
                f"d{i + 1}"
                for i in range(len(texts))
            ],
            "text": texts,
        },
        schema={
            "document_id": pl.String,
            "text": pl.String,
        },
    )


def test_bow_matrix():
    result = build_bow(make_corpus())

    assert isspmatrix_csr(result.matrix)
    assert result.matrix.shape == (3, 4)

    assert result.document_ids == [
        "d1",
        "d2",
        "d3",
    ]

    assert result.vocabulary == [
        "excellent",
        "food",
        "good",
        "service",
    ]

    assert result.matrix.toarray().tolist() == [
        [0, 1, 2, 1],
        [0, 1, 1, 0],
        [1, 0, 0, 1],
    ]

    assert result.matrix.nnz == 7
    assert result.matrix.sum() == 8


def test_shared_preprocessing():
    corpus = make_corpus(
        ["A 5-star meal isn't bad. Café."]
    )

    result = build_bow(corpus)

    assert set(result.vocabulary) == {
        "a",
        "5-star",
        "meal",
        "isn't",
        "bad",
        "café",
    }


def test_vocabulary_filtering():
    result = build_bow(
        make_corpus(),
        min_df=2,
        max_features=1,
    )

    assert result.vocabulary == ["good"]
    assert result.matrix.shape == (3, 1)

    assert result.matrix.toarray().tolist() == [
        [2],
        [1],
        [0],
    ]


def test_zero_feature_document():
    corpus = make_corpus(
        [
            "Good food.",
            "Good service.",
            "Excellent.",
        ]
    )

    result = build_bow(
        corpus,
        min_df=2,
    )

    assert result.document_ids == [
        "d1",
        "d2",
        "d3",
    ]

    assert result.vocabulary == ["good"]

    assert result.matrix.toarray().tolist() == [
        [1],
        [1],
        [0],
    ]


def test_document_limit():
    with pytest.raises(
        ValueError,
        match="max_documents",
    ):
        build_bow(
            make_corpus(),
            max_documents=2,
        )


def test_empty_corpus():
    with pytest.raises(
        ValueError,
        match="empty corpus",
    ):
        build_bow(make_corpus([]))


def test_empty_vocabulary():
    with pytest.raises(ValueError):
        build_bow(
            make_corpus(["!!!", "..."])
        )


def test_save_and_load(tmp_path):
    original = build_bow(
        make_corpus(),
        stop_words=["food"],
    )

    output_dir = tmp_path / "bow"

    artifacts = save_bow(
        original,
        output_dir,
    )

    assert len(artifacts) == 2
    assert all(
        file.is_file()
        for file in artifacts
    )

    restored = load_bow(output_dir)

    assert isspmatrix_csr(restored.matrix)

    assert (
        restored.matrix != original.matrix
    ).nnz == 0

    assert (
        restored.document_ids
        == original.document_ids
    )

    assert (
        restored.vocabulary
        == original.vocabulary
    )

    assert (
        restored.parameters
        == original.parameters
    )

    assert "food" not in restored.vocabulary


def test_no_overwrite(tmp_path):
    result = build_bow(make_corpus())

    output_dir = tmp_path / "bow"

    save_bow(result, output_dir)

    with pytest.raises(FileExistsError):
        save_bow(result, output_dir)


def test_invalid_metadata_shape(tmp_path):
    result = build_bow(make_corpus())

    output_dir = tmp_path / "bow"

    save_bow(result, output_dir)

    metadata_path = (
        output_dir / "bow_metadata.json"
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
        match="Matrix shape",
    ):
        load_bow(output_dir)


@pytest.mark.parametrize(
    "filename,id_field,text_field,source_id,term,expected",
    [
        (
            "yelp_reviews.jsonl",
            "review_id",
            "text",
            "yelp",
            "service",
            3,
        ),
        (
            "research_abstracts.jsonl",
            "paper_id",
            "abstract",
            "papers",
            "transformer",
            2,
        ),
    ],
)
def test_cross_domain_bow(
    tmp_path,
    filename,
    id_field,
    text_field,
    source_id,
    term,
    expected,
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

    result = build_bow(corpus)

    assert result.matrix.shape[0] == 6

    assert result.matrix.shape[1] == len(
        result.vocabulary
    )

    assert len(result.document_ids) == 6

    column_index = result.vocabulary.index(
        term
    )

    column = result.matrix[:, column_index]

    assert column.sum() == expected
    assert column.nnz == expected

    expected_ids = (
        corpus.select("document_id")
        .collect(engine="streaming")
        .get_column("document_id")
        .to_list()
    )

    assert result.document_ids == expected_ids
