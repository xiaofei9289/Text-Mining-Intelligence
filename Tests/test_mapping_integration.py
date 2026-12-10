"""Focused integration failure paths and aggregation edge cases."""
from dataclasses import replace
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from scipy.sparse import csr_matrix

from Common.artifact_io import read_json, write_json
from Common.run_manifest import file_record
from Step02_Text_Representation.tfidf_representation import TfidfRepresentation
from Step02_Text_Representation.embedding_representation import EmbeddingRepresentation
from Step02_Text_Representation.object_representation import build_objects
from Step03_Text_Mining.similarity_analysis import similarity_matrix
from Step04_Evaluation.mapping_evidence import run_mapping
from Tests.phase3_acceptance import prepare_inputs, CASES


@pytest.fixture
def grouping():
    corpus = pl.DataFrame({"document_id": ["d1", "d2", "d3", "d4"], "group": ["b", "a", "a", "b"]}).lazy()
    tfidf = TfidfRepresentation(csr_matrix([[1., 0], [0, 0], [0, 0], [0, 1]]), ["d1", "d2", "d3", "d4"],
                                 ["x", "y"], np.ones(2), {})
    embedding = EmbeddingRepresentation(np.array([[0., 1], [-1, 0], [1, 0], [0, 1]], dtype=np.float32),
                                        ["d4", "d3", "d2", "d1"], {}, {})
    return corpus, tfidf, embedding


def test_reordered_ids_zero_groups_and_limits(grouping):
    corpus, tfidf, embedding = grouping
    objects = build_objects(corpus, tfidf, embedding, "group")
    assert objects.object_ids == ["a", "b"] and objects.document_ids == [["d2", "d3"], ["d1", "d4"]]
    np.testing.assert_allclose(objects.lexical.toarray(), [[0, 0], [.5, .5]])
    np.testing.assert_allclose(objects.semantic, [[0, 0], [0, 1]])
    assert np.isnan(similarity_matrix(objects.lexical)[0]).all()
    assert np.isnan(similarity_matrix(objects.semantic)[0]).all()
    unequal = corpus.with_columns(pl.when(pl.col("document_id") == "d2").then(pl.lit("b")).otherwise(pl.col("group")).alias("group"))
    means = build_objects(unequal, tfidf, embedding, "group")
    assert list(map(len, means.document_ids)) == [1, 3]
    np.testing.assert_allclose(means.lexical.toarray(), [[0, 0], [1/3, 1/3]])
    np.testing.assert_allclose(means.semantic, [[-1, 0], [1/3, 2/3]])
    with pytest.raises(ValueError, match="max_objects"):
        build_objects(corpus, tfidf, embedding, "group", max_objects=1)
    with pytest.raises(ValueError, match="max_documents"):
        build_objects(corpus, tfidf, embedding, "group", max_documents=3)


@pytest.mark.parametrize("kind", ["missing_group", "duplicate_id", "wrong_ids", "wrong_norm"])
def test_reject_bad_alignment(grouping, kind):
    corpus, tfidf, embedding = grouping
    if kind == "missing_group":
        corpus = corpus.with_columns(pl.lit(None, dtype=pl.String).alias("group"))
    elif kind == "duplicate_id":
        corpus = corpus.with_columns(pl.lit("same").alias("document_id"))
    elif kind == "wrong_ids":
        embedding = replace(embedding, document_ids=["d4", "d3", "d2", "wrong"])
    else:
        embedding = replace(embedding, matrix=embedding.matrix * 2)
    with pytest.raises(ValueError):
        build_objects(corpus, tfidf, embedding, "group")


@pytest.mark.parametrize("target", ["matrix", "source", "ids"])
def test_reject_tampered_mapping_inputs(tmp_path, target):
    commit = "a" * 40
    manifest, provenance, _, field, _, _ = prepare_inputs(CASES[0], tmp_path / "inputs", commit)
    run = read_json(manifest)
    if target == "matrix":
        path = next(Path(r["path"]) for r in run["artifacts"] if r["path"].endswith("bow_matrix.npz"))
        with path.open("ab") as f:
            f.write(b"tampered")
    elif target == "source":
        with Path(provenance["source"]["path"]).open("ab") as f:
            f.write(b"tampered")
    else:
        entry = next(r for r in run["artifacts"] if r["path"].endswith("embedding_metadata.json"))
        path = Path(entry["path"])
        metadata = read_json(path)
        metadata["document_ids"][0] = "wrong"
        write_json(path, metadata)
        entry.update(file_record(path))
        write_json(manifest, run)
    with pytest.raises(ValueError):
        run_mapping(manifest, tmp_path / "output", commit, field)
    assert not (tmp_path / "output").exists()
