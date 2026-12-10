"""Native numerical checks, without requiring an encoder or Polars."""
from types import SimpleNamespace
import numpy as np
import pytest
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.metrics import silhouette_score

from Step02_Text_Representation.tfidf_representation import build_tfidf, load_tfidf, save_tfidf
from Step03_Text_Mining.similarity_analysis import similarity_matrix
from Step03_Text_Mining.semantic_mapping import build_mapping
from Step04_Evaluation.mapping_evaluation import evaluate_mapping


@pytest.mark.parametrize("sublinear", [False, True])
def test_tfidf_native_and_roundtrip(tmp_path, sublinear):
    counts = csr_matrix([[3, 1, 5], [1, 3, 5], [0, 2, 4], [0, 0, 0]])
    bow = SimpleNamespace(matrix=counts, document_ids=list("abcd"), vocabulary=["food", "service", "the"], parameters={})
    tfidf = build_tfidf(bow, sublinear_tf=sublinear)
    native = TfidfTransformer(sublinear_tf=sublinear).fit_transform(counts)
    np.testing.assert_allclose(tfidf.matrix.toarray(), native.toarray())
    np.testing.assert_allclose(tfidf.idf, np.log(5 / np.array([3, 4, 4])) + 1)
    assert tfidf.matrix[3].nnz == 0
    save_tfidf(tfidf, tmp_path / "tfidf")
    restored = load_tfidf(tmp_path / "tfidf")
    assert restored.document_ids == bow.document_ids and restored.vocabulary == bow.vocabulary
    assert restored.parameters == tfidf.parameters
    np.testing.assert_array_equal(restored.matrix.toarray(), tfidf.matrix.toarray())
    np.testing.assert_array_equal(restored.idf, tfidf.idf)
    with pytest.raises(FileExistsError):
        save_tfidf(tfidf, tmp_path / "tfidf")


def test_invalid_counts():
    bow = SimpleNamespace(matrix=csr_matrix([[1., -1.]]), document_ids=["a"], vocabulary=["x", "y"], parameters={})
    with pytest.raises(ValueError, match="counts"):
        build_tfidf(bow)


@pytest.mark.parametrize("sparse", [False, True])
def test_cosine_zero_negative_and_ties(sparse):
    data = np.array([[1., 0], [0, 1], [0, 1], [-1, 0], [0, 0]])
    scores = similarity_matrix(csr_matrix(data) if sparse else data)
    expected = np.array([[1, 0, 0, -1], [0, 1, 1, 0], [0, 1, 1, 0], [-1, 0, 0, 1]])
    np.testing.assert_allclose(scores[:4, :4], expected)
    assert np.isnan(scores[4]).all() and np.isnan(scores[:, 4]).all()
    mapping = build_mapping(["a", "c", "b", "d", "e"], scores, top_k=3)
    assert [r["object_id"] for r in mapping["neighbors"]["a"]] == ["b", "c", "d"]
    assert mapping["excluded_object_ids"] == ["e"] and mapping["neighbors"]["e"] == []
    with pytest.raises(ValueError, match="limit"):
        similarity_matrix(data, max_objects=4)


def test_clustering_and_repeat_stability():
    data = np.array([[1., 0], [1., .1], [-1., 0], [-1., -.1]])
    scores = similarity_matrix(data)
    mapping = build_mapping(list("abcd"), scores, n_clusters=2, top_k=1)
    labels = mapping["clusters"]
    assert labels["a"] == labels["b"] != labels["c"] == labels["d"]
    report = evaluate_mapping(scores, scores, mapping, mapping,
                              previous={"lexical": (scores, mapping), "semantic": (scores, mapping)})
    assert report["agreement"]["adjusted_rand_index"] == 1
    assert report["agreement"]["mean_neighbor_jaccard"] == 1
    assert report["stability"]["semantic"]["spearman"]["value"] == pytest.approx(1)
    d = 1 - scores
    np.fill_diagonal(d, 0)
    assert report["semantic_silhouette"]["value"] == pytest.approx(silhouette_score(d, list(labels.values()), metric="precomputed"))


def test_small_or_constant_mapping():
    scores = similarity_matrix(np.ones((2, 3)))
    mapping = build_mapping(["a", "b"], scores, n_clusters=2)
    report = evaluate_mapping(scores, scores, mapping, mapping)
    assert mapping["clusters"] is None
    assert report["agreement"]["spearman"]["reason"] == "requires_three_common_pairs"
    assert report["stability"] is None
    scores = similarity_matrix(np.ones((3, 3)))
    mapping = build_mapping(list("abc"), scores)
    assert evaluate_mapping(scores, scores, mapping, mapping)["agreement"]["spearman"]["reason"] == "constant_scores"


def test_nonfinite_and_invalid_cosine():
    with pytest.raises(ValueError, match="Non-finite"):
        similarity_matrix(np.array([[np.inf, 0]]))
    with pytest.raises(ValueError, match="Invalid cosine"):
        build_mapping(["a", "b"], np.array([[1., .2], [.3, 1.]]))
