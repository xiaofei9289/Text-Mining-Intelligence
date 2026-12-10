import json
from dataclasses import replace

import numpy as np
import polars as pl
import pytest
from sklearn.metrics import silhouette_score

from Step02_Text_Representation.bow_representation import build_bow
from Step02_Text_Representation.embedding_representation import EmbeddingRepresentation
from Step02_Text_Representation.text_preprocessing import build_lexical_analyzer
from Step03_Text_Mining import bertopic_modeling
from Step03_Text_Mining.lda_topic_modeling import fit_lda, summarize_topics
from Step04_Evaluation.topic_evaluation import (
    _coherence, _diversity, _separation, _stability, evaluate_topics, save_evaluation,
)


@pytest.fixture
def gensim_available():
    return pytest.importorskip("gensim")


def test_lda_cross_domain_evaluation(cross_domain_corpus, gensim_available, tmp_path):
    from gensim.corpora import Dictionary
    from gensim.models import CoherenceModel

    _, corpus = cross_domain_corpus
    result = fit_lda(build_bow(corpus), n_topics=2, max_iter=3)
    report = evaluate_topics(result, corpus, previous_result=result, top_words=3)
    texts = [build_lexical_analyzer()(text) for text in corpus.collect()["text"]]
    words = [[w["term"] for w in topic["keywords"]]
             for topic in summarize_topics(result, top_words=3)]
    for metric, window in (("c_v", 110), ("c_npmi", 10)):
        direct = CoherenceModel(topics=words, texts=texts, dictionary=Dictionary(texts),
                                coherence=metric, window_size=window, topn=3, processes=1)
        scores = direct.get_coherence_per_topic()
        assert [row[metric] for row in report["coherence"]["per_topic"]] == pytest.approx(scores)
        assert report["coherence"]["metrics"][metric]["mean"] == pytest.approx(np.mean(scores))
    assert report["coverage"]["score"] == 1.0
    assert report["training_perplexity"] == result.diagnostics["training_perplexity"]
    assert report["semantic_separation"]["score"] is None
    assert report["stability"]["score"] == 1.0
    path, = save_evaluation(report, tmp_path / "evaluation")
    assert json.loads(path.read_text(encoding="utf-8")) == report
    json.dumps(report, allow_nan=False)
    with pytest.raises(FileExistsError):
        save_evaluation(report, path.parent)


def test_coherence_missing_and_short_keywords(gensim_available):
    keywords = {2: ["food", "service"], 5: ["food", "missing"], 8: ["food"], 9: []}
    result = _coherence(keywords, [["food", "service"], ["food", "other"]],
                        2, {"c_v": 110, "c_npmi": 10})
    rows = result["per_topic"]
    assert rows[0]["c_v"] is not None
    assert rows[1]["missing_keywords"] == ["missing"]
    assert rows[1]["reason"] == "out_of_vocabulary"
    assert rows[2]["reason"] == rows[3]["reason"] == "fewer_than_two_keywords"
    assert all(row["c_v"] is None and row["c_npmi"] is None for row in rows[1:])
    assert result["metrics"]["c_v"]["scored_topic_count"] == 1
    empty = _coherence({}, [[]], 2, {"c_v": 110, "c_npmi": 10})
    assert empty["metrics"]["c_v"]["mean"] is None


def test_diversity_actual_keyword_slots():
    assert _diversity({0: ["a", "b"], 1: ["a"]})["score"] == pytest.approx(2 / 3)
    assert _diversity({})["score"] is None


def test_stability_permutation_and_unmatched_topics():
    before = {0: ["food", "service"], 1: ["model", "embedding"]}
    after = {8: ["model", "embedding"], 9: ["food", "service"], 10: ["other"]}
    result = _stability(before, after)
    assert result["score"] == pytest.approx(2 / 3)
    assert result["unmatched_after_topic_ids"] == [10]
    assert {(row["before_topic_id"], row["after_topic_id"]) for row in result["matches"]} == {(0, 9), (1, 8)}
    assert _stability(before, {})["score"] == 0.0
    assert _stability({}, {})["score"] is None


@pytest.fixture
def semantic_case(monkeypatch):
    ids = ["a", "b", "c", "d", "noise"]
    corpus = pl.LazyFrame({"document_id": ids, "text": [
        "food service", "food restaurant service", "model embedding", "language model embedding", "other",
    ]})
    matrix = np.array([[1, 0], [0.98, 0.1], [0, 1], [0.1, 0.98], [-1, 0]], dtype=np.float32)
    embeddings = EmbeddingRepresentation(matrix, ids, {"model_id": "test-model"}, {"actual_method": "test_double"})

    def mock_fit(texts, vectors, *args):
        return [0, 0, 1, 1, -1], [0.9, 0.8, 0.9, 0.8, 0.0], {
            0: [("food", 0.5), ("service", 0.4)],
            1: [("model", 0.5), ("embedding", 0.4)],
        }, {"actual_method": "test_double"}

    monkeypatch.setattr(bertopic_modeling, "_fit_model", mock_fit)
    result = bertopic_modeling.fit_bertopic(corpus, embeddings, n_neighbors=2,
                                          n_components=2, min_cluster_size=2, min_samples=1)
    # Deliberately reverse the embedding order after fitting.
    reordered = replace(embeddings, matrix=matrix[::-1], document_ids=ids[::-1])
    return corpus, result, reordered, matrix


def test_bertopic_evaluation(semantic_case, gensim_available):
    corpus, result, embeddings, matrix = semantic_case
    report = evaluate_topics(result, corpus, embeddings=embeddings, previous_result=result, top_words=2)
    assert report["coverage"]["score"] == pytest.approx(0.8)
    assert report["diversity"]["score"] == 1.0
    assert report["stability"]["score"] == 1.0
    assert report["coherence"]["metrics"]["c_v"]["scored_topic_count"] == 2
    assert report["semantic_separation"]["evaluated_document_count"] == 4
    expected = silhouette_score(matrix[:4], [0, 0, 1, 1], metric="cosine")
    assert report["semantic_separation"]["score"] == pytest.approx(expected)
    assert report["training_perplexity"] is None
    json.dumps(report, allow_nan=False)


def test_separation_sampling_and_id_alignment(semantic_case):
    _, result, embeddings, _ = semantic_case
    sampled = _separation(result, embeddings, 3, 42)
    assert sampled == _separation(result, embeddings, 3, 42)
    assert sampled["evaluated_document_count"] == 3
    assert "noise" not in sampled["sampled_document_ids"]
    assert _separation(result, None, 3, 42)["reason"] == "embeddings_not_provided"
    bad = replace(embeddings, document_ids=["bad", *embeddings.document_ids[1:]])
    with pytest.raises(ValueError, match="document IDs"):
        _separation(result, bad, 3, 42)
    single = replace(result, assignments=result.assignments.with_columns(pl.lit(0).alias("topic_id")))
    assert _separation(single, embeddings, 5, 42)["score"] is None


def test_all_outliers(semantic_case, gensim_available):
    corpus, result, embeddings, _ = semantic_case
    result = replace(result, topics=[], assignments=result.assignments.with_columns(pl.lit(-1).alias("topic_id")),
                     diagnostics={**result.diagnostics, "assigned_document_count": 0})
    report = evaluate_topics(result, corpus, embeddings=embeddings)
    assert report["coverage"]["score"] == 0.0
    assert report["diversity"]["score"] is None
    assert report["coherence"]["metrics"]["c_npmi"]["mean"] is None
    assert report["semantic_separation"]["score"] is None
