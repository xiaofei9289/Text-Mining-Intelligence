"""Topic quality diagnostics using native library metrics, not a composite score."""
import math
from pathlib import Path

import numpy as np
import polars as pl
import scipy
import sklearn
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import silhouette_score

from Common.artifact_io import write_json
from Step01_Data_Processing.data_loader import collect_documents
from Step02_Text_Representation.embedding_representation import EmbeddingRepresentation
from Step02_Text_Representation.text_preprocessing import TOKEN_PATTERN, build_lexical_analyzer
from Step03_Text_Mining.bertopic_modeling import BERTopicResult
from Step03_Text_Mining.lda_topic_modeling import LDAResult, summarize_topics


def _keywords(result, top_words):
    summaries = (summarize_topics(result, top_words=top_words, top_documents=1)
                 if isinstance(result, LDAResult) else result.topics)
    return {
        int(topic["topic_id"]): list(dict.fromkeys(
            word["term"] for word in topic["keywords"] if word["term"]
        ))[:top_words]
        for topic in summaries if topic["topic_id"] >= 0
    }


def _coherence(keywords, texts, top_words, windows):
    import gensim
    from gensim.corpora import Dictionary
    from gensim.models import CoherenceModel

    dictionary = Dictionary(texts)
    rows = []
    valid = []
    for topic_id, words in keywords.items():
        missing = [word for word in words if word not in dictionary.token2id]
        reason = ("out_of_vocabulary" if missing else
                  "fewer_than_two_keywords" if len(words) < 2 else None)
        row = {"topic_id": topic_id, "keywords": words, "missing_keywords": missing,
               "reason": reason, "c_v": None, "c_npmi": None}
        rows.append(row)
        if reason is None:
            valid.append(row)
    metrics = {}
    for metric, window in windows.items():
        if valid:
            model = CoherenceModel(
                topics=[row["keywords"] for row in valid], texts=texts,
                dictionary=dictionary, coherence=metric, topn=top_words,
                window_size=window, processes=1,
            )
            for row, score in zip(valid, model.get_coherence_per_topic(), strict=True):
                row[metric] = float(score) if math.isfinite(score) else None
        scores = [row[metric] for row in rows if row[metric] is not None]
        metrics[metric] = {
            "mean": float(np.mean(scores)) if scores else None,
            "scored_topic_count": len(scores), "topic_count": len(rows),
        }
    for row in valid:
        if any(row[metric] is None for metric in windows):
            row["reason"] = "non_finite_coherence"
    return {"per_topic": rows, "metrics": metrics,
            "reference_vocabulary_size": len(dictionary), "gensim_version": gensim.__version__}


def _diversity(keywords):
    words = [word for topic in keywords.values() for word in topic]
    unique_count = len(set(words))
    return {"score": unique_count / len(words) if words else None,
            "unique_keyword_count": unique_count, "keyword_count": len(words),
            "topic_count": len(keywords)}


def _stability(before, after):
    """Mean optimal Jaccard similarity, penalizing unmatched topics with zero."""
    left, right = sorted(before), sorted(after)
    matches = []
    if left and right:
        a, b = [set(before[i]) for i in left], [set(after[i]) for i in right]
        similarities = np.array([
            [len(x & y) / len(x | y) if x | y else 0.0 for y in b] for x in a
        ])
        i, j = linear_sum_assignment(similarities, maximize=True)
        matches = [{"before_topic_id": left[x], "after_topic_id": right[y],
                    "jaccard": float(similarities[x, y])} for x, y in zip(i, j)]
    denominator = max(len(left), len(right))
    return {"score": sum(m["jaccard"] for m in matches) / denominator if denominator else None,
            "matches": matches,
            "unmatched_before_topic_ids": sorted(set(left) - {m["before_topic_id"] for m in matches}),
            "unmatched_after_topic_ids": sorted(set(right) - {m["after_topic_id"] for m in matches}),
            "before_topic_count": len(left), "after_topic_count": len(right),
            "method": "optimal_keyword_jaccard_unmatched_zero"}


def _separation(result, embeddings, sample_size, random_state):
    if not isinstance(result, BERTopicResult):
        return {"score": None, "reason": "not_applicable_to_lda"}
    if embeddings is None:
        return {"score": None, "reason": "embeddings_not_provided"}
    ids = result.assignments["document_id"].to_list()
    embedding_ids = embeddings.document_ids
    matrix = embeddings.matrix
    if (matrix.ndim != 2 or matrix.shape[0] != len(embedding_ids)
            or len(set(embedding_ids)) != len(embedding_ids)
            or len(set(ids)) != len(ids) or set(ids) != set(embedding_ids)):
        raise ValueError("Topic assignments and embedding document IDs do not match")
    if ("embedding_parameters" in result.parameters
            and result.parameters["embedding_parameters"] != embeddings.parameters):
        raise ValueError("Embedding parameters do not match topic model")
    lookup = dict(zip(embedding_ids, range(len(embedding_ids))))
    labels = result.assignments["topic_id"].to_numpy()
    # Sort by ID before sampling so the sample is independent of assignment row order.
    valid = np.array(sorted(np.flatnonzero(labels >= 0), key=ids.__getitem__), dtype=int)
    selected = (np.random.default_rng(random_state).choice(valid, sample_size, replace=False)
                if len(valid) > sample_size else valid)
    sample_labels = labels[selected]
    sampled_ids = [ids[i] for i in selected]
    report = {"score": None, "reason": None, "metric": "cosine",
              "eligible_document_count": len(valid), "evaluated_document_count": len(selected),
              "evaluated_topic_count": len(np.unique(sample_labels)),
              "sampled_document_ids": sampled_ids if len(valid) > sample_size else None}
    if not 2 <= report["evaluated_topic_count"] < len(selected):
        report["reason"] = "requires_2_to_n_minus_1_topics"
        return report
    vectors = matrix[[lookup[doc_id] for doc_id in sampled_ids]]
    if not np.isfinite(vectors).all() or (np.linalg.norm(vectors, axis=1) == 0).any():
        raise ValueError("Invalid embedding vectors for silhouette")
    report["score"] = float(silhouette_score(vectors, sample_labels, metric="cosine"))
    return report


def evaluate_topics(
    result: LDAResult | BERTopicResult,
    reference_corpus: pl.LazyFrame,
    *,
    embeddings: EmbeddingRepresentation | None = None,
    previous_result: LDAResult | BERTopicResult | None = None,
    top_words: int = 10,
    reference_stop_words: list[str] | None = None,
    max_documents: int = 100_000,
    silhouette_sample_size: int = 5_000,
    random_state: int = 42,
) -> dict:
    """Evaluate model summaries against an explicit, bounded reference corpus."""
    if top_words < 2 or silhouette_sample_size < 3:
        raise ValueError("top_words >= 2 and silhouette_sample_size >= 3 are required")
    if previous_result is not None and type(previous_result) is not type(result):
        raise ValueError("Stability requires two results of the same model type")
    keywords = _keywords(result, top_words)
    documents = collect_documents(reference_corpus, max_documents)
    analyzer = build_lexical_analyzer(stop_words=reference_stop_words)
    texts = [analyzer(text) for text in documents["text"]]
    windows = {"c_v": 110, "c_npmi": 10}
    lda = isinstance(result, LDAResult)
    diagnostics = result.diagnostics
    total = diagnostics["document_count"]
    assigned = diagnostics["valid_document_count" if lda else "assigned_document_count"]
    return {
        "method": "lda" if lda else "bertopic",
        "parameters": {"top_words": top_words, "reference_stop_words": reference_stop_words,
                       "token_pattern": TOKEN_PATTERN, "lowercase": True,
                       "max_documents": max_documents, "coherence_window_sizes": windows,
                       "coherence_processes": 1, "silhouette_sample_size": silhouette_sample_size,
                       "random_state": random_state},
        "model_parameters": result.parameters,
        "reference_document_count": documents.height,
        "reference_token_count": sum(map(len, texts)),
        "coherence": _coherence(keywords, texts, top_words, windows),
        "diversity": _diversity(keywords),
        "coverage": {"score": assigned / total if total else None,
                     "document_count": total, "assigned_document_count": assigned,
                     "definition": "nonzero_bow_rows" if lda else "non_outlier_assignments"},
        "training_perplexity": diagnostics.get("training_perplexity") if lda else None,
        "semantic_separation": _separation(result, embeddings, silhouette_sample_size, random_state),
        "stability": (_stability(_keywords(previous_result, top_words), keywords)
                      if previous_result is not None else {"score": None, "reason": "previous_result_not_provided"}),
        "previous_model_parameters": previous_result.parameters if previous_result is not None else None,
        "versions": {"numpy": np.__version__, "scipy": scipy.__version__,
                     "sklearn": sklearn.__version__, "polars": pl.__version__},
    }


def save_evaluation(report: dict, output_dir: str | Path) -> list[Path]:
    """Save a JSON artifact for registration in the existing run manifest."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    path = output_dir / "topic_evaluation.json"
    write_json(path, report)
    return [path]
