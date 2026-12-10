import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from Common.evidence import SourceEvidence
from Common.evidence_manager import validate_source_evidence
from Common.run_manifest import file_record, write_run_manifest
from Step01_Data_Processing.corpus_builder import build_corpus
from Step02_Text_Representation.bow_representation import build_bow, save_bow
from Step02_Text_Representation.embedding_representation import EmbeddingRepresentation, save_embeddings
from Step03_Text_Mining import bertopic_modeling as bt
from Step03_Text_Mining.lda_topic_modeling import fit_lda, save_lda
from Step04_Evaluation.topic_evaluation import evaluate_topics, save_evaluation
from Step04_Evaluation.topic_evidence import build_topic_evidence, save_topic_evidence


@pytest.fixture
def experiment(tmp_path, monkeypatch):
    pytest.importorskip("gensim")

    def make(domain="food", all_outliers=False):
        a, b, c, d = ("food", "service", "price", "cost") if domain == "food" else ("model", "embedding", "data", "learning")
        texts = [f"{a} {b} {a}", f"{a} {b}", f"{c} {d} {c}", f"{c} {d}", "!!!", "other"]
        source = tmp_path / "source.jsonl"
        source.write_text("".join(json.dumps({"id": str(i), "text": text}) + "\n" for i, text in enumerate(texts)), encoding="utf-8")
        corpus_path = tmp_path / "corpus.parquet"
        build_corpus(source, corpus_path, {"id": pl.String, "text": pl.String}, "id", "text", domain, [])
        provenance = corpus_path.with_suffix(".provenance.json")
        corpus = pl.scan_parquet(corpus_path)
        bow = build_bow(corpus)
        lda = fit_lda(bow, n_topics=2, max_iter=3)
        matrix = np.array([[1, 0], [1, .1], [0, 1], [.1, 1], [-1, 0], [0, -1]], dtype=np.float32)
        matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)
        # Reverse embedding order to exercise ID alignment, then use explicit test labels.
        embeddings = EmbeddingRepresentation(matrix[::-1].copy(), bow.document_ids[::-1], {"model_id": "test-model"},
                                             {"actual_method": "test_double", "embedding_dimension": 2})
        def fake_fit(texts, vectors, *args):
            labels = [-1] * 6 if all_outliers else [-1, -1, 1, 1, 0, 0]
            return labels, [0.0 if t == -1 else .8 for t in labels], ({} if all_outliers else {
                0: [(a, .5), (b, .4)], 1: [(c, .5), (d, .4)],
            }), {"actual_method": "test_double"}
        monkeypatch.setattr(bt, "_fit_model", fake_fit)
        bertopic = bt.fit_bertopic(corpus, embeddings, n_neighbors=2, n_components=2,
                                  min_cluster_size=2, min_samples=1, top_words=2)
        lda_paths = save_bow(bow, tmp_path / "bow") + save_lda(lda, tmp_path / "lda")
        bertopic_paths = save_embeddings(embeddings, tmp_path / "embeddings") + bt.save_bertopic(bertopic, tmp_path / "bertopic")
        lm, bm = tmp_path / "lda_run.json", tmp_path / "bertopic_run.json"
        for method, model, manifest, paths, vectors in (("lda", lda, lm, lda_paths, None),
                                                       ("bertopic", bertopic, bm, bertopic_paths, embeddings)):
            evaluation = evaluate_topics(model, corpus, embeddings=vectors, top_words=2)
            paths += save_evaluation(evaluation, tmp_path / (method + "_evaluation"))
            write_run_manifest(manifest, method, model.parameters, "test-commit", provenance, paths)
        return lm, bm, corpus, lda, [a, a + " " + b, "missing"], domain
    return make


def integrate(case, **kwargs):
    lm, bm, _, _, terms, _ = case
    return build_topic_evidence(lm, bm, terms, top_words=2, **kwargs)


@pytest.mark.parametrize("domain", ["food", "research"])
def test_cross_domain_evidence(experiment, domain, tmp_path):
    case = experiment(domain)
    _, _, corpus, lda, terms, _ = case
    report = integrate(case, sample_size=1)
    assert report["status"] == "provisional"
    assert report["corpus_validation"]["document_count"] == 6
    lexical = {row["statistics"]["ngram"]: row for row in report["ngram_evidence"]}
    assert lexical[terms[0]]["statistics"]["term_frequency"] == 3
    assert lexical[terms[1]]["statistics"]["document_frequency"] == 2
    assert lexical[terms[0]]["statistics"]["document_coverage"] == pytest.approx(2 / 6)
    assert lexical["missing"]["members"] == []
    assert all(row["validation"]["passed"] for row in lexical.values())
    lrows = report["methods"]["lda"]["topics"]
    brows = report["methods"]["bertopic"]["topics"]
    for row in lrows:
        expected = sorted(lda.document_ids[i] for i in np.flatnonzero(lda.valid_document_mask)
                          if lda.document_topic[i].argmax() == row["topic_id"])
        assert row["document_ids"] == expected
    assert report["methods"]["lda"]["excluded_document_ids"] == [domain + ":4"]
    assert report["methods"]["bertopic"]["excluded_document_ids"] == [domain + ":4", domain + ":5"]
    assert brows[0]["document_ids"] == [domain + ":0", domain + ":1"]
    assert len(report["topic_pairs"]) == len(lrows) * len(brows)
    for pair in report["topic_pairs"]:
        left, right = lrows[pair["lda_topic_id"]], brows[pair["bertopic_topic_id"]]
        a, b = set(left["document_ids"]), set(right["document_ids"])
        assert pair["shared_document_ids"] == sorted(a & b)
        assert pair["document_overlap"]["shared_count"] == len(a & b)
        assert pair["document_overlap"]["union_count"] == len(a | b)
        assert pair["shared_keywords"] == sorted(set(left["keywords"]) & set(right["keywords"]))
    links = lexical[terms[0]]["topic_associations"]
    matched = next(row for row in links if row["method"] == "bertopic" and row["topic_id"] == 0)
    assert matched["exact_keyword_match"] and matched["document_overlap"]["jaccard"] == 1.0
    for row in [*lexical.values(), *lrows, *brows, *report["topic_pairs"]]:
        assert len(row["sample_source_evidence"]) <= 1
        for quote in row["sample_source_evidence"]:
            assert validate_source_evidence(SourceEvidence(**quote), corpus)
    path, manifest = save_topic_evidence(report, tmp_path / "integration", "test-commit")
    assert json.loads(path.read_text()) == report
    saved = json.loads(manifest.read_text())
    assert saved["corpus_sha256"] == report["corpus"]["sha256"]
    assert saved["artifacts"][0] == file_record(path)
    with pytest.raises(FileExistsError):
        save_topic_evidence(report, path.parent, "test-commit")
    json.dumps(report, allow_nan=False)


@pytest.mark.parametrize("filename", ["lda_matrices.npz", "topic_evaluation.json", "corpus.provenance.json"])
def test_reject_tampered_artifact(experiment, filename):
    case = experiment()
    manifest = json.loads(case[0].read_text())
    path = next(Path(row["path"]) for row in [manifest["provenance"], *manifest["artifacts"]]
                if Path(row["path"]).name == filename)
    with path.open("ab") as file:
        file.write(b"changed")
    with pytest.raises(ValueError, match="hash mismatch"):
        integrate(case)


def test_scope_and_report_mismatch(experiment):
    case = experiment()
    with pytest.raises(ValueError, match="max_documents"):
        integrate(case, max_documents=5)
    with pytest.raises(ValueError, match="normalized"):
        build_topic_evidence(case[0], case[1], ["Food"], top_words=2)
    manifest = json.loads(case[0].read_text())
    path = next(Path(row["path"]) for row in manifest["artifacts"] if Path(row["path"]).name == "topic_evaluation.json")
    report = json.loads(path.read_text())
    report["coverage"]["assigned_document_count"] = 0
    path.write_text(json.dumps(report))
    manifest["artifacts"] = [file_record(row["path"]) for row in manifest["artifacts"]]
    case[0].write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="Evaluation report"):
        integrate(case)


def test_all_outliers(experiment):
    report = integrate(experiment(all_outliers=True))
    assert report["methods"]["bertopic"]["assigned_document_count"] == 0
    assert report["methods"]["bertopic"]["topics"] == report["topic_pairs"] == []
    assert len(report["methods"]["bertopic"]["excluded_document_ids"]) == 6
    assert all(row["validation"]["passed"] for row in report["ngram_evidence"])


def test_save_rechecks_input(experiment, tmp_path):
    case = experiment()
    report = integrate(case)
    with case[1].open("ab") as file:
        file.write(b" ")
    with pytest.raises(ValueError, match="changed before publication"):
        save_topic_evidence(report, tmp_path / "integration", "test-commit")
    assert not (tmp_path / "integration").exists()


def test_reject_mismatched_document_ids(experiment):
    case = experiment()
    manifest = json.loads(case[1].read_text())
    path = next(Path(row["path"]) for row in manifest["artifacts"] if Path(row["path"]).name == "topic_assignments.parquet")
    assignments = pl.read_parquet(path).with_columns(pl.concat_str([pl.lit("wrong:"), pl.col("document_id")]).alias("document_id"))
    assignments.write_parquet(path)
    manifest["artifacts"] = [file_record(row["path"]) for row in manifest["artifacts"]]
    case[1].write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="document IDs"):
        integrate(case)
