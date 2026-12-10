"""Run the local Phase 2 acceptance on committed fixtures, not research data.

Run from repository root: python -m Tests.phase2_acceptance OUTPUT CODE_COMMIT
Only the encoder and BERTopic algorithm boundaries are replaced by test doubles.
"""
import argparse
import json
import re
from pathlib import Path
from unittest.mock import patch

import gensim
import numpy as np
import polars as pl

from Common.artifact_io import read_json, write_json
from Common.evidence import SourceEvidence
from Common.evidence_manager import validate_source_evidence
from Common.provenance import verify_provenance
from Common.run_manifest import file_record, write_run_manifest
from Step01_Data_Processing.corpus_builder import build_corpus
from Step01_Data_Processing.data_validator import validate_corpus
from Step02_Text_Representation import embedding_representation as emb
from Step02_Text_Representation.bow_representation import build_bow, load_bow, save_bow
from Step03_Text_Mining import bertopic_modeling as bt
from Step03_Text_Mining.lda_topic_modeling import fit_lda, load_lda, save_lda
from Step03_Text_Mining.ngram_analysis import analyze_ngrams
from Step03_Text_Mining.statistical_evidence import build_ngram_members, validate_ngram_statistics
from Step04_Evaluation.topic_evaluation import evaluate_topics, save_evaluation
from Step04_Evaluation.topic_evidence import build_topic_evidence, save_topic_evidence

FIXTURES = Path(__file__).resolve().parent / "fixtures"
CASES = [
    ("yelp", "yelp_reviews.jsonl", "review_id", "text",
     {"business_id": pl.String, "stars": pl.Int64, "date": pl.String},
     {"food": (4, 4), "food was": (3, 3), "service": (3, 3)},
     [("food", "service"), ("restaurant", "prices")]),
    ("papers", "research_abstracts.jsonl", "paper_id", "abstract",
     {"year": pl.Int64, "journal": pl.String},
     {"transformer": (2, 2), "transformer models": (2, 2), "text": (4, 4)},
     [("transformer", "models"), ("text", "embeddings")]),
]


def verify_run(path, commit, provenance, method):
    run = read_json(path)
    assert run["method"] == method and run["code_commit"] == commit
    assert run["corpus_sha256"] == provenance["corpus"]["sha256"]
    assert read_json(Path(run["provenance"]["path"])) == provenance
    assert verify_provenance(provenance)
    for record in [run["provenance"], *run["artifacts"]]:
        assert file_record(record["path"]) == record
    return run


def run_case(case, output, commit):
    domain, filename, id_field, text_field, metadata, expected, keywords = case
    output.mkdir()
    # Copy the small fixture into the retained output, so provenance remains usable.
    source = output / filename
    source.write_bytes((FIXTURES / filename).read_bytes())
    raw = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines()]
    corpus_path = output / "corpus.parquet"
    provenance_path = corpus_path.with_suffix(".provenance.json")
    provenance = build_corpus(source, corpus_path, {id_field: pl.String, text_field: pl.String, **metadata},
                              id_field, text_field, domain, list(metadata))
    corpus = pl.scan_parquet(corpus_path)
    assert validate_corpus(corpus) == provenance["validation"]
    assert provenance["validation"]["passed"] and verify_provenance(provenance)
    assert file_record(source)["sha256"] == file_record(FIXTURES / filename)["sha256"]
    expected_rows = {f"{domain}:{r[id_field]}": {"text": r[text_field], "source_id": domain,
                     **{k: r[k] for k in metadata}} for r in raw}
    actual_rows = {r.pop("document_id"): r for r in corpus.collect().to_dicts()}
    assert len(raw) == 6 and actual_rows == expected_rows

    # Actual N-gram path: persist all unigram/bigram statistics, check known counts.
    ngram_paths = []
    for n in (1, 2):
        stats_path = output / f"ngram_{n}.parquet"
        analyze_ngrams(corpus, n).sink_parquet(stats_path)
        ngram_paths.append(stats_path)
        stats = pl.read_parquet(stats_path)
        for term, counts in expected.items():
            if len(term.split()) == n:
                row = stats.filter(pl.col("ngram") == term).row(0, named=True)
                assert (row["term_frequency"], row["document_frequency"]) == counts
                assert validate_ngram_statistics(corpus, build_ngram_members(corpus, term, n), row, n)["passed"]
    ngram_run = output / "ngram_run.json"
    write_run_manifest(ngram_run, "ngram", {"n": [1, 2]}, commit, provenance_path, ngram_paths)
    verify_run(ngram_run, commit, provenance, "ngram")

    bow = build_bow(corpus)
    bow_paths = save_bow(bow, output / "bow")
    restored_bow = load_bow(output / "bow")
    assert restored_bow.document_ids == bow.document_ids and restored_bow.vocabulary == bow.vocabulary
    assert restored_bow.parameters == bow.parameters and (restored_bow.matrix != bow.matrix).nnz == 0
    lda = fit_lda(restored_bow, n_topics=2, max_iter=5, random_state=42)
    lda_paths = save_lda(lda, output / "lda")
    restored_lda = load_lda(output / "lda")
    assert restored_lda.document_ids == lda.document_ids and restored_lda.vocabulary == lda.vocabulary
    assert restored_lda.parameters == lda.parameters and restored_lda.diagnostics == lda.diagnostics
    for field in ("document_topic", "topic_word", "valid_document_mask"):
        np.testing.assert_array_equal(getattr(restored_lda, field), getattr(lda, field))

    # Deliberately synthetic, document-keyed vectors and labels. No model inference.
    raw_texts = [r[text_field] for r in raw]
    vectors = dict(zip(raw_texts, [[2, 0], [2, .2], [0, 2], [2, .4], [.2, 2], [-2, 0]], strict=True))
    labels = dict(zip(raw_texts, [0, 0, 1, 0, 1, -1], strict=True))

    class FixtureEncoder:
        def get_sentence_embedding_dimension(self):
            return 2

        def encode(self, texts, **kwargs):
            assert kwargs["prompt"] == "" and kwargs["normalize_embeddings"] is False
            return np.array([vectors[text] for text in texts], dtype=np.float32)

    with patch.object(emb, "_load_encoder", return_value=(FixtureEncoder(), {"actual_method": "test_double"})):
        embeddings = emb.build_embeddings(corpus, model_id="fixture-only", revision="0" * 40,
                                          device="cpu", dtype="float32", max_length=128)
    embedding_paths = emb.save_embeddings(embeddings, output / "embeddings")
    restored_embeddings = emb.load_embeddings(output / "embeddings")
    assert restored_embeddings.document_ids == embeddings.document_ids
    assert restored_embeddings.parameters == embeddings.parameters and restored_embeddings.diagnostics == embeddings.diagnostics
    np.testing.assert_array_equal(restored_embeddings.matrix, embeddings.matrix)
    np.testing.assert_allclose(np.linalg.norm(restored_embeddings.matrix, axis=1), 1, atol=1e-6)

    def fixture_topics(texts, matrix, *args):
        expected_vectors = np.array([vectors[text] for text in texts], dtype=np.float32)
        expected_vectors /= np.linalg.norm(expected_vectors, axis=1, keepdims=True)
        np.testing.assert_allclose(matrix, expected_vectors, atol=1e-6)
        assigned = [labels[text] for text in texts]
        return assigned, [0.0 if t == -1 else .8 for t in assigned], {
            i: [(words[0], .6), (words[1], .4)] for i, words in enumerate(keywords)
        }, {"actual_method": "test_double"}

    with patch.object(bt, "_fit_model", side_effect=fixture_topics):
        bertopic = bt.fit_bertopic(corpus, restored_embeddings, n_neighbors=2, n_components=2,
                                  min_cluster_size=2, min_samples=1, top_words=2)
    bertopic_paths = bt.save_bertopic(bertopic, output / "bertopic")
    restored_bt = bt.load_bertopic(output / "bertopic")
    assert restored_bt.assignments.equals(bertopic.assignments) and restored_bt.topics == bertopic.topics
    assert restored_bt.parameters == bertopic.parameters and restored_bt.diagnostics == bertopic.diagnostics
    assert restored_bt.diagnostics["actual_method"] == "test_double"
    assert restored_bt.diagnostics["embedding_actual_method"] == "test_double"
    assert restored_bt.diagnostics["outlier_count"] == 1

    manifests = {}
    for method, result, paths, vectors_arg in (
        ("lda", restored_lda, bow_paths + lda_paths, None),
        ("bertopic", restored_bt, embedding_paths + bertopic_paths, restored_embeddings),
    ):
        evaluation = evaluate_topics(result, corpus, embeddings=vectors_arg, top_words=2)
        assert evaluation["coherence"]["gensim_version"] == gensim.__version__ == "4.4.0"
        assert evaluation["reference_document_count"] == len(raw)
        json.dumps(evaluation, allow_nan=False)
        evaluation_paths = save_evaluation(evaluation, output / f"{method}_evaluation")
        assert read_json(evaluation_paths[0]) == evaluation
        manifest = output / f"{method}_run.json"
        # Explicit caller-side reference identity; no change to production evaluator.
        parameters = {**result.parameters, "evaluation_reference": file_record(corpus_path),
                      "acceptance_scope": "synthetic_fixture"}
        write_run_manifest(manifest, method, parameters, commit, provenance_path, paths + evaluation_paths)
        verify_run(manifest, commit, provenance, method)
        manifests[method] = manifest

    terms = [*expected, "zzabsentfixtureterm"]
    report = build_topic_evidence(manifests["lda"], manifests["bertopic"], terms, top_words=2, sample_size=2)
    report_path, evidence_run = save_topic_evidence(report, output / "evidence", commit)
    saved = read_json(report_path)
    assert saved == report and saved["status"] == "provisional"
    json.dumps(saved, allow_nan=False)
    run = verify_run(evidence_run, commit, provenance, "topic_evidence_integration")
    assert run["artifacts"] == [file_record(p) for p in (report_path, manifests["lda"], manifests["bertopic"])]
    for row in saved["ngram_evidence"]:
        stats = row["statistics"]
        assert row["validation"]["passed"]
        assert (stats["term_frequency"], stats["document_frequency"]) == expected.get(stats["ngram"], (0, 0))
    groups = [row for method in saved["methods"].values() for row in method["topics"]]
    pairs = saved["topic_pairs"]
    assert len(pairs) == 4
    for row in [*saved["ngram_evidence"], *groups, *pairs]:
        for quote in row["sample_source_evidence"]:
            assert validate_source_evidence(SourceEvidence(**quote), corpus)
    replay = build_topic_evidence(manifests["lda"], manifests["bertopic"], terms, top_words=2, sample_size=2)
    assert replay == saved
    print(f"P210_{domain.upper()}_END_TO_END_PASS", flush=True)
    return {"domain": domain, "document_count": len(raw), "corpus": file_record(corpus_path),
            "ngram_run": file_record(ngram_run), "evidence_run": file_record(evidence_run),
            "topic_pairs": len(pairs), "evidence_status": saved["status"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("code_commit")
    args = parser.parse_args()
    if not re.fullmatch(r"[0-9a-f]{40}", args.code_commit) or not __debug__:
        raise ValueError("Full code commit and enabled assertions required")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    domains = [run_case(case, output / case[0], args.code_commit) for case in CASES]
    write_json(output / "phase2_acceptance.json", {"status": "passed", "scope": "local_fixture_acceptance",
               "code_commit": args.code_commit, "domains": domains, "embedding_backend": "test_double",
               "bertopic_backend": "test_double", "formal_research_run": False,
               "limitations": ["No real encoder or BERTopic algorithm execution", "No real corpus or scale test",
                               "No semantic truth claim; evidence remains provisional"]})
    print("P210_PHASE2_FIXTURE_ACCEPTANCE_PASS", flush=True)


if __name__ == "__main__":
    main()
