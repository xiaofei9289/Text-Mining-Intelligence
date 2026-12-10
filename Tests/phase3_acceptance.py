"""Local cross-domain acceptance, not a real embedding or research run."""
import argparse
import json
import re
from pathlib import Path
from unittest.mock import patch

import numpy as np
import polars as pl
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.metrics.pairwise import cosine_similarity

from Common.artifact_io import read_json, write_json
from Common.evidence import SourceEvidence
from Common.evidence_manager import validate_source_evidence
from Common.run_manifest import file_record, write_run_manifest
from Step01_Data_Processing.corpus_builder import build_corpus
from Step02_Text_Representation.bow_representation import build_bow, save_bow, load_bow
from Step02_Text_Representation import embedding_representation as emb
from Step02_Text_Representation.tfidf_representation import load_tfidf
from Step02_Text_Representation.object_representation import load_objects
from Step04_Evaluation.mapping_evidence import run_mapping
from Tests.phase2_acceptance import FIXTURES, CASES, verify_run


def prepare_inputs(case, output, commit):
    domain, filename, id_field, text_field, metadata, _, _ = case
    group_field = "business_id" if domain == "yelp" else "journal"
    vectors = {"b001": [1., 0.], "b002": [.8, .6], "b003": [-1., 0.],
               "Journal A": [1., 0.], "Journal B": [0., 1.]}
    output.mkdir(parents=True, exist_ok=False)
    source = output / filename
    source.write_bytes((FIXTURES / filename).read_bytes())
    raw = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines()]
    lookup = {r[text_field]: vectors[r[group_field]] for r in raw}
    corpus_path = output / "corpus.parquet"
    provenance = build_corpus(source, corpus_path, {id_field: pl.String, text_field: pl.String, **metadata},
                              id_field, text_field, domain, list(metadata))
    corpus = pl.scan_parquet(corpus_path)
    expected = {f"{domain}:{r[id_field]}": {"text": r[text_field], "source_id": domain,
                                           **{k: r[k] for k in metadata}} for r in raw}
    assert {r.pop("document_id"): r for r in corpus.collect().to_dicts()} == expected
    bow = build_bow(corpus)
    bow_paths = save_bow(bow, output / "bow")

    class FixtureEncoder:
        def get_sentence_embedding_dimension(self):
            return 2

        def encode(self, texts, **kwargs):
            return np.asarray([lookup[text] for text in texts], dtype=np.float32)

    with patch.object(emb, "_load_encoder", return_value=(FixtureEncoder(), {"actual_method": "test_double"})):
        embeddings = emb.build_embeddings(corpus, model_id="fixture-only", revision="0" * 40,
                                          device="cpu", dtype="float32", max_length=128)
    # Reverse rows before persistence to exercise identity alignment in production.
    embeddings.matrix = embeddings.matrix[::-1].copy()
    embeddings.document_ids.reverse()
    embedding_paths = emb.save_embeddings(embeddings, output / "embeddings")
    manifest = output / "mapping_inputs.json"
    write_run_manifest(manifest, "mapping_inputs", {"scope": "synthetic_fixture", "group_field": group_field},
                       commit, corpus_path.with_suffix(".provenance.json"), bow_paths + embedding_paths)
    return manifest, provenance, corpus, group_field, raw, vectors


def run_case(case, output, commit):
    domain, _, id_field, _, _, _, _ = case
    manifest, provenance, corpus, field, raw, vectors = prepare_inputs(case, output, commit)
    output_dir = output / "mapping"
    args = {"top_k": 1, "n_clusters": 2, "top_terms": 3, "sample_size": 2}
    paths = run_mapping(manifest, output_dir, commit, field, **args)
    run = verify_run(output_dir / "run_manifest.json", commit, provenance, "semantic_mapping")
    assert run["artifacts"] == [file_record(manifest), *[file_record(p) for p in paths[:-1]]]
    report = read_json(output_dir / "mapping_evidence.json")
    assert report["status"] == "provisional" and report["embedding_diagnostics"]["actual_method"] == "test_double"
    assert report["input_manifest"] == file_record(manifest)
    bow = load_bow(output / "bow")
    tfidf = load_tfidf(output_dir / "tfidf")
    native = TfidfTransformer().fit_transform(bow.matrix)
    np.testing.assert_allclose(tfidf.matrix.toarray(), native.toarray())
    profiles = load_objects(output_dir / "objects")
    groups = sorted({r[field] for r in raw})
    expected_members = [sorted(f"{domain}:{r[id_field]}" for r in raw if r[field] == g) for g in groups]
    assert profiles.object_ids == groups and profiles.document_ids == expected_members
    assert [r["document_count"] for r in report["objects"]] == list(map(len, expected_members))
    idx = {d: i for i, d in enumerate(bow.document_ids)}
    expected_lexical = np.vstack([np.asarray(native[[idx[d] for d in members]].mean(axis=0)).ravel() for members in expected_members])
    expected_semantic = np.array([vectors[g] for g in groups])
    np.testing.assert_allclose(profiles.lexical.toarray(), expected_lexical, atol=1e-7)
    np.testing.assert_allclose(profiles.semantic, expected_semantic, atol=1e-6)
    with np.load(output_dir / "similarities.npz", allow_pickle=False) as scores:
        np.testing.assert_allclose(scores["lexical"], cosine_similarity(expected_lexical), atol=1e-7)
        np.testing.assert_allclose(scores["semantic"], cosine_similarity(expected_semantic), atol=1e-6)
        expected_scores = [[1., .8, -1.], [.8, 1., -.8], [-1., -.8, 1.]] if domain == "yelp" else [[1., 0.], [0., 1.]]
        np.testing.assert_allclose(scores["semantic"], expected_scores, atol=1e-6)
    assert len(report["pairs"]) == len(groups) * (len(groups) - 1) // 2
    quote_count = 0
    for group in report["objects"]:
        for quote in group["sample_source_evidence"]:
            assert quote["document_id"] in group["document_ids"]
            assert validate_source_evidence(SourceEvidence(**quote), corpus)
            quote_count += 1
    for pair in report["pairs"]:
        assert abs(pair["shared_lexical_contribution_total"] - pair["lexical_similarity"]) < 1e-6
        for term in pair["shared_lexical_terms"]:
            for side in ("left", "right"):
                group = groups.index(pair[side])
                column = bow.vocabulary.index(term["term"])
                expected_df = sum(bow.matrix[idx[d], column] > 0 for d in expected_members[group])
                assert term[side]["document_frequency"] == expected_df
                for quote in term[side]["sample_source_evidence"]:
                    assert quote["document_id"] in expected_members[group]
                    assert validate_source_evidence(SourceEvidence(**quote), corpus)
                    quote_count += 1
    if domain == "yelp":
        clusters = report["mappings"]["semantic"]["clusters"]
        assert clusters["b001"] == clusters["b002"] != clusters["b003"]
        assert report["mappings"]["semantic"]["neighbors"]["b001"][0]["object_id"] == "b002"
    else:
        assert report["mappings"]["semantic"]["clusters"] is None
        assert report["evaluation"]["agreement"]["spearman"]["value"] is None
    replay = output / "replay"
    run_mapping(manifest, replay, commit, field, **args)
    assert read_json(replay / "mapping_evidence.json") == report
    verify_run(replay / "run_manifest.json", commit, provenance, "semantic_mapping")
    print(f"P3_{domain.upper()}_END_TO_END_PASS", flush=True)
    return {"domain": domain, "document_count": len(raw), "object_count": len(groups),
            "pair_count": len(report["pairs"]), "quote_count": quote_count,
            "mapping_run": file_record(output_dir / "run_manifest.json"), "evidence_status": report["status"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("code_commit")
    args = parser.parse_args()
    if not __debug__ or not re.fullmatch(r"[0-9a-f]{40}", args.code_commit):
        raise ValueError("Full code identity and assertions required")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    domains = [run_case(case, output / case[0], args.code_commit) for case in CASES]
    write_json(output / "phase3_acceptance.json", {"status": "passed", "scope": "local_fixture_acceptance",
               "code_commit": args.code_commit, "embedding_backend": "test_double", "formal_research_run": False,
               "domains": domains})
    print("P3_FIXTURE_ACCEPTANCE_PASS", flush=True)


if __name__ == "__main__":
    main()
