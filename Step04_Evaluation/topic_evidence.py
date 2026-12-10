"""Integrate traceable topic observations without equating overlap with truth."""
from dataclasses import asdict
from pathlib import Path

import numpy as np
import polars as pl

from Common.artifact_io import read_json, write_json
from Common.document import Document
from Common.evidence_manager import create_source_evidence
from Common.provenance import verify_provenance
from Common.run_manifest import file_record, write_run_manifest
from Step01_Data_Processing.data_validator import validate_corpus
from Step02_Text_Representation.text_preprocessing import build_lexical_analyzer
from Step03_Text_Mining.bertopic_modeling import load_bertopic
from Step03_Text_Mining.lda_topic_modeling import load_lda, summarize_topics
from Step03_Text_Mining.ngram_analysis import analyze_ngrams, document_ngram_counts
from Step03_Text_Mining.statistical_evidence import validate_ngram_statistics


def _verified_run(path, method, filenames):
    manifest = read_json(Path(path))
    if manifest["method"] != method:
        raise ValueError(f"Expected {method} run manifest")
    records = [manifest["provenance"], *manifest["artifacts"]]
    if any(file_record(row["path"]) != row for row in records):
        raise ValueError("Input artifact or provenance hash mismatch")
    provenance = read_json(Path(manifest["provenance"]["path"]))
    if (not provenance["validation"]["passed"] or not verify_provenance(provenance)
            or manifest["corpus_sha256"] != provenance["corpus"]["sha256"]):
        raise ValueError("Invalid input corpus provenance")
    artifacts = {}
    for name in filenames:
        matches = [Path(row["path"]) for row in manifest["artifacts"] if Path(row["path"]).name == name]
        if len(matches) != 1:
            raise ValueError(f"Expected exactly one registered {name}")
        artifacts[name] = matches[0]
    if artifacts[filenames[0]].parent != artifacts[filenames[1]].parent:
        raise ValueError("Model data and metadata must share a directory")
    return manifest, provenance, artifacts


def _sample(ids, documents, limit):
    return [asdict(create_source_evidence(documents[doc_id], 0, len(documents[doc_id].text)))
            for doc_id in sorted(ids)[:limit]]


def _topic_rows(summaries, assignments, documents, top_words, sample_size):
    groups = dict(assignments.group_by("topic_id").agg(pl.col("document_id").sort()).iter_rows())
    rows = []
    for topic in summaries:
        topic_id = int(topic["topic_id"])
        if topic_id < 0:
            continue
        ids = groups.get(topic_id, [])
        keywords = list(dict.fromkeys(w["term"] for w in topic["keywords"] if w["term"]))[:top_words]
        rows.append({"topic_id": topic_id, "keywords": keywords, "document_ids": ids,
                     "document_count": len(ids), "document_coverage": len(ids) / len(documents),
                     "sample_source_evidence": _sample(ids, documents, sample_size)})
    if (len({row["topic_id"] for row in rows}) != len(rows)
            or set(groups) - {-1} - {row["topic_id"] for row in rows}):
        raise ValueError("Topic summaries do not match assignments")
    return sorted(rows, key=lambda row: row["topic_id"])


def _evaluation(path, method, parameters, rows, top_words, total, assigned):
    report = read_json(path)
    keywords = {row["topic_id"]: row["keywords"] for row in report["coherence"]["per_topic"]}
    if (report["method"] != method or report["model_parameters"] != parameters
            or report["parameters"]["top_words"] != top_words
            or report["reference_document_count"] != total
            or report["coverage"]["document_count"] != total
            or report["coverage"]["assigned_document_count"] != assigned
            or keywords != {row["topic_id"]: row["keywords"] for row in rows}):
        raise ValueError("Evaluation report does not match topic result or integration scope")
    return report


def _ngram_rows(corpus, terms, documents, sample_size):
    rows = []
    for n in sorted({len(term.split()) for term in terms}):
        selected = [term for term in terms if len(term.split()) == n]
        counts = document_ngram_counts(corpus, n).filter(pl.col("ngram").is_in(selected)).collect(engine="streaming")
        statistics = {row["ngram"]: row for row in analyze_ngrams(corpus, n)
                      .filter(pl.col("ngram").is_in(selected)).collect(engine="streaming").iter_rows(named=True)}
        for term in selected:
            members = counts.filter(pl.col("ngram") == term).sort("document_id")
            stats = statistics.get(term, {"ngram": term, "term_frequency": 0, "document_frequency": 0,
                                          "document_count": len(documents), "document_coverage": 0.0})
            validation = validate_ngram_statistics(corpus, members.lazy(), stats, n)
            if not validation["passed"]:
                raise ValueError(f"N-gram statistics validation failed: {term}")
            rows.append({"statistics": stats, "n": n, "validation": validation,
                         "members": members.select("document_id", "count").to_dicts(),
                         "sample_source_evidence": _sample(members["document_id"].to_list(), documents, sample_size)})
    return sorted(rows, key=lambda row: row["statistics"]["ngram"])


def _overlap(left, right):
    shared = left & right
    union = left | right
    return {"shared_count": len(shared), "union_count": len(union),
            "jaccard": len(shared) / len(union) if union else None}


def build_topic_evidence(lda_manifest_path: str | Path, bertopic_manifest_path: str | Path,
                         ngrams: list[str], *, top_words: int = 10,
                         sample_size: int = 3, max_documents: int = 100_000) -> dict:
    """Compare persisted runs on one corpus; ngrams are explicitly selected candidates."""
    if top_words < 2 or sample_size < 1 or max_documents < 1 or not ngrams:
        raise ValueError("Positive limits, at least two top words and explicit ngrams required")
    analyzer = build_lexical_analyzer()
    if len(set(ngrams)) != len(ngrams) or any(not term or " ".join(analyzer(term)) != term for term in ngrams):
        raise ValueError("N-grams must be unique normalized lexical terms")
    lm, lp, la = _verified_run(lda_manifest_path, "lda", ("lda_matrices.npz", "lda_metadata.json", "topic_evaluation.json"))
    bm, bp, ba = _verified_run(bertopic_manifest_path, "bertopic", ("topic_assignments.parquet", "bertopic_metadata.json", "topic_evaluation.json"))
    if lp["corpus"]["sha256"] != bp["corpus"]["sha256"]:
        raise ValueError("Topic runs must use the same corpus hash")
    source = pl.scan_parquet(lp["corpus"]["path"])
    validation = validate_corpus(source)
    if not validation["passed"] or validation["document_count"] > max_documents:
        raise ValueError("Invalid corpus or corpus exceeds max_documents")
    frame = source.select("document_id", "source_id", "text").collect(engine="streaming")
    documents = {row["document_id"]: Document(**row) for row in frame.to_dicts()}
    corpus = frame.lazy()
    lda = load_lda(la["lda_matrices.npz"].parent)
    bertopic = load_bertopic(ba["topic_assignments.parquet"].parent)
    for ids in (lda.document_ids, bertopic.assignments["document_id"].to_list()):
        if len(ids) != len(documents) or set(ids) != documents.keys():
            raise ValueError("Model document IDs do not match corpus")
    # LDA is a soft model; use argmax solely for this comparison, with ties going to the first topic.
    weights = lda.document_topic
    if (not np.isfinite(weights).all() or (weights < 0).any()
            or not np.allclose(weights[lda.valid_document_mask].sum(axis=1), 1.0)
            or (weights[~lda.valid_document_mask] != 0).any()):
        raise ValueError("Invalid LDA document probabilities")
    labels = np.where(lda.valid_document_mask, weights.argmax(axis=1), -1)
    lda_assignments = pl.DataFrame({"document_id": lda.document_ids, "topic_id": labels})
    bertopic_assignments = bertopic.assignments.select("document_id", "topic_id")
    if bertopic_assignments["topic_id"].null_count() or bertopic_assignments.filter(pl.col("topic_id") < -1).height:
        raise ValueError("Unexpected BERTopic label")
    lrows = _topic_rows(summarize_topics(lda, top_words=top_words, top_documents=1), lda_assignments, documents, top_words, sample_size)
    brows = _topic_rows(bertopic.topics, bertopic_assignments, documents, top_words, sample_size)
    methods = {}
    for method, rows, assignments, model, paths in (
            ("lda", lrows, lda_assignments, lda, la), ("bertopic", brows, bertopic_assignments, bertopic, ba)):
        excluded = assignments.filter(pl.col("topic_id") == -1)["document_id"].sort().to_list()
        methods[method] = {"topics": rows, "excluded_document_ids": excluded,
                           "document_count": len(documents), "assigned_document_count": len(documents) - len(excluded),
                           "diagnostics": model.diagnostics,
                           "evaluation": _evaluation(paths["topic_evaluation.json"], method, model.parameters,
                                                     rows, top_words, len(documents), len(documents) - len(excluded))}
    pairs = []
    for left in lrows:
        for right in brows:
            a, b = set(left["document_ids"]), set(right["document_ids"])
            x, y = set(left["keywords"]), set(right["keywords"])
            pairs.append({"lda_topic_id": left["topic_id"], "bertopic_topic_id": right["topic_id"],
                          "shared_keywords": sorted(x & y), "keyword_overlap": _overlap(x, y),
                          "document_overlap": _overlap(a, b), "shared_document_ids": sorted(a & b),
                          "sample_source_evidence": _sample(a & b, documents, sample_size)})
    lexical = _ngram_rows(corpus, ngrams, documents, sample_size)
    for row in lexical:
        term = row["statistics"]["ngram"]
        ids = {member["document_id"] for member in row["members"]}
        row["topic_associations"] = [
            {"method": method, "topic_id": topic["topic_id"], "exact_keyword_match": term in topic["keywords"],
             "document_overlap": _overlap(ids, set(topic["document_ids"]))}
            for method, result in methods.items() for topic in result["topics"]]
    return {"status": "provisional", "corpus": lp["corpus"], "corpus_validation": validation,
            "input_runs": {"lda": {"manifest": file_record(lda_manifest_path), "run": lm},
                           "bertopic": {"manifest": file_record(bertopic_manifest_path), "run": bm}},
            "parameters": {"top_words": top_words, "sample_size": sample_size, "max_documents": max_documents,
                           "ngrams": ngrams, "lda_membership": "dominant_argmax_first_tie",
                           "bertopic_membership": "assigned_label_excluding_minus_one"},
            "ngram_evidence": lexical, "methods": methods, "topic_pairs": pairs,
            "limitations": ["All topic pairs retained; overlap is descriptive, not semantic validation or a forced match.",
                            "LDA hard membership is derived for comparison; original soft weights remain in input artifact.",
                            "Quotes are deterministic full-document samples, not all members or proof of semantic support.",
                            "N-grams use lexical token adjacency, not necessarily contiguous source substrings.",
                            "Only requested n-grams and available top keywords are compared.",
                            "Evaluation report reference identity is attested by input run, not independently hashed in P2.08.",
                            "Shared corpus and inputs make these complementary observations, not independent replications."]}


def save_topic_evidence(report: dict, output_dir: str | Path, code_commit: str) -> list[Path]:
    """Save the evidence report and register its input manifests using the existing manifest writer."""
    inputs = list(report["input_runs"].values())
    records = [entry["manifest"] for entry in inputs]
    for entry in inputs:
        records.extend([entry["run"]["provenance"], *entry["run"]["artifacts"]])
    if any(file_record(row["path"]) != row for row in records):
        raise ValueError("Input artifact or manifest changed before publication")
    if any(not verify_provenance(read_json(Path(entry["run"]["provenance"]["path"]))) for entry in inputs):
        raise ValueError("Input corpus or source changed before publication")
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=False)
    path = output / "topic_evidence.json"
    manifest_path = output / "run_manifest.json"
    write_json(path, report)
    write_run_manifest(manifest_path, "topic_evidence_integration", report["parameters"], code_commit,
                       inputs[0]["run"]["provenance"]["path"], [path, *(entry["manifest"]["path"] for entry in inputs)])
    return [path, manifest_path]
