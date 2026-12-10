"""Build and publish a provisional mapping from registered BoW and embedding artifacts."""
from dataclasses import asdict
from itertools import combinations
from pathlib import Path
import json
import re

import numpy as np
import polars as pl
from sklearn.preprocessing import normalize
import sklearn
import scipy

from Common.artifact_io import read_json, write_json
from Common.document import Document
from Common.evidence_manager import create_source_evidence
from Common.provenance import verify_provenance
from Common.run_manifest import file_record, write_run_manifest
from Step01_Data_Processing.data_validator import validate_corpus
from Step02_Text_Representation.bow_representation import load_bow
from Step02_Text_Representation.embedding_representation import load_embeddings
from Step02_Text_Representation.tfidf_representation import build_tfidf, save_tfidf
from Step02_Text_Representation.object_representation import build_objects, save_objects
from Step02_Text_Representation.text_preprocessing import build_lexical_analyzer
from Step03_Text_Mining.similarity_analysis import similarity_matrix
from Step03_Text_Mining.semantic_mapping import build_mapping
from Step04_Evaluation.mapping_evaluation import evaluate_mapping


def _verified_inputs(path: Path):
    run = read_json(path)
    if run["method"] != "mapping_inputs":
        raise ValueError("Expected mapping_inputs manifest")
    for record in [run["provenance"], *run["artifacts"]]:
        if file_record(record["path"]) != record:
            raise ValueError("Input artifact or provenance hash mismatch")
    provenance = read_json(Path(run["provenance"]["path"]))
    if (not provenance["validation"]["passed"] or not verify_provenance(provenance)
            or run["corpus_sha256"] != provenance["corpus"]["sha256"]):
        raise ValueError("Invalid input corpus provenance")
    dirs = []
    for filenames in (("bow_matrix.npz", "bow_metadata.json"), ("embedding_matrix.npy", "embedding_metadata.json")):
        matches = [[Path(r["path"]) for r in run["artifacts"] if Path(r["path"]).name == name] for name in filenames]
        if any(len(m) != 1 for m in matches) or matches[0][0].parent != matches[1][0].parent:
            raise ValueError("Exactly one registered matrix and metadata in the same directory required")
        dirs.append(matches[0][0].parent)
    return run, provenance, dirs


def run_mapping(input_manifest: str | Path, output_dir: str | Path, code_commit: str, group_field: str, *,
                top_k: int = 5, n_clusters: int | None = None, top_terms: int = 5, sample_size: int = 2,
                max_documents: int = 100_000, max_objects: int = 200, sublinear_tf: bool = False) -> list[Path]:
    """One bounded mapping run, with separate lexical and semantic scores and raw evidence."""
    if not re.fullmatch(r"[0-9a-f]{40}", code_commit) or min(top_terms, sample_size, top_k, max_documents, max_objects) < 1:
        raise ValueError("Full code commit and positive limits required")
    output, input_path = Path(output_dir).resolve(), Path(input_manifest).resolve()
    if output.exists():
        raise FileExistsError(output)
    input_record = file_record(input_path)
    run, provenance, dirs = _verified_inputs(input_path)
    corpus = pl.scan_parquet(provenance["corpus"]["path"])
    validation = validate_corpus(corpus)
    if validation != provenance["validation"] or not validation["passed"] or validation["document_count"] > max_documents:
        raise ValueError("Invalid corpus or corpus exceeds max_documents")
    bow, embeddings = load_bow(dirs[0]), load_embeddings(dirs[1])
    tfidf = build_tfidf(bow, sublinear_tf=sublinear_tf)
    profiles = build_objects(corpus, tfidf, embeddings, group_field, max_documents=max_documents, max_objects=max_objects)
    ids = profiles.object_ids
    lexical = similarity_matrix(profiles.lexical, max_objects=max_objects)
    semantic = similarity_matrix(profiles.semantic, max_objects=max_objects)
    maps = {name: build_mapping(ids, scores, top_k=top_k, n_clusters=n_clusters)
            for name, scores in (("lexical", lexical), ("semantic", semantic))}
    evaluation = evaluate_mapping(lexical, semantic, maps["lexical"], maps["semantic"])
    docs = {r["document_id"]: Document(**r) for r in corpus.select("document_id", "source_id", "text").collect(engine="streaming").to_dicts()}
    def sample(members):
        return [asdict(create_source_evidence(docs[d], 0, len(docs[d].text))) for d in sorted(members)[:sample_size]]
    objects = [{"object_id": obj, "document_count": len(members), "document_ids": members,
                "sample_source_evidence": sample(members)} for obj, members in zip(ids, profiles.document_ids, strict=True)]
    normalized = normalize(profiles.lexical, norm="l2", copy=True)
    doc_index = {d: i for i, d in enumerate(tfidf.document_ids)}
    member_rows = [[doc_index[d] for d in members] for members in profiles.document_ids]
    # Column lookup over the original sparse counts; only selected terms get evidence.
    counts = bow.matrix.tocsc(copy=True)
    counts.sum_duplicates()
    analyzer = build_lexical_analyzer(stop_words=bow.parameters.get("stop_words"))
    def term_support(i, column):
        members = [tfidf.document_ids[row] for row in member_rows[i] if counts[row, column] > 0]
        quotes = sample(members)
        if any(profiles.vocabulary[column] not in analyzer(q["quote"]) for q in quotes):
            raise ValueError("Shared term not found in sampled source text")
        return {"document_frequency": len(members), "sample_source_evidence": quotes}
    pairs = []
    for i, j in combinations(range(len(ids)), 2):
        product = normalized[i].multiply(normalized[j]).tocoo()
        ranked = sorted(((int(k), float(v)) for k, v in zip(product.col, product.data, strict=True)
                         if v > 0 and np.isfinite(lexical[i, j])),
                        key=lambda x: (-x[1], profiles.vocabulary[x[0]]))
        terms = [{"term": profiles.vocabulary[k], "cosine_contribution": value,
                  "left": term_support(i, k), "right": term_support(j, k)} for k, value in ranked[:top_terms]]
        pairs.append({"left": ids[i], "right": ids[j],
                      "lexical_similarity": float(lexical[i, j]) if np.isfinite(lexical[i, j]) else None,
                      "semantic_similarity": float(semantic[i, j]) if np.isfinite(semantic[i, j]) else None,
                      "shared_lexical_terms": terms, "shared_lexical_term_count": len(ranked),
                      "shared_lexical_contribution_total": float(sum(v for _, v in ranked)) if np.isfinite(lexical[i, j]) else None})
    parameters = {"group_field": group_field, "top_k": top_k, "n_clusters": n_clusters, "top_terms": top_terms,
                  "sample_size": sample_size, "max_documents": max_documents, "max_objects": max_objects,
                  "sublinear_tf": sublinear_tf, "aggregation": "document_mean"}
    report = {"status": "provisional", "parameters": parameters, "input_manifest": input_record,
              "input_run": run, "corpus": provenance["corpus"], "corpus_validation": validation,
              "embedding_diagnostics": embeddings.diagnostics, "representation_parameters": profiles.parameters,
              "versions": {"sklearn": sklearn.__version__, "numpy": np.__version__, "scipy": scipy.__version__},
              "objects": objects, "pairs": pairs, "mappings": maps, "evaluation": evaluation,
              "limitations": ["Shared corpus and representations are not independent experiments.",
                              "Cosines are separate uncalibrated scores, not semantic truth or causal effects.",
                              "Source quotes are deterministic samples, not independent semantic validation.",
                              "IDF is fitted on this entire document scope; object vectors are document means.",
                              "Input manifests record identities, not proof that the model generated the supplied vectors.",
                              "One string-valued group per document; bounded quadratic object comparison.",
                              "Repeat-run stability requires a separately supplied matched prior mapping."]}
    json.dumps(report, allow_nan=False)
    if file_record(input_path) != input_record or _verified_inputs(input_path)[0] != run:
        raise ValueError("Input manifest changed before publication")
    output.mkdir(parents=True, exist_ok=False)
    paths = save_tfidf(tfidf, output / "tfidf") + save_objects(profiles, output / "objects")
    scores_path, report_path, manifest_path = output / "similarities.npz", output / "mapping_evidence.json", output / "run_manifest.json"
    np.savez_compressed(scores_path, lexical=lexical, semantic=semantic)
    write_json(report_path, report)
    paths += [scores_path, report_path]
    if file_record(input_path) != input_record or _verified_inputs(input_path)[0] != run:
        raise ValueError("Input manifest changed during publication; output is not accepted")
    write_run_manifest(manifest_path, "semantic_mapping", parameters, code_commit, run["provenance"]["path"], [input_path, *paths])
    return [*paths, manifest_path]
