"""Aggregate aligned document features using one explicit metadata field."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
from scipy.sparse import csr_matrix, save_npz, load_npz

from Common.artifact_io import read_json, write_json
from Step02_Text_Representation.tfidf_representation import TfidfRepresentation
from Step02_Text_Representation.embedding_representation import EmbeddingRepresentation


@dataclass
class ObjectRepresentation:
    object_ids: list[str]
    document_ids: list[list[str]]
    lexical: csr_matrix
    semantic: np.ndarray
    vocabulary: list[str]
    parameters: dict


def build_objects(corpus: pl.LazyFrame, tfidf: TfidfRepresentation,
                  embeddings: EmbeddingRepresentation, group_field: str, *,
                  max_documents: int = 100_000, max_objects: int = 200) -> ObjectRepresentation:
    """Mean of per-document vectors, equal document weight, one object per document."""
    if (min(max_documents, max_objects) < 1 or group_field == "text"
            or corpus.collect_schema().get(group_field) != pl.String):
        raise ValueError("Use an explicit String group field and positive limits")
    cols = list(dict.fromkeys(["document_id", group_field]))
    frame = corpus.select(cols).limit(max_documents + 1).collect(engine="streaming")
    if not 0 < frame.height <= max_documents:
        raise ValueError("Empty corpus or corpus exceeds max_documents")
    ids = frame["document_id"].to_list()
    groups = frame[group_field].to_list()
    if (len(set(ids)) != len(ids) or any(not x or not x.strip() for x in ids + groups)):
        raise ValueError("Duplicate document ID or missing/blank group")
    for rep in (tfidf, embeddings):
        if len(rep.document_ids) != len(ids) or set(rep.document_ids) != set(ids):
            raise ValueError("Representation document IDs do not match corpus")
        if rep.matrix.shape[0] != len(ids):
            raise ValueError("Representation row count mismatch")
    if (tfidf.matrix.shape[1] != len(tfidf.vocabulary)
            or not np.isfinite(tfidf.matrix.data).all() or (tfidf.matrix.data < 0).any()
            or embeddings.matrix.ndim != 2
            or not embeddings.matrix.shape[1] or not np.isfinite(embeddings.matrix).all()
            or not np.allclose(np.linalg.norm(embeddings.matrix, axis=1), 1, atol=1e-5)):
        raise ValueError("Invalid feature dimensions or non-unit document embeddings")
    objects = sorted(set(groups))
    if len(objects) > max_objects:
        raise ValueError("Corpus exceeds max_objects; select a bounded scope")
    object_index = {x: i for i, x in enumerate(objects)}
    row = np.array([object_index[g] for g in groups])
    counts = np.bincount(row, minlength=len(objects))
    membership = csr_matrix((1.0 / counts[row], (row, np.arange(len(ids)))), shape=(len(objects), len(ids)))
    members = [[] for _ in objects]
    for i, doc_id in zip(row, ids, strict=True):
        members[i].append(doc_id)
    def aligned(rep):
        index = {doc_id: i for i, doc_id in enumerate(rep.document_ids)}
        return rep.matrix[[index[doc_id] for doc_id in ids]]
    return ObjectRepresentation(objects, [sorted(x) for x in members],
                                csr_matrix(membership @ aligned(tfidf)), membership @ aligned(embeddings),
                                list(tfidf.vocabulary), {"group_field": group_field, "aggregation": "document_mean",
                                "max_documents": max_documents, "max_objects": max_objects,
                                "tfidf": tfidf.parameters, "embedding": embeddings.parameters})


def save_objects(result: ObjectRepresentation, output_dir: str | Path) -> list[Path]:
    path = Path(output_dir)
    path.mkdir(parents=True, exist_ok=False)
    lexical, semantic, metadata = path / "lexical_profiles.npz", path / "semantic_profiles.npy", path / "objects.json"
    save_npz(lexical, result.lexical)
    np.save(semantic, result.semantic, allow_pickle=False)
    write_json(metadata, {"object_ids": result.object_ids, "document_ids": result.document_ids,
                          "vocabulary": result.vocabulary, "parameters": result.parameters})
    return [lexical, semantic, metadata]


def load_objects(input_dir: str | Path) -> ObjectRepresentation:
    path = Path(input_dir)
    meta = read_json(path / "objects.json")
    result = ObjectRepresentation(meta["object_ids"], meta["document_ids"],
                                  csr_matrix(load_npz(path / "lexical_profiles.npz")),
                                  np.load(path / "semantic_profiles.npy", allow_pickle=False),
                                  meta["vocabulary"], meta["parameters"])
    n = len(result.object_ids)
    if (n == 0 or len(set(result.object_ids)) != n or len(result.document_ids) != n
            or any(not ids for ids in result.document_ids)
            or len({d for ids in result.document_ids for d in ids}) != sum(map(len, result.document_ids))
            or result.lexical.shape != (n, len(result.vocabulary)) or result.semantic.ndim != 2
            or result.semantic.shape[0] != n):
        raise ValueError("Object profile metadata mismatch")
    return result
