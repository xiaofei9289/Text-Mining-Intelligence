"""Reuse the existing BoW feature space for document-level TF-IDF."""
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from scipy.sparse import csr_matrix, load_npz, save_npz
from sklearn.feature_extraction.text import TfidfTransformer
import sklearn

from Common.artifact_io import read_json, write_json

if TYPE_CHECKING:
    from Step02_Text_Representation.bow_representation import BoWRepresentation


@dataclass
class TfidfRepresentation:
    matrix: csr_matrix
    document_ids: list[str]
    vocabulary: list[str]
    idf: np.ndarray
    parameters: dict


def _validate(result: TfidfRepresentation) -> None:
    m = result.matrix
    if (m.shape != (len(result.document_ids), len(result.vocabulary))
            or not all(m.shape) or len(set(result.document_ids)) != m.shape[0]
            or len(set(result.vocabulary)) != m.shape[1]
            or result.idf.shape != (m.shape[1],)
            or not np.isfinite(result.idf).all() or (result.idf < 1).any()
            or not np.isfinite(m.data).all() or (m.data < 0).any()):
        raise ValueError("Invalid TF-IDF matrix or metadata")


def build_tfidf(bow: 'BoWRepresentation', *, sublinear_tf: bool = False) -> TfidfRepresentation:
    """Fit shared IDF over all corpus documents, including zero BoW rows."""
    counts = csr_matrix(bow.matrix, copy=True)
    if (not np.isfinite(counts.data).all() or (counts.data < 0).any()
            or not np.equal(counts.data, np.floor(counts.data)).all()):
        raise ValueError("BoW must contain nonnegative finite counts")
    counts.sum_duplicates()
    counts.eliminate_zeros()
    model = TfidfTransformer(norm="l2", use_idf=True, smooth_idf=True, sublinear_tf=sublinear_tf)
    matrix = csr_matrix(model.fit_transform(counts))
    result = TfidfRepresentation(matrix, list(bow.document_ids), list(bow.vocabulary), model.idf_,
                                 {"bow_parameters": bow.parameters, "norm": "l2", "smooth_idf": True,
                                  "use_idf": True, "sublinear_tf": sublinear_tf,
                                  "sklearn_version": sklearn.__version__})
    _validate(result)
    return result


def save_tfidf(result: TfidfRepresentation, output_dir: str | Path) -> list[Path]:
    _validate(result)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=False)
    matrix, metadata = output / "tfidf_matrix.npz", output / "tfidf_metadata.json"
    save_npz(matrix, result.matrix)
    write_json(metadata, {"document_ids": result.document_ids, "vocabulary": result.vocabulary,
                          "idf": result.idf.tolist(), "parameters": result.parameters})
    return [matrix, metadata]


def load_tfidf(input_dir: str | Path) -> TfidfRepresentation:
    path = Path(input_dir)
    meta = read_json(path / "tfidf_metadata.json")
    result = TfidfRepresentation(csr_matrix(load_npz(path / "tfidf_matrix.npz")),
                                 meta["document_ids"], meta["vocabulary"], np.asarray(meta["idf"]), meta["parameters"])
    _validate(result)
    return result
