"""Shared cosine implementation for sparse lexical and dense semantic profiles."""
import numpy as np
from scipy.sparse import issparse
from scipy.sparse.linalg import norm as sparse_norm
from sklearn.metrics.pairwise import cosine_similarity


def similarity_matrix(matrix, *, max_objects: int = 200) -> np.ndarray:
    """Undefined cosine for zero (or near-zero) vectors is NaN, never a score of zero."""
    if matrix.ndim != 2 or not 0 < matrix.shape[0] <= max_objects or not matrix.shape[1]:
        raise ValueError("Invalid matrix shape or object limit exceeded")
    values = matrix.data if issparse(matrix) else matrix
    if not np.isfinite(values).all():
        raise ValueError("Non-finite object profiles")
    norms = sparse_norm(matrix, axis=1) if issparse(matrix) else np.linalg.norm(matrix, axis=1)
    if not np.isfinite(norms).all():
        raise ValueError("Non-finite profile norms")
    valid = norms > 1e-12
    result = np.full((len(valid), len(valid)), np.nan)
    if valid.any():
        part = np.clip(cosine_similarity(matrix[valid]), -1, 1)
        np.fill_diagonal(part, 1.0)
        result[np.ix_(valid, valid)] = part
    return result
