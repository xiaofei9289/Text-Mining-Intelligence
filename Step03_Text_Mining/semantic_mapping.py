"""Deterministic neighbors and optional average-linkage clustering."""
import numpy as np
from sklearn.cluster import AgglomerativeClustering


def build_mapping(object_ids: list[str], scores: np.ndarray, *, top_k: int = 5,
                  n_clusters: int | None = None) -> dict:
    n = len(object_ids)
    if (n == 0 or len(set(object_ids)) != n or scores.shape != (n, n) or top_k < 1
            or (n_clusters is not None and n_clusters < 2)):
        raise ValueError("Invalid mapping scope or parameters")
    valid = np.isfinite(np.diag(scores))
    expected = valid[:, None] & valid[None, :]
    if (not np.array_equal(np.isfinite(scores), expected) or np.isinf(scores).any()
            or not np.allclose(scores, scores.T, equal_nan=True)
            or (np.abs(scores[expected]) > 1 + 1e-9).any()
            or not np.allclose(np.diag(scores)[valid], 1)):
        raise ValueError("Invalid cosine matrix")
    indices = np.flatnonzero(valid)
    neighbors = {}
    for i, obj in enumerate(object_ids):
        order = sorted((j for j in indices if j != i and valid[i]), key=lambda j: (-scores[i, j], object_ids[j]))
        neighbors[obj] = [{"object_id": object_ids[j], "similarity": float(scores[i, j])} for j in order[:top_k]]
    labels = None
    reason = "not_requested"
    if n_clusters is not None:
        if not 2 <= n_clusters < len(indices):
            reason = "requires_2_to_n_minus_1_clusters"
        else:
            distance = np.clip(1 - scores[np.ix_(indices, indices)], 0, 2)
            distance = (distance + distance.T) / 2
            np.fill_diagonal(distance, 0)
            assignments = AgglomerativeClustering(n_clusters=n_clusters, metric="precomputed", linkage="average").fit_predict(distance)
            labels = {object_ids[i]: int(label) for i, label in zip(indices, assignments, strict=True)}
            reason = None
    return {"object_ids": object_ids, "valid_object_ids": [object_ids[i] for i in indices],
            "excluded_object_ids": [obj for obj, ok in zip(object_ids, valid, strict=True) if not ok],
            "neighbors": neighbors, "clusters": labels, "clustering_unavailable_reason": reason,
            "parameters": {"top_k": top_k, "n_clusters": n_clusters, "cluster_method": "average_linkage_cosine"}}
