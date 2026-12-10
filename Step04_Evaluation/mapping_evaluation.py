"""Compare representations without claiming a ground-truth semantic score."""
import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import adjusted_rand_score, silhouette_score


def _separation(scores, mapping):
    labels = mapping["clusters"]
    if labels is None:
        return {"value": None, "reason": mapping["clustering_unavailable_reason"]}
    indices = [i for i, obj in enumerate(mapping["object_ids"]) if obj in labels]
    d = np.clip(1 - scores[np.ix_(indices, indices)], 0, 2)
    d = (d + d.T) / 2
    np.fill_diagonal(d, 0)
    return {"value": float(silhouette_score(d, [labels[mapping["object_ids"][i]] for i in indices], metric="precomputed")), "reason": None}


def compare_mappings(left_scores: np.ndarray, right_scores: np.ndarray, left: dict, right: dict) -> dict:
    """Shared comparison for cross-representation agreement or repeat-run stability.

    Repeat-run callers must establish matching corpus, method and scope separately.
    """
    ids = left["object_ids"]
    if (ids != right["object_ids"] or left_scores.shape != right_scores.shape
            or left_scores.shape != (len(ids), len(ids))):
        raise ValueError("Mappings must share ordered object IDs")
    i, j = np.triu_indices(len(ids), 1)
    a, b = left_scores[i, j], right_scores[i, j]
    common = np.isfinite(a) & np.isfinite(b)
    a, b = a[common], b[common]
    correlation = None
    reason = "requires_three_common_pairs"
    if len(a) >= 3:
        reason = "constant_scores"
        if np.ptp(a) > 1e-12 and np.ptp(b) > 1e-12:
            correlation = float(spearmanr(a, b).statistic)
            reason = None
    common_ids = sorted(set(left["valid_object_ids"]) & set(right["valid_object_ids"]))
    overlaps = []
    for obj in common_ids:
        x, y = ({r["object_id"] for r in m["neighbors"][obj]} for m in (left, right))
        overlaps.append({"object_id": obj, "shared_count": len(x & y), "union_count": len(x | y),
                         "jaccard": len(x & y) / len(x | y) if x | y else None})
    valid_overlaps = [x["jaccard"] for x in overlaps if x["jaccard"] is not None]
    ari = None
    if left["clusters"] is not None and right["clusters"] is not None and len(common_ids) >= 3:
        a_labels, b_labels = ([m["clusters"][x] for x in common_ids] for m in (left, right))
        if 2 <= len(set(a_labels)) < len(common_ids) and 2 <= len(set(b_labels)) < len(common_ids):
            ari = float(adjusted_rand_score(a_labels, b_labels))
    return {"common_pair_count": len(a), "spearman": {"value": correlation, "reason": reason},
            "common_valid_object_count": len(common_ids), "neighbor_overlap": overlaps,
            "mean_neighbor_jaccard": float(np.mean(valid_overlaps)) if valid_overlaps else None,
            "adjusted_rand_index": ari}


def evaluate_mapping(lexical_scores, semantic_scores, lexical, semantic, *, previous=None):
    """Internal separation, cross-method agreement, optional caller-supplied repeat runs."""
    result = {"lexical_silhouette": _separation(lexical_scores, lexical),
              "semantic_silhouette": _separation(semantic_scores, semantic),
              "agreement": compare_mappings(lexical_scores, semantic_scores, lexical, semantic),
              "stability": None, "stability_unavailable_reason": "previous_mapping_not_provided"}
    if previous is not None:
        # Same ordered objects and mapping settings are required, not proof of same data.
        stability = {}
        for name, scores, mapping in (("lexical", lexical_scores, lexical), ("semantic", semantic_scores, semantic)):
            old_scores, old_mapping = previous[name]
            if mapping["parameters"] != old_mapping["parameters"]:
                raise ValueError("Repeat mapping parameters differ")
            stability[name] = compare_mappings(scores, old_scores, mapping, old_mapping)
        result.update(stability=stability, stability_unavailable_reason=None)
    return result
