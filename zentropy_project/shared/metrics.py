"""Clustering evaluation helpers shared by the two papers."""

from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score


def cluster_accuracy(y_true, y_pred) -> float:
    """Best label-matching accuracy via the Hungarian algorithm."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    classes_true, inv_true = np.unique(y_true, return_inverse=True)
    classes_pred, inv_pred = np.unique(y_pred, return_inverse=True)
    cost = np.zeros((len(classes_true), len(classes_pred)), dtype=np.int64)
    np.add.at(cost, (inv_true, inv_pred), 1)
    rows, cols = linear_sum_assignment(-cost)
    return float(cost[rows, cols].sum() / len(y_true))


def clustering_metrics(y_true, y_pred) -> dict:
    """ARI, NMI and Hungarian-matched accuracy."""
    return {
        "ari": float(adjusted_rand_score(y_true, y_pred)),
        "nmi": float(normalized_mutual_info_score(y_true, y_pred)),
        "acc": cluster_accuracy(y_true, y_pred),
    }


def fit_label_mapping(y_true, y_pred) -> dict:
    """Map each predicted cluster to its majority true label on training data."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    mapping = {}
    for c in np.unique(y_pred):
        vals = y_true[y_pred == c]
        uniq, counts = np.unique(vals, return_counts=True)
        mapping[int(c)] = int(uniq[counts.argmax()])
    return mapping


def apply_label_mapping(y_pred, mapping: dict) -> np.ndarray:
    y_pred = np.asarray(y_pred)
    return np.array([mapping[int(c)] for c in y_pred], dtype=int)


def mapped_accuracy(y_true, y_pred, mapping: dict) -> float:
    y_true = np.asarray(y_true)
    mapped = apply_label_mapping(y_pred, mapping)
    return float((mapped == y_true).mean())

