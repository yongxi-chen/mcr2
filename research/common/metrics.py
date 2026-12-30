"""Evaluation metrics: clustering (with label matching) and hierarchy recovery."""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import (adjusted_rand_score, accuracy_score, f1_score,
                             normalized_mutual_info_score)


def match_accuracy(y_true, y_pred):
    """Clustering accuracy after optimal label matching (Hungarian algorithm)."""
    y_true = np.asarray(y_true).ravel().astype(int)
    y_pred = np.asarray(y_pred).ravel().astype(int)
    n = max(y_true.max(), y_pred.max()) + 1
    cont = np.zeros((n, n), dtype=np.float64)
    for t, p in zip(y_true, y_pred):
        cont[t, p] += 1
    r, c = linear_sum_assignment(-cont)
    return float(cont[r, c].sum() / len(y_true))


def cluster_report(y_true, y_pred):
    """ARI / NMI / matched ACC for a flat clustering."""
    return dict(ari=float(adjusted_rand_score(y_true, y_pred)),
                nmi=float(normalized_mutual_info_score(y_true, y_pred)),
                acc=match_accuracy(y_true, y_pred))


def parent_recovery(y_fine_true, y_fine_pred, parent_true, parent_pred):
    """How well the predicted parent of a fine cluster matches the true parent.

    ``parent_true`` maps a *true* fine label to its coarse label, ``parent_pred`` maps
    a *predicted* fine label to its predicted coarse label.  The predicted fine labels
    are first matched to the true ones (Hungarian), then the parent relation is
    compared on the matched pairs.
    """
    y_fine_true = np.asarray(y_fine_true).ravel().astype(int)
    y_fine_pred = np.asarray(y_fine_pred).ravel().astype(int)
    n_t = int(y_fine_true.max()) + 1
    n_p = int(y_fine_pred.max()) + 1
    cont = np.zeros((n_t, n_p))
    for t, p in zip(y_fine_true, y_fine_pred):
        cont[t, p] += 1
    r, c = linear_sum_assignment(-cont)
    correct = 0
    for t, p in zip(r, c):
        if int(parent_true[t]) == int(parent_pred[p]):
            correct += 1
    return float(correct / len(r))


def level_report(y_true, y_pred):
    """Report for one level of a hierarchy (flat clustering metrics)."""
    return cluster_report(y_true, y_pred)
