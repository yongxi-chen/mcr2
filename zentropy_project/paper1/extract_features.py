"""Window-level feature extraction for paper 1.

Two composition sources are supported:
- Version A: known generating component labels (hard one-hot membership).
- Version B: soft component responsibilities from a GMM fitted on the training
  windows only (rows of q sum to 1).

Feature groups:
  F1 prob
  F2 leaf_rates
  F3 prob_plus_rates
  F4 prob + weighted leaf rates + entropy
  F5 F4 + total zentropy Z (Z is redundant with F4)
  F6 prob + per-group full covariance upper triangle
  Plus baselines: stats, cov_full, whole_rate, zentropy scalar/decomposed/old vector.
"""

from __future__ import annotations

import numpy as np

from shared.coding_rate import coding_rate

N_GROUPS = 4
FEATURE_NAMES = (
    "stats",
    "cov_full",
    "whole_rate",
    "prob",
    "entropy",
    "leaf_rates",
    "prob_plus_rates",
    "prob_weighted_entropy",
    "prob_weighted_entropy_Z",
    "prob_group_cov",
    "zentropy_scalar",
    "zentropy_vector",
    "zentropy_decomposed",
)

FEATURE_DIMS = {
    "stats": 16,
    "cov_full": 36,
    "whole_rate": 1,
    "prob": 4,
    "entropy": 1,
    "leaf_rates": 4,
    "prob_plus_rates": 8,
    "prob_weighted_entropy": 9,
    "prob_weighted_entropy_Z": 10,
    "prob_group_cov": 148,
    "zentropy_scalar": 1,
    "zentropy_vector": 6,
    "zentropy_decomposed": 5,
}


def _entropy(p: np.ndarray) -> float:
    p = p[p > 0]
    return float(-(p * np.log(p)).sum())


def _weighted_cov(X, weights):
    wsum = weights.sum()
    if wsum <= 1e-12:
        return np.zeros((X.shape[1], X.shape[1]), dtype=float)
    mu = (X * weights[:, None]).sum(axis=0) / wsum
    Xc = X - mu
    return (Xc.T * weights) @ Xc / wsum


def window_features_soft(X_window: np.ndarray, q: np.ndarray, eps: float = 1.0) -> dict:
    """Compute all paper-1 candidate features for one window with soft groups.

    X_window : (window_len, d)
    q        : (window_len, 4) non-negative responsibilities, rows sum to 1
    """
    X_window = np.asarray(X_window, dtype=float)
    q = np.asarray(q, dtype=float)
    if q.ndim != 2 or q.shape[0] != len(X_window) or q.shape[1] != N_GROUPS:
        raise ValueError("q must have shape (window_len, 4).")
    if np.any(q < -1e-12):
        raise ValueError("responsibilities must be non-negative.")
    if not np.allclose(q.sum(axis=1), 1.0, atol=1e-5):
        raise ValueError("each row of q must sum to 1.")
    q = np.clip(q, 0.0, None)

    d = X_window.shape[1]
    stats = np.concatenate([X_window.mean(axis=0), X_window.std(axis=0)])
    Xc = X_window - X_window.mean(axis=0, keepdims=True)
    cov = (Xc.T @ Xc) / len(X_window)
    iu, ju = np.triu_indices(d)
    cov_full = cov[iu, ju]
    whole = coding_rate(X_window, epsilon=eps)

    p = q.mean(axis=0)
    p = p / p.sum()
    h = _entropy(p)

    leaf_rates = np.zeros(N_GROUPS, dtype=float)
    group_covs = []
    for k in range(N_GROUPS):
        w = q[:, k]
        if w.sum() > 1e-12:
            leaf_rates[k] = coding_rate(X_window, epsilon=eps, weights=w)
            Ck = _weighted_cov(X_window, w)
        else:
            Ck = np.zeros((d, d), dtype=float)
        group_covs.append(Ck[iu, ju])

    weighted_rates = p * leaf_rates
    z_scalar = h + float(weighted_rates.sum())
    z_vector = np.concatenate([[z_scalar, h], weighted_rates])
    z_decomposed = np.concatenate([[h], weighted_rates])
    prob_weighted_entropy = np.concatenate([p, weighted_rates, [h]])
    prob_weighted_entropy_z = np.concatenate([prob_weighted_entropy, [z_scalar]])
    prob_group_cov = np.concatenate([p, *group_covs])

    return {
        "stats": stats,
        "cov_full": cov_full,
        "whole_rate": np.array([whole]),
        "prob": p,
        "entropy": np.array([h]),
        "leaf_rates": leaf_rates,
        "prob_plus_rates": np.concatenate([p, leaf_rates]),
        "prob_weighted_entropy": prob_weighted_entropy,
        "prob_weighted_entropy_Z": prob_weighted_entropy_z,
        "prob_group_cov": prob_group_cov,
        "zentropy_scalar": np.array([z_scalar]),
        "zentropy_vector": z_vector,
        "zentropy_decomposed": z_decomposed,
    }


def window_features(X_window: np.ndarray, comp: np.ndarray, eps: float = 1.0) -> dict:
    """Version A helper: hard component labels -> one-hot responsibilities."""
    comp = np.asarray(comp, dtype=int)
    q = np.zeros((len(comp), N_GROUPS), dtype=float)
    q[np.arange(len(comp)), comp] = 1.0
    return window_features_soft(X_window, q, eps=eps)


def extract_all_soft(windows: np.ndarray, q: np.ndarray, eps: float = 1.0) -> dict:
    """Return {feature_name: array (n_windows, dim)} from soft responsibilities."""
    per_window = [
        window_features_soft(windows[b], q[b], eps) for b in range(len(windows))
    ]
    return {
        name: np.stack([item[name] for item in per_window], axis=0)
        for name in FEATURE_NAMES
    }


def extract_all(windows: np.ndarray, comp: np.ndarray, eps: float = 1.0) -> dict:
    """Version A helper: hard component labels (n_windows, window_len)."""
    per_window = [
        window_features(windows[b], comp[b], eps) for b in range(len(windows))
    ]
    return {
        name: np.stack([item[name] for item in per_window], axis=0)
        for name in FEATURE_NAMES
    }
