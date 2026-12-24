"""Weighted log-det coding rate used by both papers.

For rows X (n_samples, n_features), non-negative weights w, and precision eps:
    M = sum_i w_i z_i z_i^T / sum_i w_i
    R_eps(M) = 0.5 * log det(I + (d / eps^2) M)
where d is the feature dimension.
"""

from __future__ import annotations

import numpy as np


def weighted_second_moment(X, weights=None):
    """Return the (weighted) uncentered second moment of X.

    Parameters
    ----------
    X : array, shape (n_samples, n_features)
    weights : array, shape (n_samples,), optional
        Non-negative sample weights. Defaults to all ones.
    """
    X = np.asarray(X, dtype=float)
    if X.ndim != 2:
        raise ValueError("X must be a 2-D array.")
    n_samples = X.shape[0]
    if n_samples == 0:
        raise ValueError("X must not be empty.")
    if weights is None:
        weights = np.ones(n_samples, dtype=float)
    else:
        weights = np.asarray(weights, dtype=float)
    if weights.shape != (n_samples,):
        raise ValueError("weights must have length n_samples.")
    if np.any(weights < 0):
        raise ValueError("weights must be non-negative.")
    wsum = weights.sum()
    if wsum <= 0:
        raise ValueError("sum of weights must be positive.")
    return (X.T * weights) @ X / wsum


def coding_rate(X, epsilon=1.0, weights=None):
    """Compute the uncentered log-det coding rate.

    Parameters
    ----------
    X : array, shape (n_samples, n_features)
        One sample per row.
    epsilon : float
        Coding precision, must be > 0.
    weights : array, shape (n_samples,), optional
        Non-negative sample weights.

    Returns
    -------
    rate : float
        Natural-log coding rate.
    """
    X = np.asarray(X, dtype=float)
    if X.ndim != 2:
        raise ValueError("X must be a 2-D array.")
    if epsilon <= 0:
        raise ValueError("epsilon must be positive.")
    n_features = X.shape[1]
    M = weighted_second_moment(X, weights)
    A = np.eye(n_features) + (n_features / float(epsilon) ** 2) * M
    sign, logdet = np.linalg.slogdet(A)
    if sign <= 0:
        raise ValueError("coding-rate matrix is not positive definite.")
    return float(0.5 * logdet)
