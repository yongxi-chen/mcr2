"""Hierarchical partitioning utilities for paper 2.

Stage 1 uses a hard recursive K-Means prototype to validate the data flow and
the coding-rate split gain. The soft-membership model will be added later.
"""

from __future__ import annotations

import numpy as np
from sklearn.cluster import KMeans

from shared.coding_rate import coding_rate


def coding_rate_split_gain(X, labels, eps: float = 1.0) -> dict:
    """Coding-rate reduction when a node is split by a hard partition.

    Returns parent rate, size-weighted child rate, and their difference.
    """
    X = np.asarray(X, dtype=float)
    labels = np.asarray(labels)
    unique = np.unique(labels)
    n = len(X)

    parent_rate = coding_rate(X, epsilon=eps)
    child_rates = {}
    child_weighted = 0.0
    for k in unique:
        Xk = X[labels == k]
        rk = coding_rate(Xk, epsilon=eps)
        child_rates[int(k)] = rk
        child_weighted += (len(Xk) / n) * rk

    return {
        "parent_rate": parent_rate,
        "child_rates": child_rates,
        "child_weighted_rate": float(child_weighted),
        "delta": float(parent_rate - child_weighted),
        "child_sizes": {int(k): int((labels == k).sum()) for k in unique},
    }


def weighted_split_gain(X, responsibilities, eps: float = 1.0) -> dict:
    """Coding-rate split gain for soft child responsibilities.

    responsibilities : array (n_samples, n_children), rows should sum to 1.
    Parent coding rate uses all samples with equal weight; each child's rate
    uses the corresponding responsibility column as weights.
    """
    X = np.asarray(X, dtype=float)
    R = np.asarray(responsibilities, dtype=float)
    if R.ndim != 2 or len(R) != len(X):
        raise ValueError("responsibilities must have shape (n_samples, n_children).")
    if np.any(R < 0):
        raise ValueError("responsibilities must be non-negative.")
    row_sum = R.sum(axis=1)
    if not np.allclose(row_sum, 1.0, atol=1e-6):
        raise ValueError("each row of responsibilities must sum to 1.")

    n = len(X)
    parent_rate = coding_rate(X, epsilon=eps)
    child_rates = []
    child_masses = []
    child_weighted = 0.0
    for k in range(R.shape[1]):
        w = R[:, k]
        mass = float(w.sum() / n)
        child_masses.append(mass)
        if w.sum() <= 1e-12:
            child_rates.append(0.0)
            continue
        # Rate of the child uses weights normalised by the child's total mass.
        rk = coding_rate(X, epsilon=eps, weights=w)
        child_rates.append(rk)
        child_weighted += mass * rk

    return {
        "parent_rate": parent_rate,
        "child_rates": child_rates,
        "child_masses": child_masses,
        "child_weighted_rate": float(child_weighted),
        "delta": float(parent_rate - child_weighted),
    }


def recursive_kmeans(X, depth: int = 2, seed: int = 0) -> dict:
    """Recursively bisect samples with K-Means for `depth` levels.

    Returns a dict with:
      - coarse: first-level labels (0, 1)
      - fine  : leaf labels (0..2^depth-1), ordered so fine//2 == coarse at depth=2
      - node_members: mapping node path -> sample indices
    """
    if depth < 1:
        raise ValueError("depth must be >= 1.")
    X = np.asarray(X, dtype=float)
    n = len(X)
    coarse = np.zeros(n, dtype=int)
    fine = np.zeros(n, dtype=int)
    node_members = {}
    leaf_counter = 0

    def rec(indices, path, level):
        nonlocal leaf_counter
        node_members[path] = indices
        if level == depth or len(indices) < 2:
            fine[indices] = leaf_counter
            leaf_counter += 1
            return
        km = KMeans(n_clusters=2, n_init=10, random_state=seed)
        sub = km.fit_predict(X[indices])
        # Canonical child order: lower first-coordinate center gets label 0.
        order = np.argsort(km.cluster_centers_[:, 0])
        remap = {int(old): new for new, old in enumerate(order)}
        sub = np.array([remap[int(v)] for v in sub])
        if level == 0:
            coarse[indices] = sub
        for c in (0, 1):
            child_idx = indices[sub == c]
            rec(child_idx, f"{path}{c}", level + 1)

    rec(np.arange(n), "root", 0)
    return {"coarse": coarse, "fine": fine, "node_members": node_members}


def flat_kmeans(X, n_clusters: int = 4, seed: int = 0):
    km = KMeans(n_clusters=n_clusters, n_init=10, random_state=seed)
    return km.fit_predict(np.asarray(X, dtype=float))


def _order_centers(km):
    """Order K-Means centers by first coordinate, deterministically."""
    order = np.argsort(km.cluster_centers_[:, 0])
    return km.cluster_centers_[order]


def _nearest_center(X, centers):
    X = np.asarray(X, dtype=float)
    dist2 = ((X[:, None, :] - centers[None, :, :]) ** 2).sum(axis=-1)
    return dist2.argmin(axis=1)


class RecursiveKMeans:
    """Binary recursive K-Means fitted on training data and applicable to new data."""

    def __init__(self, depth: int = 2, seed: int = 0):
        if depth != 2:
            raise ValueError("RecursiveKMeans currently implements depth=2.")
        self.depth = depth
        self.seed = seed

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        self.root_km_ = KMeans(n_clusters=2, n_init=10, random_state=self.seed).fit(X)
        self.root_centers_ = _order_centers(self.root_km_)
        coarse = _nearest_center(X, self.root_centers_)
        self.child_centers_ = {}
        for c in (0, 1):
            idx = coarse == c
            if idx.sum() < 2:
                self.child_centers_[c] = np.repeat(
                    X[idx].mean(axis=0, keepdims=True), 2, axis=0
                )
            else:
                km = KMeans(n_clusters=2, n_init=10, random_state=self.seed).fit(X[idx])
                self.child_centers_[c] = _order_centers(km)
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        coarse = _nearest_center(X, self.root_centers_)
        fine = np.zeros(len(X), dtype=int)
        for c in (0, 1):
            idx = coarse == c
            if idx.any():
                sub = _nearest_center(X[idx], self.child_centers_[c])
                fine[idx] = 2 * c + sub
        return coarse, fine

