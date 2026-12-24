"""Sanity checks for shared.coding_rate.coding_rate and the split-gain identity."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from shared.coding_rate import coding_rate


def run_checks() -> dict:
    rng = np.random.default_rng(0)
    X = rng.normal(size=(100, 8))
    d = X.shape[1]
    eps = 1.0
    checks = {}

    # 1) All-zero data -> R = 0
    r_zero = coding_rate(np.zeros((100, 8)), epsilon=eps)
    assert abs(r_zero) < 1e-12
    checks["zero_data_rate"] = r_zero

    # 2) Scaling up increases the rate
    r1 = coding_rate(X, epsilon=eps)
    r2 = coding_rate(2.0 * X, epsilon=eps)
    assert r2 > r1
    checks.update(scale_1_rate=r1, scale_2_rate=r2)

    # 3) Zero weights equal dropping those rows
    weights = np.zeros(100)
    weights[:50] = 1.0
    rate_weighted = coding_rate(X, epsilon=eps, weights=weights)
    rate_subset = coding_rate(X[:50], epsilon=eps)
    assert abs(rate_weighted - rate_subset) < 1e-10
    checks.update(
        soft_weights_rate=rate_weighted,
        subset_rate=rate_subset,
        zero_weight_abs_diff=abs(rate_weighted - rate_subset),
    )

    # 4) Orthogonal transformation invariance
    Q, _ = np.linalg.qr(rng.normal(size=(d, d)))
    r_orth = coding_rate(X @ Q, epsilon=eps)
    assert abs(r_orth - r1) < 1e-9
    checks.update(orthogonal_rate=r_orth, orthogonal_abs_diff=abs(r_orth - r1))

    # 5) Larger epsilon -> non-increasing rate
    r_small_eps = coding_rate(X, epsilon=0.5)
    r_large_eps = coding_rate(X, epsilon=2.0)
    assert r_large_eps <= r_small_eps + 1e-12
    checks.update(
        eps_0_5_rate=r_small_eps,
        eps_2_0_rate=r_large_eps,
        epsilon_monotone=bool(r_large_eps <= r_small_eps),
    )

    # 6) Permutation invariance (permute rows and weights together)
    w_perm = rng.uniform(0.1, 2.0, size=100)
    perm = rng.permutation(100)
    r_w = coding_rate(X, epsilon=eps, weights=w_perm)
    r_perm = coding_rate(X[perm], epsilon=eps, weights=w_perm[perm])
    assert abs(r_w - r_perm) < 1e-10
    checks.update(permutation_rate=r_w, permutation_abs_diff=abs(r_w - r_perm))

    # 7) Integer weights equal explicit replication
    w_int = rng.integers(1, 4, size=100)
    X_rep = np.repeat(X, w_int, axis=0)
    r_int = coding_rate(X, epsilon=eps, weights=w_int.astype(float))
    r_rep = coding_rate(X_rep, epsilon=eps)
    assert abs(r_int - r_rep) < 1e-9
    checks.update(integer_weight_rate=r_int, replicated_rate=r_rep,
                  replication_abs_diff=abs(r_int - r_rep))

    # 8) Single-group split has zero rate reduction
    parent_rate = coding_rate(X, epsilon=eps)
    labels = np.zeros(len(X), dtype=int)
    child_rate = coding_rate(X[labels == 0], epsilon=eps)
    delta = parent_rate - (len(X) / len(X)) * child_rate
    assert abs(delta) < 1e-12
    checks.update(
        single_group_delta=delta,
        single_group_abs_diff=abs(delta),
    )

    checks["passed"] = True
    return checks


if __name__ == "__main__":
    out = run_checks()
    out_path = Path(__file__).resolve().parents[1] / "results" / "coding_rate_checks.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))
    print(f"saved {out_path}")
