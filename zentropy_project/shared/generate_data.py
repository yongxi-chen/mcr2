"""Synthetic data generators shared by paper 1 (windows) and paper 2 (hierarchy).

The four leaf clusters form a two-level hierarchy:
    A = {A1, A2}, B = {B1, B2}.
A1/A2 are close to each other and so are B1/B2; A and B are well separated.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

CLUSTER_NAMES = ("A1", "A2", "B1", "B2")
COARSE_NAMES = ("A", "B")
FINE_TO_COARSE = (0, 0, 1, 1)


def _cluster_means(d: int, mean_scale: float = 1.4) -> np.ndarray:
    if d < 2:
        raise ValueError("d must be at least 2 for the default hierarchy.")
    means = np.zeros((4, d), dtype=float)
    means[0, 0] = -3.0 * mean_scale
    means[1, :2] = [-1.5 * mean_scale, 0.5 * mean_scale]
    means[2, 0] = 1.5 * mean_scale
    means[3, :2] = [3.0 * mean_scale, -0.5 * mean_scale]
    return means


def _base_covariances(d: int, var0: float = 0.4, var1: float = 0.25) -> np.ndarray:
    """Return 4 diagonal covariance matrices for the leaf clusters."""
    base = np.full((4, d), 0.1, dtype=float)
    if d >= 2:
        base[:, 0] = var0
        base[:, 1] = var1
    return np.stack([np.diag(row) for row in base])


def _sample_components(rng, state_params, comp):
    """Draw x_i | comp_i from the state-specific Gaussian for each component."""
    n, d = len(comp), state_params["means"].shape[1]
    out = np.empty((n, d), dtype=float)
    for k in range(4):
        mask = comp == k
        if not np.any(mask):
            continue
        cov = state_params["covs"][k]
        out[mask] = rng.multivariate_normal(
            state_params["means"][k], cov, size=int(mask.sum())
        )
    return out


def state_params_for_task(
    task: str,
    d: int = 8,
    rho: float = 0.6,
    mean_scale: float = 1.4,
    var0: float = 0.4,
    var1: float = 0.25,
):
    """Return the two states' (means, covs, probs) for a paper-1 window task.

    task = 'prob'        : state changes cluster probabilities only.
    task = 'cov'         : state changes A1's internal covariance only.
    task = 'both'        : state changes both probabilities and A1's covariance.
    task = 'corr'        : spectral change: swaps correlated/independent
                           covariance on dims 0-1 between A1 and A2; means,
                           probabilities and marginal variances are identical.
    task = 'corr_sign'   : direction/sign change: swaps +rho and -rho between
                           A1 and A2 (same covariance eigenvalues).
    task = 'prob_corner' : four clusters at the corners of a 2-D square;
                           p+ vs p- have opposite correlation direction, with
                           equal entropy, mean and marginal variances.
    task = 'null'        : no-change control (both states identical).
    """
    means = _cluster_means(d, mean_scale=mean_scale)
    base_covs = _base_covariances(d, var0=var0, var1=var1)

    changed_covs = base_covs.copy()
    # A1 becomes higher-dimensional in state 1 (variance rises on dims 1 and 2).
    changed_covs[0] = base_covs[0].copy()
    changed_covs[0][1, 1] = 1.0
    if d >= 3:
        changed_covs[0][2, 2] = 1.0

    if task == "prob":
        p0 = np.array([0.40, 0.30, 0.20, 0.10])
        p1 = np.array([0.10, 0.20, 0.30, 0.40])
        s0, s1 = (means, base_covs, p0), (means, base_covs, p1)
    elif task == "cov":
        p = np.full(4, 0.25)
        s0 = (means, base_covs, p)
        s1 = (means, changed_covs, p)
    elif task == "both":
        p0 = np.array([0.40, 0.30, 0.20, 0.10])
        p1 = np.array([0.10, 0.20, 0.30, 0.40])
        s0 = (means, base_covs, p0)
        s1 = (means, changed_covs, p1)
    elif task in ("corr", "corr_sign"):
        if d < 2:
            raise ValueError(f"task {task!r} requires d >= 2.")
        if not 0.0 <= rho < 1.0:
            raise ValueError("rho must be in [0, 1).")
        p = np.full(4, 0.25)
        var = np.full(d, 0.1, dtype=float)
        var[0] = 0.5
        var[1] = 0.5
        ind = np.diag(var)
        cov = ind.copy()
        cov[0, 1] = rho * np.sqrt(var[0] * var[1])
        cov[1, 0] = cov[0, 1]
        if task == "corr":
            covs0 = np.stack([cov, ind, ind, ind])
            covs1 = np.stack([ind, cov, ind, ind])
        else:
            cov_neg = ind.copy()
            cov_neg[0, 1] = -cov[0, 1]
            cov_neg[1, 0] = -cov[0, 1]
            covs0 = np.stack([cov, cov_neg, ind, ind])
            covs1 = np.stack([cov_neg, cov, ind, ind])
        s0, s1 = (means, covs0, p), (means, covs1, p)
    elif task == "prob_corner":
        if d < 2:
            raise ValueError("task 'prob_corner' requires d >= 2.")
        a = 1.5
        corner_means = np.zeros((4, d), dtype=float)
        corner_means[:, :2] = np.array(
            [[a, a], [a, -a], [-a, a], [-a, -a]], dtype=float
        )
        var = np.full(d, 0.1, dtype=float)
        var[0] = 0.25
        var[1] = 0.25
        cov = np.diag(var)
        covs = np.stack([cov, cov, cov, cov])
        p0 = np.array([0.4, 0.1, 0.1, 0.4])
        p1 = np.array([0.1, 0.4, 0.4, 0.1])
        s0, s1 = (corner_means, covs, p0), (corner_means, covs, p1)
    elif task == "null":
        p = np.full(4, 0.25)
        s0 = s1 = (means, base_covs, p)
    else:
        raise ValueError(f"unknown task: {task!r}")

    def pack(s):
        return {"means": s[0], "covs": s[1], "probs": s[2]}

    return pack(s0), pack(s1)


def make_hierarchical_dataset(
    n_per_class: int = 500,
    d: int = 8,
    seed: int = 0,
    mean_scale: float = 1.4,
    var0: float = 0.4,
    var1: float = 0.25,
):
    """Generate the two-level 4-cluster dataset for paper 2.

    Returns
    -------
    dict with keys X, coarse, fine, fine_names, coarse_names.
    """
    rng = np.random.default_rng(seed)
    means = _cluster_means(d, mean_scale=mean_scale)
    covs = _base_covariances(d, var0=var0, var1=var1)

    X_parts, fine_parts = [], []
    for k in range(4):
        X_parts.append(
            rng.multivariate_normal(means[k], covs[k], size=n_per_class)
        )
        fine_parts.append(np.full(n_per_class, k, dtype=int))
    X = np.concatenate(X_parts, axis=0)
    fine = np.concatenate(fine_parts)
    coarse = np.array(FINE_TO_COARSE)[fine]

    perm = rng.permutation(len(X))
    return {
        "X": X[perm].astype(np.float64),
        "coarse": coarse[perm],
        "fine": fine[perm],
        "fine_names": np.array(CLUSTER_NAMES),
        "coarse_names": np.array(COARSE_NAMES),
    }


def make_window_dataset(
    task: str = "prob",
    n_windows: int = 600,
    window_len: int = 100,
    d: int = 8,
    seed: int = 0,
    rho: float = 0.6,
    mean_scale: float = 1.4,
    var0: float = 0.4,
    var1: float = 0.25,
):
    """Generate paper-1 windows: X (n_windows, window_len, d), y in {0,1}.

    Each window is drawn from one of the two labelled system states; the state
    differs in cluster probabilities ('prob'), A1 covariance ('cov'), both
    ('both'), swaps a correlation density between A1/A2 ('corr'), flips the
    correlation sign ('corr_sign'), uses corner probabilities ('prob_corner'),
    or is identical across states ('null'). obs_comp stores the generating
    cluster label of each observation.
    """
    rng = np.random.default_rng(seed)
    if n_windows % 2 != 0:
        raise ValueError("n_windows should be even for balanced classes.")
    states = state_params_for_task(
        task, d, rho=rho, mean_scale=mean_scale, var0=var0, var1=var1
    )
    y = np.repeat([0, 1], n_windows // 2)
    rng.shuffle(y)

    X = np.empty((n_windows, window_len, d), dtype=np.float64)
    obs_comp = np.empty((n_windows, window_len), dtype=np.int64)
    for b in range(n_windows):
        params = states[int(y[b])]
        comp = rng.choice(4, size=window_len, p=params["probs"])
        X[b] = _sample_components(rng, params, comp)
        obs_comp[b] = comp
    return {"X": X, "y": y.astype(int), "obs_comp": obs_comp}


def make_subspace_dataset(
    noise: float = 0.15,
    n_per_class: int = 500,
    d: int = 8,
    seed: int = 100,
):
    """Hierarchical 2-D subspace data in R^8 with isotropic Gaussian noise.

    A1 spans e1,e2; A2 spans e3,e4; B1 spans e5,e6; B2 spans e7,e8.
    Coarse A = span(e1..e4), coarse B = span(e5..e8).
    Noise sigma is added on all 8 coordinates.
    """
    if d != 8:
        raise ValueError("this subspace generator is defined for d=8.")
    rng = np.random.default_rng(seed)
    subspaces = [(0, 1), (2, 3), (4, 5), (6, 7)]
    X_parts, fine_parts = [], []
    for k, dims in enumerate(subspaces):
        coeff = rng.normal(0.0, 1.0, size=(n_per_class, 2))
        Xk = rng.normal(0.0, noise, size=(n_per_class, d))
        Xk[:, dims[0]] += coeff[:, 0]
        Xk[:, dims[1]] += coeff[:, 1]
        X_parts.append(Xk)
        fine_parts.append(np.full(n_per_class, k, dtype=int))
    X = np.concatenate(X_parts, axis=0)
    fine = np.concatenate(fine_parts)
    coarse = np.array(FINE_TO_COARSE)[fine]
    perm = rng.permutation(len(X))
    return {
        "X": X[perm].astype(np.float64),
        "coarse": coarse[perm],
        "fine": fine[perm],
        "noise": float(noise),
        "seed": int(seed),
    }


def make_shared_subspace_dataset(
    noise: float = 0.15,
    n_per_class: int = 500,
    d: int = 6,
    seed: int = 100,
):
    """Identifiable hierarchical subspace data in R^6.

    A1 = span(e1,e2), A2 = span(e1,e3) share e1;
    B1 = span(e4,e5), B2 = span(e4,e6) share e4.
    Correct coarse groups span 3-D subspaces, crossed pairings span 4-D.
    """
    if d != 6:
        raise ValueError("this shared-subspace generator is defined for d=6.")
    rng = np.random.default_rng(seed)
    subspaces = [(0, 1), (0, 2), (3, 4), (3, 5)]
    X_parts, fine_parts = [], []
    for k, dims in enumerate(subspaces):
        coeff = rng.normal(0.0, 1.0, size=(n_per_class, 2))
        Xk = rng.normal(0.0, noise, size=(n_per_class, d))
        Xk[:, dims[0]] += coeff[:, 0]
        Xk[:, dims[1]] += coeff[:, 1]
        X_parts.append(Xk)
        fine_parts.append(np.full(n_per_class, k, dtype=int))
    X = np.concatenate(X_parts, axis=0)
    fine = np.concatenate(fine_parts)
    coarse = np.array(FINE_TO_COARSE)[fine]
    perm = rng.permutation(len(X))
    return {
        "X": X[perm].astype(np.float64),
        "coarse": coarse[perm],
        "fine": fine[perm],
        "noise": float(noise),
        "seed": int(seed),
    }


def make_two_lines_dataset(
    noise: float = 0.1,
    n_per_class: int = 500,
    seed: int = 100,
):
    """Two 2-D groups through the origin: horizontal vs vertical lines."""
    rng = np.random.default_rng(seed)
    t0 = rng.normal(0.0, 1.0, size=n_per_class)
    g0 = np.stack([t0, rng.normal(0.0, noise, size=n_per_class)], axis=1)
    t1 = rng.normal(0.0, 1.0, size=n_per_class)
    g1 = np.stack([rng.normal(0.0, noise, size=n_per_class), t1], axis=1)
    X = np.concatenate([g0, g1], axis=0)
    y = np.concatenate(
        [np.zeros(n_per_class, dtype=int), np.ones(n_per_class, dtype=int)]
    )
    perm = rng.permutation(len(X))
    return {
        "X": X[perm].astype(np.float64),
        "y": y[perm],
        "noise": float(noise),
        "seed": int(seed),
    }


def main():
    root = Path(__file__).resolve().parents[1]
    out_dir = root / "data" / "synthetic" / "easy_v1"
    out_dir.mkdir(parents=True, exist_ok=True)

    ds = make_hierarchical_dataset(n_per_class=500, d=8, seed=0)
    np.savez(
        out_dir / "hier_4cluster_8d.npz",
        X=ds["X"],
        coarse=ds["coarse"],
        fine=ds["fine"],
        fine_names=ds["fine_names"],
        coarse_names=ds["coarse_names"],
    )
    print(
        f"saved {out_dir / 'hier_4cluster_8d.npz'}: X={ds['X'].shape}, "
        f"coarse={np.bincount(ds['coarse'])}, fine={np.bincount(ds['fine'])}"
    )


if __name__ == "__main__":
    main()
