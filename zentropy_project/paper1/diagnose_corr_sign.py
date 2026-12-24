"""Diagnose why leaf coding rates can predict the corr_sign task.

Compares theoretical and empirical per-state/per-component:
  - uncentered coding rate
  - centered (covariance) coding rate
  - mean coordinates, Cov(X0, X1)
  - second-moment and covariance eigenvalues
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from shared.coding_rate import coding_rate
from shared.generate_data import CLUSTER_NAMES, state_params_for_task

EPS = 1.0
D = 8
RHO = 0.6


def _rate_from_second_moment(M, eps=EPS):
    sign, logdet = np.linalg.slogdet(np.eye(D) + (D / eps**2) * M)
    assert sign > 0
    return float(0.5 * logdet)


def _centered_rate(X, weights, eps=EPS):
    wsum = weights.sum()
    if wsum <= 1e-12:
        return np.nan, np.zeros(D), np.zeros((D, D))
    mu = (X * weights[:, None]).sum(axis=0) / wsum
    Xc = X - mu
    C = (Xc.T * weights) @ Xc / wsum
    return _rate_from_second_moment(C, eps), mu, C


def main():
    root = Path(__file__).resolve().parents[1]
    out_dir = root / "results" / "paper1"
    out_dir.mkdir(parents=True, exist_ok=True)

    states = state_params_for_task("corr_sign", d=D, rho=RHO)

    theoretical = {"0": {}, "1": {}}
    for y in (0, 1):
        params = states[y]
        for k, name in enumerate(CLUSTER_NAMES):
            mu = params["means"][k]
            cov = params["covs"][k]
            M = cov + np.outer(mu, mu)
            theoretical[str(y)][name] = {
                "mean": [float(v) for v in mu],
                "cov01": float(cov[0, 1]),
                "cov_eigenvalues": [float(v) for v in np.linalg.eigvalsh(cov)[::-1]],
                "second_moment_eigenvalues": [
                    float(v) for v in np.linalg.eigvalsh(M)[::-1]
                ],
                "rate_uncentered": _rate_from_second_moment(M),
                "rate_centered": _rate_from_second_moment(cov),
            }

    # Empirical window-level estimates using true generating component labels.
    d = np.load(
        root / "data" / "synthetic" / "control_v1" / "paper1_windows_corr_sign_rho0.6.npz",
        allow_pickle=True,
    )
    X, y, comp = d["X"], d["y"], d["obs_comp"]
    n_windows, window_len, _ = X.shape

    emp = {"0": {}, "1": {}}
    for k, name in enumerate(CLUSTER_NAMES):
        for state in (0, 1):
            masks = (y == state)
            vals = {
                "rate_uncentered": [], "rate_centered": [],
                "cov01": [], "mean0": [], "mean1": [],
                "cov_eig1": [], "cov_eig2": [],
                "M_eig1": [], "M_eig2": [],
            }
            n_present = 0
            for b in np.where(masks)[0]:
                w = (comp[b] == k).astype(float)
                if w.sum() == 0:
                    continue
                n_present += 1
                ru = coding_rate(X[b], epsilon=EPS, weights=w)
                rc, mu, C = _centered_rate(X[b], w)
                wsum = w.sum()
                mu_w = (X[b] * w[:, None]).sum(axis=0) / wsum
                M = (X[b].T * w) @ X[b] / wsum
                Meig = np.linalg.eigvalsh(M)[::-1]
                Ceig = np.linalg.eigvalsh(C)[::-1]
                vals["rate_uncentered"].append(ru)
                vals["rate_centered"].append(rc)
                vals["cov01"].append(C[0, 1])
                vals["mean0"].append(mu_w[0])
                vals["mean1"].append(mu_w[1])
                vals["cov_eig1"].append(Ceig[0])
                vals["cov_eig2"].append(Ceig[1])
                vals["M_eig1"].append(Meig[0])
                vals["M_eig2"].append(Meig[1])
            emp[str(state)][name] = {
                "n_windows_with_component": n_present,
                **{
                    key: {
                        "mean": float(np.mean(v)),
                        "std": float(np.std(v, ddof=1)),
                    }
                    for key, v in vals.items()
                },
            }

    out = {
        "task": "corr_sign",
        "rho": RHO,
        "epsilon": EPS,
        "note": "Theoretical values use the exact generator distributions; "
                "empirical values are per-window estimates using true component labels.",
        "theoretical": theoretical,
        "empirical_window": emp,
    }
    (out_dir / "corr_sign_diagnostics.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8"
    )

    lines = [
        "# corr_sign diagnostics (rho=0.6, eps=1.0)",
        "",
        "## Theoretical per-component values",
        "",
        "| Component | State | Uncentered R | Centered R | Cov01 | Mean dim0 | Mean dim1 | Cov eigs (top2) | M eigs (top2) |",
        "|---|---|---:|---:|---:|---:|---:|---|---|",
    ]
    for name in ("A1", "A2"):
        for state in ("0", "1"):
            t = theoretical[state][name]
            lines.append(
                f"| {name} | {state} | {t['rate_uncentered']:.6f} | "
                f"{t['rate_centered']:.6f} | {t['cov01']:.4f} | "
                f"{t['mean'][0]:.3f} | {t['mean'][1]:.3f} | "
                f"{t['cov_eigenvalues'][0]:.4f}, {t['cov_eigenvalues'][1]:.4f} | "
                f"{t['second_moment_eigenvalues'][0]:.4f}, "
                f"{t['second_moment_eigenvalues'][1]:.4f} |"
            )
    lines += [
        "",
        "## Empirical per-window means ± std (true component labels)",
        "",
        "| Component | State | Uncentered R | Centered R | Cov01 | Mean dim0 | Mean dim1 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for name in ("A1", "A2"):
        for state in ("0", "1"):
            e = emp[state][name]
            lines.append(
                f"| {name} | {state} | "
                f"{e['rate_uncentered']['mean']:.4f}±{e['rate_uncentered']['std']:.4f} | "
                f"{e['rate_centered']['mean']:.4f}±{e['rate_centered']['std']:.4f} | "
                f"{e['cov01']['mean']:.4f}±{e['cov01']['std']:.4f} | "
                f"{e['mean0']['mean']:.3f}±{e['mean0']['std']:.3f} | "
                f"{e['mean1']['mean']:.3f}±{e['mean1']['std']:.3f} |"
            )
    (out_dir / "corr_sign_diagnostics.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    print("\n".join(lines))


if __name__ == "__main__":
    main()
