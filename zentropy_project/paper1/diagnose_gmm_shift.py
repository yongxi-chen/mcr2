"""Check whether GMM responsibilities shift with state for the same true component.

GMM is fitted on training windows only (same setting as Version B).
On test windows we report mean GMM responsibilities grouped by true generating
component and true window state (diagnostic only; labels are not used by the model).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.mixture import GaussianMixture

from shared.generate_data import CLUSTER_NAMES

TASK = "corr_sign_rho0.6"


def main():
    root = Path(__file__).resolve().parents[1]
    out_dir = root / "results" / "paper1"
    out_dir.mkdir(parents=True, exist_ok=True)

    d = np.load(
        root / "data" / "synthetic" / "control_v1" / f"paper1_windows_{TASK}.npz",
        allow_pickle=True,
    )
    X, y, comp = d["X"], d["y"], d["obs_comp"]
    tr, va, te = d["train_idx"], d["val_idx"], d["test_idx"]
    n_windows, window_len, dim = X.shape

    gmm = GaussianMixture(
        n_components=4,
        covariance_type="full",
        random_state=0,
        reg_covar=1e-6,
        n_init=5,
    )
    gmm.fit(X[tr].reshape(-1, dim))
    q_test = gmm.predict_proba(X[te].reshape(-1, dim)).reshape(-1, 4)
    comp_test = comp[te].ravel()
    y_test = np.repeat(y[te], window_len)

    table = {}
    for k, name in enumerate(CLUSTER_NAMES):
        table[name] = {}
        for state in (0, 1):
            mask = (comp_test == k) & (y_test == state)
            q_bar = q_test[mask].mean(axis=0)
            table[name][str(state)] = {
                "n_observations": int(mask.sum()),
                "mean_gmm_responsibilities": [float(v) for v in q_bar],
            }

    # Window-level GMM component probabilities, averaged by state.
    window_p = q_test.reshape(len(te), window_len, 4).mean(axis=1)
    window_p_by_state = {
        str(state): [float(v) for v in window_p[y[te] == state].mean(axis=0)]
        for state in (0, 1)
    }

    out = {
        "task": TASK,
        "split": "test windows only",
        "gmm_fit": "training windows only; raw observations; n_components=4, "
                   "covariance_type=full, random_state=0, n_init=5",
        "by_true_component_and_state": table,
        "window_component_probability_by_state": window_p_by_state,
        "note": "A change across states for the same true component indicates "
                "that GMM responsibilities mix true group membership with "
                "within-group distribution mismatch.",
    }
    (out_dir / "gmm_responsibility_shift.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8"
    )

    lines = [
        "# GMM responsibility shift on corr_sign (test windows)",
        "",
        "| True component | State | GMM0 | GMM1 | GMM2 | GMM3 | n obs |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name in CLUSTER_NAMES:
        for state in ("0", "1"):
            row = table[name][state]
            q = row["mean_gmm_responsibilities"]
            lines.append(
                f"| {name} | {state} | {q[0]:.3f} | {q[1]:.3f} | "
                f"{q[2]:.3f} | {q[3]:.3f} | {row['n_observations']} |"
            )
    lines += [
        "",
        "Window-level mean GMM component probabilities by state:",
        f"- state 0: {window_p_by_state['0']}",
        f"- state 1: {window_p_by_state['1']}",
    ]
    (out_dir / "gmm_responsibility_shift.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    print("\n".join(lines))


if __name__ == "__main__":
    main()
