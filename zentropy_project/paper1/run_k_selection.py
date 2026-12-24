"""Unknown-K selection check for paper 1.

Fits GMMs with K = 1..6 on training-window observations only and compares:
  - BIC (lower is better)
  - validation mean log-likelihood (higher is better)
  - validation MCR2-style rate reduction DeltaR = R(X_val) - sum_k p_k R_k
  - candidate score DeltaR - H(C) (just a candidate; not a proven rule)

True number of generating components is 4. Test labels are not used.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.mixture import GaussianMixture

from paper1.make_windows import make_splits
from shared.coding_rate import coding_rate
from shared.generate_data import make_window_dataset

SEEDS = [100 + i for i in range(5)]
K_LIST = [1, 2, 3, 4, 5, 6]
EPS = 1.0


def main():
    root = Path(__file__).resolve().parents[1]
    out_dir = root / "results" / "paper1"
    out_dir.mkdir(parents=True, exist_ok=True)

    per_seed = {}
    selections = {"bic": [], "val_loglik": [], "delta_r": [], "delta_r_minus_h": []}

    for seed in SEEDS:
        ds = make_window_dataset(
            task="prob", n_windows=600, window_len=100, d=8, seed=seed, rho=0.6
        )
        tr, va, te = make_splits(600, ds["y"], seed=seed % 100)
        X_tr = ds["X"][tr].reshape(-1, 8)
        X_va = ds["X"][va].reshape(-1, 8)
        rows = []
        for k in K_LIST:
            gmm = GaussianMixture(
                n_components=k,
                covariance_type="full",
                random_state=0,
                reg_covar=1e-5,
                n_init=2,
                max_iter=300,
            )
            gmm.fit(X_tr)
            bic = float(gmm.bic(X_tr))
            val_ll = float(gmm.score(X_va))
            q = gmm.predict_proba(X_va)
            p = q.mean(axis=0)
            p = p / p.sum()
            r_parent = coding_rate(X_va, epsilon=EPS)
            r_child = 0.0
            for j in range(k):
                r_child += float(p[j]) * coding_rate(
                    X_va, epsilon=EPS, weights=q[:, j]
                )
            delta_r = float(r_parent - r_child)
            pmask = p[p > 0]
            h = float(-(pmask * np.log(pmask)).sum())
            rows.append(
                {
                    "K": k,
                    "bic": bic,
                    "val_mean_loglik": val_ll,
                    "delta_r": delta_r,
                    "H_C": h,
                    "delta_r_minus_h": delta_r - h,
                }
            )

        def pick(field, maximize):
            arr = [r[field] for r in rows]
            idx = int(np.argmax(arr) if maximize else np.argmin(arr))
            return int(rows[idx]["K"])

        sel = {
            "bic": pick("bic", maximize=False),
            "val_loglik": pick("val_mean_loglik", maximize=True),
            "delta_r": pick("delta_r", maximize=True),
            "delta_r_minus_h": pick("delta_r_minus_h", maximize=True),
        }
        for key, val in sel.items():
            selections[key].append(val)
        per_seed[str(seed)] = {"selected": sel, "rows": rows}
        print(f"seed={seed} selected K: {sel}")

    summary = {
        "true_K": 4,
        "K_list": K_LIST,
        "seeds": SEEDS,
        "epsilon": EPS,
        "selections": selections,
        "selection_counts": {
            key: {str(k): int(np.sum(np.array(vals) == k)) for k in K_LIST}
            for key, vals in selections.items()
        },
        "per_seed": per_seed,
        "caveats": (
            "Scores are computed on pooled observation points from validation "
            "windows; window-level dependence is not modeled. DeltaR-H is a "
            "candidate score only, not a validated stopping rule."
        ),
    }
    (out_dir / "k_selection.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    lines = [
        "# Paper 1 unknown-K selection (true K=4; 5 seeds)",
        "",
        "| Criterion | Selected K per seed | Counts |",
        "|---|---|---|",
    ]
    for key in ("bic", "val_loglik", "delta_r", "delta_r_minus_h"):
        counts = summary["selection_counts"][key]
        lines.append(
            f"| {key} | {selections[key]} | {counts} |"
        )
    (out_dir / "k_selection.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    print("\n".join(lines))


if __name__ == "__main__":
    main()
