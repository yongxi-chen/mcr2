"""Paper-1 observation-count curves (n = 20, 50, 100, 200, 500).

Each window is generated with n_max=500 observations, permuted per window, and
evaluated on nested prefixes of length n. Version A (true components, oracle
diagnostic) and Version B (GMM fitted on training windows only) are evaluated
separately, with the same splits and nested subsamples.

Reports:
  - test classification Accuracy / Macro-F1
  - direct estimation RMSE and bias of p_k, R_k and p_k R_k against the exact
    generator theoretical values (test windows; GMM component order aligned to
    true component order using the training split only)
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from paper1.extract_features import extract_all, extract_all_soft
from paper1.make_windows import make_splits
from paper1.run_baselines import _fit_eval, fit_gmm_representations
from shared.coding_rate import coding_rate
from shared.generate_data import make_window_dataset, state_params_for_task

D = 8
EPS = 1.0
N_WINDOWS = 600
MAX_LEN = 500
SIZES = (20, 50, 100, 200, 500)
SEEDS = [200, 201, 202, 203, 204]
TASKS = {
    "corr_rho0.6": {"task": "corr", "rho": 0.6},
    "corr_sign_rho0.6": {"task": "corr_sign", "rho": 0.6},
}
SELECT_FEATURES = (
    "stats", "cov_full", "whole_rate", "prob", "leaf_rates",
    "prob_plus_rates", "prob_weighted_entropy", "prob_weighted_entropy_Z",
    "prob_group_cov", "zentropy_scalar", "zentropy_vector",
    "zentropy_decomposed",
)


def theoretical_rates(task, rho):
    states = state_params_for_task(task, d=D, rho=rho)
    out = {"probs": {}, "R": {}}
    for y in (0, 1):
        probs = states[y]["probs"]
        rates = []
        for k in range(4):
            mu = states[y]["means"][k]
            cov = states[y]["covs"][k]
            M = cov + np.outer(mu, mu)
            sign, logdet = np.linalg.slogdet(
                np.eye(D) + (D / EPS**2) * M
            )
            assert sign > 0
            rates.append(float(0.5 * logdet))
        out["probs"][y] = [float(v) for v in probs]
        out["R"][y] = rates
    return out


def estimation_metrics(q_test, X_test, y_test, theory):
    """q_test: (n_test, n, 4) responsibilities ordered as true components."""
    sq_p, bias_p = [], []
    sq_R, bias_R = [], []
    sq_pR, bias_pR = [], []
    missing = 0
    total = 0
    for b in range(len(X_test)):
        yb = int(y_test[b])
        p_true = np.asarray(theory["probs"][yb], dtype=float)
        R_true = np.asarray(theory["R"][yb], dtype=float)
        q = q_test[b]
        p_hat = q.mean(axis=0)
        dp = p_hat - p_true
        sq_p.extend((dp ** 2).tolist())
        bias_p.extend(dp.tolist())
        for k in range(4):
            total += 1
            w = q[:, k]
            if w.sum() <= 1e-12:
                missing += 1
                continue
            R_hat = coding_rate(X_test[b], epsilon=EPS, weights=w)
            dR = R_hat - R_true[k]
            dpR = p_hat[k] * R_hat - p_true[k] * R_true[k]
            sq_R.append(dR ** 2)
            bias_R.append(dR)
            sq_pR.append(dpR ** 2)
            bias_pR.append(dpR)
    return {
        "p_rmse": float(np.sqrt(np.mean(sq_p))),
        "p_bias": float(np.mean(bias_p)),
        "R_rmse": float(np.sqrt(np.mean(sq_R))) if sq_R else None,
        "R_bias": float(np.mean(bias_R)) if bias_R else None,
        "pR_rmse": float(np.sqrt(np.mean(sq_pR))) if sq_pR else None,
        "pR_bias": float(np.mean(bias_pR)) if bias_pR else None,
        "missing_fraction": float(missing / total) if total else 0.0,
    }


def eval_selected(feats, y, tr, va, te, seed=0):
    out = {}
    for name in SELECT_FEATURES:
        F = feats[name]
        out[name] = _fit_eval(
            F[tr], y[tr], F[va], y[va], F[te], y[te],
            seed=seed, tune_C=(name == "prob_group_cov"),
        )
    return out


def align_gmm_to_true(q_all, tr, comp):
    """Map GMM columns to true components using training observations only."""
    pred_train = q_all[tr].argmax(axis=-1).ravel()
    true_train = comp[tr].ravel()
    conf = np.zeros((4, 4), dtype=int)  # gmm_j x true_k
    np.add.at(conf, (pred_train, true_train), 1)
    rows, cols = linear_sum_assignment(-conf)
    mapping = {int(r): int(c) for r, c in zip(rows, cols)}
    order = np.argsort([mapping[j] for j in range(4)])
    return order, mapping


def main():
    root = Path(__file__).resolve().parents[1]
    out_dir = root / "results" / "paper1"
    out_dir.mkdir(parents=True, exist_ok=True)

    per_run = {}
    for task_name, cfg in TASKS.items():
        theory = theoretical_rates(cfg["task"], cfg["rho"])
        per_run[task_name] = {}
        for seed in SEEDS:
            ds = make_window_dataset(
                task=cfg["task"], n_windows=N_WINDOWS, window_len=MAX_LEN,
                d=D, seed=seed, rho=cfg["rho"],
            )
            X, y, comp = ds["X"], ds["y"], ds["obs_comp"]
            # One permutation per window; all n use nested prefixes.
            rng = np.random.default_rng(seed + 10000)
            Xp = np.empty_like(X)
            cp = np.empty_like(comp)
            for b in range(N_WINDOWS):
                perm = rng.permutation(MAX_LEN)
                Xp[b] = X[b, perm]
                cp[b] = comp[b, perm]
            tr, va, te = make_splits(N_WINDOWS, y, seed=seed % 100)
            per_run[task_name][str(seed)] = {}
            for n in SIZES:
                Xn = Xp[:, :n]
                cn = cp[:, :n]

                feats_a = extract_all(Xn, cn, eps=EPS)
                eval_a = eval_selected(feats_a, y, tr, va, te)
                q_all, gdiag = fit_gmm_representations(Xn, cn, tr, va, te, seed=0)
                feats_b = extract_all_soft(Xn, q_all, eps=EPS)
                eval_b = eval_selected(feats_b, y, tr, va, te)

                # Estimation errors on test windows only.
                q_te_a = np.zeros((len(te), n, 4), dtype=float)
                for j, b in enumerate(te):
                    q_te_a[j, np.arange(n), cn[b]] = 1.0
                order, mapping = align_gmm_to_true(q_all, tr, cn)
                q_te_b = q_all[te][:, :, order]
                err_a = estimation_metrics(q_te_a, Xn[te], y[te], theory)
                err_b = estimation_metrics(q_te_b, Xn[te], y[te], theory)

                per_run[task_name][str(seed)][str(n)] = {
                    "version_A": {
                        "classification": {
                            f: {
                                "val_acc": eval_a[f]["val"]["accuracy"],
                                "test_acc": eval_a[f]["test"]["accuracy"],
                                "test_f1": eval_a[f]["test"]["macro_f1"],
                                **({"selected_C": eval_a[f]["selected_C"]}
                                   if "selected_C" in eval_a[f] else {}),
                            } for f in SELECT_FEATURES
                        },
                        "estimation": err_a,
                    },
                    "version_B": {
                        "classification": {
                            f: {
                                "val_acc": eval_b[f]["val"]["accuracy"],
                                "test_acc": eval_b[f]["test"]["accuracy"],
                                "test_f1": eval_b[f]["test"]["macro_f1"],
                                **({"selected_C": eval_b[f]["selected_C"]}
                                   if "selected_C" in eval_b[f] else {}),
                            } for f in SELECT_FEATURES
                        },
                        "estimation": err_b,
                        "gmm_component_mapping_to_true": {
                            str(k): int(v) for k, v in mapping.items()
                        },
                        "gmm_test_recovery": gdiag["test_group_recovery_vs_true"],
                    },
                }
                print(
                    f"{task_name} seed={seed} n={n}: "
                    f"F3 A={eval_a['prob_plus_rates']['test']['accuracy']:.3f} "
                    f"B={eval_b['prob_plus_rates']['test']['accuracy']:.3f} | "
                    f"F6 A={eval_a['prob_group_cov']['test']['accuracy']:.3f} "
                    f"B={eval_b['prob_group_cov']['test']['accuracy']:.3f} | "
                    f"RMSE p A={err_a['p_rmse']:.3f} B={err_b['p_rmse']:.3f}",
                    flush=True,
                )

    # Aggregate means/stds across seeds.
    summary = {}
    for task_name in TASKS:
        summary[task_name] = {}
        for n in SIZES:
            entry = {"version_A": {"classification": {}, "estimation": {}},
                     "version_B": {"classification": {}, "estimation": {}}}
            for ver in ("version_A", "version_B"):
                for feat in SELECT_FEATURES:
                    vals = [
                        per_run[task_name][str(s)][str(n)][ver]["classification"][feat]["test_acc"]
                        for s in SEEDS
                    ]
                    f1s = [
                        per_run[task_name][str(s)][str(n)][ver]["classification"][feat]["test_f1"]
                        for s in SEEDS
                    ]
                    entry[ver]["classification"][feat] = {
                        "acc_mean": float(np.mean(vals)),
                        "acc_std": float(np.std(vals, ddof=1)),
                        "f1_mean": float(np.mean(f1s)),
                        "f1_std": float(np.std(f1s, ddof=1)),
                    }
                for key in ("p_rmse", "R_rmse", "pR_rmse",
                            "p_bias", "R_bias", "pR_bias", "missing_fraction"):
                    vals = [
                        per_run[task_name][str(s)][str(n)][ver]["estimation"][key]
                        for s in SEEDS
                    ]
                    valid = [v for v in vals if v is not None]
                    entry[ver]["estimation"][key] = {
                        "mean": float(np.mean(valid)) if valid else None,
                        "std": float(np.std(valid, ddof=1)) if len(valid) > 1 else 0.0,
                    }
            summary[task_name][str(n)] = entry

    out = {
        "config": {
            "tasks": TASKS,
            "sizes": list(SIZES),
            "seeds": SEEDS,
            "n_windows": N_WINDOWS,
            "max_window_len": MAX_LEN,
            "epsilon": EPS,
            "nested_subsample": "per-window random permutation, prefixes of length n",
            "estimator_truth": "population generator parameters for the window state",
        },
        "summary": summary,
        "per_seed": per_run,
    }
    (out_dir / "sample_size_curves.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8"
    )

    lines = [
        "# Paper 1 observation-count curves (5 seeds, test metrics)",
        "",
        "Nested per-window subsamples; Version A = true components (oracle), "
        "Version B = train-only GMM.",
        "",
        "## Classification Accuracy (mean±std)",
        "",
    ]
    show_feats = ("stats", "prob", "prob_plus_rates", "prob_weighted_entropy",
                  "prob_group_cov", "zentropy_decomposed", "zentropy_scalar")
    for task_name in TASKS:
        lines.append(f"### {task_name}")
        lines.append("")
        lines.append("| Version | Feature | n=20 | n=50 | n=100 | n=200 | n=500 |")
        lines.append("|---|---|---:|---:|---:|---:|---:|")
        for ver, vname in (("version_A", "A"), ("version_B", "B")):
            for feat in show_feats:
                cells = []
                for n in SIZES:
                    x = summary[task_name][str(n)][ver]["classification"][feat]
                    cells.append(f"{x['acc_mean']:.3f}±{x['acc_std']:.3f}")
                lines.append(f"| {vname} | {feat} | " + " | ".join(cells) + " |")
        lines.append("")
        lines.append("### Estimation RMSE (mean over seeds)")
        lines.append("")
        lines.append("| Version | Metric | n=20 | n=50 | n=100 | n=200 | n=500 |")
        lines.append("|---|---|---:|---:|---:|---:|---:|")
        for ver, vname in (("version_A", "A"), ("version_B", "B")):
            for metric in ("p_rmse", "R_rmse", "pR_rmse"):
                cells = []
                for n in SIZES:
                    x = summary[task_name][str(n)][ver]["estimation"][metric]["mean"]
                    cells.append("NA" if x is None else f"{x:.4f}")
                lines.append(f"| {vname} | {metric} | " + " | ".join(cells) + " |")
        lines.append("")
    (out_dir / "sample_size_curves.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    print(f"saved {out_dir / 'sample_size_curves.json'}")


if __name__ == "__main__":
    main()
