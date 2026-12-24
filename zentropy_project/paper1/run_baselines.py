"""Paper-1 baselines: Version A (true components) and Version B (GMM fitted on
training windows only).

All features use the same classifier and preprocessing:
    StandardScaler fit on the training split -> LogisticRegression(max_iter=2000)
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

from paper1.extract_features import (
    FEATURE_DIMS,
    FEATURE_NAMES,
    extract_all,
    extract_all_soft,
)
from shared.metrics import clustering_metrics

CLASSIFIER_CONFIG = {
    "preprocessing": "StandardScaler fit on the training split only",
    "classifier": "LogisticRegression(max_iter=2000, random_state=0)",
    "regularization_selection": (
        "C=1 for all low-dimensional features; C selected from "
        "{0.001,0.01,0.1,1,10} on the validation split for prob_group_cov (F6, 148 dims)"
    ),
    "feature_dimensions": FEATURE_DIMS,
}


def _fit_eval(F_train, y_train, F_val, y_val, F_test, y_test, seed=0, tune_C=False):
    scaler = StandardScaler().fit(F_train)
    Z_train = scaler.transform(F_train)
    Z_val = scaler.transform(F_val)
    Z_test = scaler.transform(F_test)

    selected_C = 1.0
    if tune_C:
        best_acc = -1.0
        best_clf = None
        for C in (0.001, 0.01, 0.1, 1.0, 10.0):
            clf = LogisticRegression(max_iter=2000, random_state=seed, C=C)
            clf.fit(Z_train, y_train)
            acc = float(accuracy_score(y_val, clf.predict(Z_val)))
            if acc > best_acc:
                best_acc = acc
                selected_C = float(C)
                best_clf = clf
        clf = best_clf
    else:
        clf = LogisticRegression(max_iter=2000, random_state=seed)
        clf.fit(Z_train, y_train)

    def metrics(Z, y):
        pred = clf.predict(Z)
        return {
            "accuracy": float(accuracy_score(y, pred)),
            "macro_f1": float(f1_score(y, pred, average="macro")),
        }

    out = {"val": metrics(Z_val, y_val), "test": metrics(Z_test, y_test)}
    if tune_C:
        out["selected_C"] = selected_C
    return out


def _evaluate_features(feats, y, train_idx, val_idx, test_idx, seed=0):
    out = {}
    for name in FEATURE_NAMES:
        F = feats[name]
        out[name] = _fit_eval(
            F[train_idx], y[train_idx],
            F[val_idx], y[val_idx],
            F[test_idx], y[test_idx],
            seed=seed,
            tune_C=(name == "prob_group_cov"),
        )
    return out


def fit_gmm_representations(X, comp, train_idx, val_idx, test_idx, seed=0):
    """Fit a GaussianMixture on training windows only; return soft q for all windows.

    GMM is fit on raw observations: global feature-wise standardization equalises
    the 6 pure-noise dimensions with the 2 signal dimensions and made the
    full-covariance EM get stuck in a poor local optimum (see README notes).
    The learned feature scaler used by the classifier is still fit on train only.
    """
    n_windows, window_len, d = X.shape
    X_all = X.reshape(-1, d)
    n_components = 4

    X_train = X[train_idx].reshape(-1, d)
    gmm = GaussianMixture(
        n_components=n_components,
        covariance_type="full",
        random_state=seed,
        reg_covar=1e-6,
        n_init=5,
    )
    gmm.fit(X_train)
    q_all = gmm.predict_proba(X_all).reshape(n_windows, window_len, n_components)

    resp_ok = bool(
        np.isfinite(q_all).all()
        and (q_all >= 0).all()
        and np.allclose(q_all.sum(axis=-1), 1.0, atol=1e-5)
    )
    p_ok = bool(
        np.allclose(q_all.mean(axis=1).sum(axis=1), 1.0, atol=1e-5)
    )

    # Diagnostic only: how well GMM groups align with true generating groups.
    pred_train = q_all[train_idx].argmax(axis=-1).ravel()
    pred_test = q_all[test_idx].argmax(axis=-1).ravel()
    gmm_diag = {
        "n_components": n_components,
        "covariance_type": "full",
        "seed": seed,
        "fit_on": "training windows only (flattened raw observations)",
        "observation_preprocessing": "raw (no observation standardization; see code docstring)",
        "responsibilities_valid": resp_ok,
        "window_probabilities_sum_to_one": p_ok,
        "train_group_recovery_vs_true": clustering_metrics(
            comp[train_idx].ravel(), pred_train
        ),
        "test_group_recovery_vs_true": clustering_metrics(
            comp[test_idx].ravel(), pred_test
        ),
        "component_weights": [float(v) for v in gmm.weights_],
    }
    return q_all, gmm_diag


def run_dataset(npz_path: Path, eps: float = 1.0, seed: int = 0) -> dict:
    d = np.load(npz_path, allow_pickle=True)
    X, y, comp = d["X"], d["y"], d["obs_comp"]
    train_idx, val_idx, test_idx = d["train_idx"], d["val_idx"], d["test_idx"]
    meta = {
        "dataset": npz_path.name,
        "group": npz_path.parent.name,
        "n_windows": int(len(y)),
        "window_len": int(X.shape[1]),
        "dim": int(X.shape[2]),
        "split_sizes": {
            "train": int(len(train_idx)),
            "val": int(len(val_idx)),
            "test": int(len(test_idx)),
        },
        "epsilon": eps,
        "task": str(d["task"]) if "task" in d.files else npz_path.stem.replace("paper1_windows_", ""),
        "rho": float(d["rho"]) if "rho" in d.files else None,
        "seed": int(d["seed"]) if "seed" in d.files else None,
    }

    feats_a = extract_all(X, comp, eps=eps)
    versions = {
        "A_true_components": {
            "features": _evaluate_features(
                feats_a, y, train_idx, val_idx, test_idx, seed=seed
            )
        }
    }

    q_all, gmm_diag = fit_gmm_representations(
        X, comp, train_idx, val_idx, test_idx, seed=seed
    )
    feats_b = extract_all_soft(X, q_all, eps=eps)
    versions["B_gmm"] = {
        "gmm_diagnostics": gmm_diag,
        "features": _evaluate_features(
            feats_b, y, train_idx, val_idx, test_idx, seed=seed
        ),
    }

    return {
        **meta,
        "classifier_config": CLASSIFIER_CONFIG,
        "versions": versions,
    }


def _write_markdown(summary: dict, out_path: Path):
    lines = [
        "# Paper 1 results (test split, Accuracy / Macro-F1)",
        "",
        "Classifier: StandardScaler -> LogisticRegression (same for all rows).",
        "",
        "| Dataset | Version | Method | Test ACC | Test Macro-F1 |",
        "|---|---|---|---:|---:|",
    ]
    for ds_name, res in summary["datasets"].items():
        for ver_name, ver in res["versions"].items():
            for feat in FEATURE_NAMES:
                m = ver["features"][feat]["test"]
                lines.append(
                    f"| {ds_name} | {ver_name} | {feat} | "
                    f"{m['accuracy']:.4f} | {m['macro_f1']:.4f} |"
                )
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    root = Path(__file__).resolve().parents[1]
    data_root = root / "data" / "synthetic"
    out_root = root / "results" / "paper1"
    out_root.mkdir(parents=True, exist_ok=True)

    summary = {"classifier_config": CLASSIFIER_CONFIG, "datasets": {}}
    for group in ("easy_v1", "corr_v1", "control_v1"):
        group_dir = data_root / group
        if not group_dir.exists():
            continue
        out_dir = out_root / group
        out_dir.mkdir(parents=True, exist_ok=True)
        for npz_path in sorted(group_dir.glob("paper1_windows_*.npz")):
            res = run_dataset(npz_path, eps=1.0, seed=0)
            key = f"{group}/{npz_path.stem}"
            summary["datasets"][key] = res
            (out_dir / f"{npz_path.stem}.json").write_text(
                json.dumps(res, indent=2), encoding="utf-8"
            )
            print(f"[{key}]")
            for ver_name, ver in res["versions"].items():
                if "gmm_diagnostics" in ver:
                    g = ver["gmm_diagnostics"]
                    rec = g["test_group_recovery_vs_true"]
                    print(
                        f"  {ver_name}: GMM test recovery ARI={rec['ari']:.3f} "
                        f"ACC={rec['acc']:.3f}; responsibilities_valid={g['responsibilities_valid']}"
                    )
                for feat in ("stats", "whole_rate", "prob_plus_rates", "zentropy_vector"):
                    m = ver["features"][feat]["test"]
                    print(
                        f"  {ver_name:18s} {feat:16s} "
                        f"acc={m['accuracy']:.4f} f1={m['macro_f1']:.4f}"
                    )

    (out_root / "all_results_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    (out_root / "feature_definitions.json").write_text(
        json.dumps(CLASSIFIER_CONFIG, indent=2), encoding="utf-8"
    )
    _write_markdown(summary, out_root / "summary.md")
    print(f"saved {out_root / 'all_results_summary.json'}")


if __name__ == "__main__":
    main()
