"""Paper-1 multi-seed experiments (10 independent data seeds).

Configs:
  prob_new          : probability change (easy baseline)
  corr_rho0.6       : spectral covariance change
  corr_sign_rho0.6  : sign/direction change (same covariance eigenvalues)
  prob_corner       : equal entropy/mean/marginal variance, opposite corners
  null              : no-change control
Both Version A (true groups, oracle diagnostic) and Version B (train-only GMM)
are evaluated. Test split: 120 windows per seed; paired across methods.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from paper1.extract_features import FEATURE_NAMES, extract_all, extract_all_soft
from paper1.make_windows import make_splits
from paper1.run_baselines import _evaluate_features, fit_gmm_representations
from shared.generate_data import make_window_dataset

SEEDS = [100 + i for i in range(10)]
CONFIGS = {
    "prob_new": {"task": "prob", "rho": 0.6},
    "corr_rho0.6": {"task": "corr", "rho": 0.6},
    "corr_sign_rho0.6": {"task": "corr_sign", "rho": 0.6},
    "prob_corner": {"task": "prob_corner", "rho": 0.6},
    "null": {"task": "null", "rho": 0.6},
}


def _summarize(values):
    a = np.asarray(values, dtype=float)
    return {
        "mean": float(a.mean()),
        "std": float(a.std(ddof=1)),
        "values": [float(v) for v in a],
    }


def main():
    root = Path(__file__).resolve().parents[1]
    out_dir = root / "results" / "paper1"
    out_dir.mkdir(parents=True, exist_ok=True)

    out = {"seeds": SEEDS, "window_len": 100, "n_windows": 600,
           "configs": {}}

    for name, cfg in CONFIGS.items():
        per_version = {
            "A_true_components": {f: {"acc": [], "f1": []} for f in FEATURE_NAMES},
            "B_gmm": {f: {"acc": [], "f1": []} for f in FEATURE_NAMES},
        }
        gmm_ari, gmm_acc = [], []
        for seed in SEEDS:
            ds = make_window_dataset(
                task=cfg["task"],
                n_windows=600,
                window_len=100,
                d=8,
                seed=seed,
                rho=cfg["rho"],
            )
            tr, va, te = make_splits(600, ds["y"], seed=seed % 100)
            X, y, comp = ds["X"], ds["y"], ds["obs_comp"]

            feats_a = extract_all(X, comp, eps=1.0)
            ev_a = _evaluate_features(feats_a, y, tr, va, te, seed=0)
            q, gdiag = fit_gmm_representations(X, comp, tr, va, te, seed=0)
            feats_b = extract_all_soft(X, q, eps=1.0)
            ev_b = _evaluate_features(feats_b, y, tr, va, te, seed=0)

            for f in FEATURE_NAMES:
                per_version["A_true_components"][f]["acc"].append(
                    ev_a[f]["test"]["accuracy"]
                )
                per_version["A_true_components"][f]["f1"].append(
                    ev_a[f]["test"]["macro_f1"]
                )
                per_version["B_gmm"][f]["acc"].append(ev_b[f]["test"]["accuracy"])
                per_version["B_gmm"][f]["f1"].append(ev_b[f]["test"]["macro_f1"])
            rec = gdiag["test_group_recovery_vs_true"]
            gmm_ari.append(rec["ari"])
            gmm_acc.append(rec["acc"])

        summary = {
            "config": cfg,
            "version_A_oracle": {},
            "version_B_gmm": {},
            "gmm_test_group_recovery": {
                "ari": _summarize(gmm_ari),
                "acc": _summarize(gmm_acc),
            },
        }
        for f in FEATURE_NAMES:
            summary["version_A_oracle"][f] = {
                "acc": _summarize(per_version["A_true_components"][f]["acc"]),
                "macro_f1": _summarize(per_version["A_true_components"][f]["f1"]),
            }
            summary["version_B_gmm"][f] = {
                "acc": _summarize(per_version["B_gmm"][f]["acc"]),
                "macro_f1": _summarize(per_version["B_gmm"][f]["f1"]),
            }
        out["configs"][name] = summary
        print(f"[{name}] test ACC mean±std (Version A / Version B):")
        for f in ("stats", "cov_full", "whole_rate", "prob", "leaf_rates",
                  "prob_plus_rates", "zentropy_scalar", "zentropy_vector"):
            a = summary["version_A_oracle"][f]["acc"]
            b = summary["version_B_gmm"][f]["acc"]
            print(
                f"  {f:16s} {a['mean']:.3f}±{a['std']:.3f} / "
                f"{b['mean']:.3f}±{b['std']:.3f}"
            )

    (out_dir / "multiseed_summary.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8"
    )

    lines = [
        "# Paper 1 multi-seed results (10 seeds, test ACC mean±std)",
        "",
        "A = true generating groups (oracle diagnostic); "
        "B = GMM fitted on training windows only (raw observations).",
        "",
        "| Config | Method | A mean±std | B mean±std |",
        "|---|---|---:|---:|",
    ]
    for name, sm in out["configs"].items():
        for f in FEATURE_NAMES:
            a = sm["version_A_oracle"][f]["acc"]
            b = sm["version_B_gmm"][f]["acc"]
            lines.append(
                f"| {name} | {f} | {a['mean']:.3f}±{a['std']:.3f} | "
                f"{b['mean']:.3f}±{b['std']:.3f} |"
            )
    (out_dir / "multiseed_summary.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    print(f"saved {out_dir / 'multiseed_summary.json'}")


if __name__ == "__main__":
    main()
