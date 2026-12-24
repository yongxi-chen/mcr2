"""Write a data/experiment audit manifest."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def main():
    root = Path(__file__).resolve().parents[1]
    data_root = root / "data" / "synthetic"
    manifest = {
        "project_root": str(root),
        "versions": {
            "easy_v1": {
                "description": "4 leaf clusters x 500, 8-D, two-level hierarchy",
                "seed": 0,
                "generator_params": {"mean_scale": 1.4, "var0": 0.4, "var1": 0.25},
                "paper1_windows": "3 tasks (prob, cov, both), 600 windows x 100 obs, "
                                  "window-level stratified split 360/120/120",
                "note": "archived first-round easy data; not overwritten",
            },
            "corr_v1": {
                "description": "correlation-swap window tasks",
                "seed": 100,
                "configs": ["prob_new", "corr_rho0.2", "corr_rho0.4", "corr_rho0.6",
                            "corr_rho0.6_w30", "corr_rho0.6_w50"],
                "split": "360/120/120 window-level stratified",
            },
            "control_v1": {
                "description": "prob_corner, corr_sign_rho0.6, null",
                "seed": 101,
                "split": "360/120/120 window-level stratified",
            },
            "difficulty": {
                "description": "parameterized hierarchy difficulty versions (seed 100)",
                "params": {
                    "easy": {"mean_scale": 1.4, "var0": 0.4, "var1": 0.25},
                    "medium": {"mean_scale": 1.0, "var0": 0.6, "var1": 0.35},
                    "hard": {"mean_scale": 1.0, "var0": 1.0, "var1": 0.6},
                },
            },
            "subspace": {
                "symmetric_8d": "orthogonal 2-D subspaces, n=500/leaf, seed 100, "
                                "noise 0.1/0.3/0.5",
                "identifiable_6d": "shared 2-D subspaces A1=(e1,e2), A2=(e1,e3), "
                                   "B1=(e4,e5), B2=(e4,e6), seed 100, noise 0.1/0.3/0.5",
            },
        },
        "split_policy": {
            "paper1_windows": "split by whole independent synthetic windows; "
                              "no window overlaps train/val/test; scaler fit on train only",
            "paper2_hier": "60/20/20 stratified by fine class (1200/400/400); "
                           "train-only fit, train-fitted label mapping fixed for test",
        },
        "standardization": {
            "paper1_classifier": "StandardScaler fit on training windows only",
            "paper1_GMM": "raw observations (no observation standardization)",
            "paper2_clustering": "raw features",
        },
        "data_files": {},
    }
    for p in sorted(data_root.rglob("*.npz")):
        d = np.load(p, allow_pickle=True)
        manifest["data_files"][str(p.relative_to(root))] = {
            "keys": list(d.files),
            "shapes": {k: list(d[k].shape) for k in d.files if hasattr(d[k], "shape")},
        }
    out = root / "results" / "data_manifest.json"
    out.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"saved {out} ({len(manifest['data_files'])} data files)")


if __name__ == "__main__":
    main()
