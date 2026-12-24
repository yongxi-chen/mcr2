"""Generate easy / medium / hard hierarchy datasets with a parameterized generator.

Parameters (mean_scale, var0, var1) control separation and within-cluster spread:
  easy   : scale 1.4, var0 0.4, var1 0.25
  medium : scale 1.0, var0 0.6, var1 0.35
  hard   : scale 1.0, var0 1.0, var1 0.60
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from shared.generate_data import make_hierarchical_dataset

DIFFICULTIES = {
    "easy": {"mean_scale": 1.4, "var0": 0.4, "var1": 0.25},
    "medium": {"mean_scale": 1.0, "var0": 0.6, "var1": 0.35},
    "hard": {"mean_scale": 1.0, "var0": 1.0, "var1": 0.6},
}


def main():
    root = Path(__file__).resolve().parents[1]
    out_dir = root / "data" / "synthetic" / "difficulty"
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, params in DIFFICULTIES.items():
        ds = make_hierarchical_dataset(
            n_per_class=500, d=8, seed=100, **params
        )
        out = out_dir / f"{name}_hier_4cluster_8d.npz"
        np.savez(
            out,
            X=ds["X"],
            coarse=ds["coarse"],
            fine=ds["fine"],
            fine_names=ds["fine_names"],
            coarse_names=ds["coarse_names"],
            mean_scale=np.array(params["mean_scale"]),
            var0=np.array(params["var0"]),
            var1=np.array(params["var1"]),
            seed=np.array(100),
        )
        print(
            f"saved {out.name}: params={params}, X={ds['X'].shape}, "
            f"fine_counts={np.bincount(ds['fine'])}"
        )


if __name__ == "__main__":
    main()
