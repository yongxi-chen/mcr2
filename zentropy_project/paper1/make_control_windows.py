"""Next-round paper-1 control tasks (seed 100, 600 windows, window_len 100).

Tasks:
- prob_corner : same means/marginal variances/entropy, opposite probability
                arrangement across four corner clusters (correlation direction
                flips).
- corr_sign   : direction/sign change with same covariance eigenvalues.
- null        : no-change control (both states generated identically).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from paper1.make_windows import make_splits
from shared.generate_data import make_window_dataset

SEED = 101
N_WINDOWS = 600
WINDOW_LEN = 100

# name -> dict of make_window_dataset kwargs
CONFIGS = {
    "prob_corner": {"task": "prob_corner"},
    "corr_sign_rho0.6": {"task": "corr_sign", "rho": 0.6},
    "null": {"task": "null"},
}


def main():
    root = Path(__file__).resolve().parents[1]
    out_dir = root / "data" / "synthetic" / "control_v1"
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, cfg in CONFIGS.items():
        ds = make_window_dataset(
            task=cfg["task"],
            n_windows=N_WINDOWS,
            window_len=WINDOW_LEN,
            d=8,
            seed=SEED,
            rho=cfg.get("rho", 0.6),
        )
        train_idx, val_idx, test_idx = make_splits(N_WINDOWS, ds["y"], seed=SEED % 100)
        out = out_dir / f"paper1_windows_{name}.npz"
        np.savez(
            out,
            X=ds["X"],
            y=ds["y"],
            obs_comp=ds["obs_comp"],
            train_idx=train_idx,
            val_idx=val_idx,
            test_idx=test_idx,
            task=np.array(cfg["task"]),
            rho=np.array(cfg.get("rho", 0.0)),
            window_len=np.array(WINDOW_LEN),
            seed=np.array(SEED),
        )
        print(f"saved {out.name}: X={ds['X'].shape}, y_counts={np.bincount(ds['y'])}")


if __name__ == "__main__":
    main()
