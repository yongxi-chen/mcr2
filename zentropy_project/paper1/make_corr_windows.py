"""Generate the next-stage paper-1 window datasets.

New random seed (100), so these are separate from easy_v1.
The main task is 'corr': the two states have identical cluster probabilities,
means and per-dimension variances, and swap a 2-D correlation between A1 and A2.
Additional datasets vary rho and window length to obtain a difficulty curve.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from paper1.make_windows import make_splits
from shared.generate_data import make_window_dataset

SEED = 100
N_WINDOWS = 600

# name -> (task, rho, window_len)
CONFIGS = {
    "prob_new": ("prob", 0.6, 100),
    "corr_rho0.2": ("corr", 0.2, 100),
    "corr_rho0.4": ("corr", 0.4, 100),
    "corr_rho0.6": ("corr", 0.6, 100),
    "corr_rho0.6_w30": ("corr", 0.6, 30),
    "corr_rho0.6_w50": ("corr", 0.6, 50),
}


def main():
    root = Path(__file__).resolve().parents[1]
    out_dir = root / "data" / "synthetic" / "corr_v1"
    out_dir.mkdir(parents=True, exist_ok=True)

    for name, (task, rho, window_len) in CONFIGS.items():
        ds = make_window_dataset(
            task=task,
            n_windows=N_WINDOWS,
            window_len=window_len,
            d=8,
            seed=SEED,
            rho=rho,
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
            task=np.array(task),
            rho=np.array(rho),
            window_len=np.array(window_len),
            seed=np.array(SEED),
        )
        print(
            f"saved {out.name}: X={ds['X'].shape}, rho={rho}, "
            f"splits={len(train_idx)}/{len(val_idx)}/{len(test_idx)}"
        )


if __name__ == "__main__":
    main()
