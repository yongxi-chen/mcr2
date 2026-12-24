"""Generate paper-1 window datasets and fixed train/val/test splits.

Each window is a short trajectory of n=100 observations in R^8. The label is
the system state that generated the window. Splits are made by whole windows
(stratified), never by splitting observations inside a window.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

from shared.generate_data import make_window_dataset

TASKS = ("prob", "cov", "both")
N_WINDOWS = 600
WINDOW_LEN = 100
DIM = 8
SEED = 0


def make_splits(n_windows: int, y: np.ndarray, seed: int = SEED):
    """Return train/val/test indices with 60% / 20% / 20% window-level split."""
    idx = np.arange(n_windows)
    train_idx, rest = train_test_split(
        idx, test_size=0.4, random_state=seed, stratify=y
    )
    val_idx, test_idx = train_test_split(
        rest, test_size=0.5, random_state=seed, stratify=y[rest]
    )
    return np.sort(train_idx), np.sort(val_idx), np.sort(test_idx)


def main():
    root = Path(__file__).resolve().parents[1]
    out_dir = root / "data" / "synthetic" / "easy_v1"
    out_dir.mkdir(parents=True, exist_ok=True)

    for task in TASKS:
        ds = make_window_dataset(
            task=task,
            n_windows=N_WINDOWS,
            window_len=WINDOW_LEN,
            d=DIM,
            seed=SEED,
        )
        train_idx, val_idx, test_idx = make_splits(N_WINDOWS, ds["y"])
        out = out_dir / f"paper1_windows_{task}.npz"
        np.savez(
            out,
            X=ds["X"],
            y=ds["y"],
            obs_comp=ds["obs_comp"],
            train_idx=train_idx,
            val_idx=val_idx,
            test_idx=test_idx,
        )
        print(
            f"saved {out.name}: X={ds['X'].shape}, y_counts={np.bincount(ds['y'])}, "
            f"splits={len(train_idx)}/{len(val_idx)}/{len(test_idx)}"
        )


if __name__ == "__main__":
    main()
