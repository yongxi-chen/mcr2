"""Create a stratified train/val/test split for easy_v1 hierarchical data."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split


def make_splits(fine, seed: int = 0):
    idx = np.arange(len(fine))
    train_idx, rest = train_test_split(
        idx, test_size=0.4, random_state=seed, stratify=fine
    )
    val_idx, test_idx = train_test_split(
        rest, test_size=0.5, random_state=seed, stratify=fine[rest]
    )
    return np.sort(train_idx), np.sort(val_idx), np.sort(test_idx)


def main():
    root = Path(__file__).resolve().parents[1]
    in_path = root / "data" / "synthetic" / "easy_v1" / "hier_4cluster_8d.npz"
    out_path = root / "data" / "synthetic" / "easy_v1" / "hier_4cluster_8d_split.npz"
    d = np.load(in_path, allow_pickle=True)
    fine, coarse = d["fine"], d["coarse"]
    tr, va, te = make_splits(fine, seed=0)
    np.savez(
        out_path,
        X=d["X"],
        coarse=coarse,
        fine=fine,
        train_idx=tr,
        val_idx=va,
        test_idx=te,
        fine_names=d["fine_names"],
        coarse_names=d["coarse_names"],
    )
    print(
        f"saved {out_path.name}: train={len(tr)}, val={len(va)}, test={len(te)}, "
        f"fine_test_counts={np.bincount(fine[te])}"
    )


if __name__ == "__main__":
    main()
