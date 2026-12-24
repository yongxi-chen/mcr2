"""Generate subspace-structured synthetic data for paper 2."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from shared.coding_rate import weighted_second_moment
from shared.generate_data import (
    make_shared_subspace_dataset,
    make_subspace_dataset,
    make_two_lines_dataset,
)


def main():
    root = Path(__file__).resolve().parents[1]
    out_dir = root / "data" / "synthetic" / "subspace"
    out_dir.mkdir(parents=True, exist_ok=True)

    two = make_two_lines_dataset(noise=0.1, n_per_class=500, seed=100)
    np.savez(
        out_dir / "two_lines_2d.npz",
        X=two["X"],
        y=two["y"],
        noise=np.array(two["noise"]),
        seed=np.array(two["seed"]),
    )
    print(
        f"saved two_lines_2d.npz: X={two['X'].shape}, "
        f"class_means={two['X'][two['y']==0].mean(0).round(3)}, "
        f"{two['X'][two['y']==1].mean(0).round(3)}"
    )

    for noise in (0.1, 0.3, 0.5):
        ds = make_subspace_dataset(noise=noise, n_per_class=500, d=8, seed=100)
        out = out_dir / f"hier_subspace_8d_noise{noise}.npz"
        np.savez(
            out,
            X=ds["X"],
            coarse=ds["coarse"],
            fine=ds["fine"],
            noise=np.array(noise),
            seed=np.array(ds["seed"]),
        )
        # Quick geometry check: cluster means near zero, two dominant directions.
        eig_summary = {}
        for k in range(4):
            Xk = ds["X"][ds["fine"] == k]
            eig = np.linalg.eigvalsh(weighted_second_moment(Xk))[::-1]
            eig_summary[k] = [float(v) for v in eig[:3]]
        print(
            f"saved {out.name}: X={ds['X'].shape}, noise={noise}, "
            f"fine_counts={np.bincount(ds['fine'])}, top3_eigs_first_cluster="
            f"{[round(v, 3) for v in eig_summary[0]]}"
        )

    for noise in (0.1, 0.3, 0.5):
        ds = make_shared_subspace_dataset(noise=noise, n_per_class=500, d=6, seed=100)
        out = out_dir / f"identifiable_subspace_6d_noise{noise}.npz"
        np.savez(
            out,
            X=ds["X"],
            coarse=ds["coarse"],
            fine=ds["fine"],
            noise=np.array(noise),
            seed=np.array(ds["seed"]),
        )
        print(
            f"saved {out.name}: X={ds['X'].shape}, noise={noise}, "
            f"fine_counts={np.bincount(ds['fine'])}"
        )


if __name__ == "__main__":
    main()
