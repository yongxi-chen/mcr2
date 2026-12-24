"""Candidate partitions on the identifiable shared-subspace data (multi-seed)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from paper2.hierarchical_model import coding_rate_split_gain
from paper2.multiseed_symmetric import pairing_labels
from shared.generate_data import make_shared_subspace_dataset

NOISES = (0.1, 0.3, 0.5)
SEEDS = list(range(10))
EPS_LIST = (0.5, 1.0, 2.0)


def main():
    root = Path(__file__).resolve().parents[1]
    out_dir = root / "results" / "paper2"
    out_dir.mkdir(parents=True, exist_ok=True)

    pairings = ("correct", "cross1", "cross2")
    out = {
        "config": {
            "data": "shared 2-D subspaces: A1=(e1,e2), A2=(e1,e3), "
                    "B1=(e4,e5), B2=(e4,e6) in R^6",
            "n_per_class": 500,
            "noises": list(NOISES),
            "seeds": SEEDS,
            "epsilons": list(EPS_LIST),
            "normalization": "none",
        },
        "by_noise": {},
    }

    for noise in NOISES:
        by_eps = {}
        for eps in EPS_LIST:
            per_seed = {p: [] for p in pairings}
            for seed in SEEDS:
                ds = make_shared_subspace_dataset(
                    noise=noise, n_per_class=500, d=6, seed=seed
                )
                for p in pairings:
                    labels = pairing_labels(ds["fine"], p)
                    per_seed[p].append(
                        coding_rate_split_gain(ds["X"], labels, eps)["delta"]
                    )
            sm = {}
            for p in pairings:
                arr = np.asarray(per_seed[p])
                sm[p] = {
                    "mean": float(arr.mean()),
                    "std": float(arr.std(ddof=1)),
                }
            diff = np.asarray(per_seed["correct"]) - np.asarray(per_seed["cross1"])
            sm["correct_minus_cross1"] = {
                "mean": float(diff.mean()),
                "std": float(diff.std(ddof=1)),
                "ci95_low": float(
                    diff.mean() - 1.96 * diff.std(ddof=1) / np.sqrt(len(diff))
                ),
                "ci95_high": float(
                    diff.mean() + 1.96 * diff.std(ddof=1) / np.sqrt(len(diff))
                ),
            }
            by_eps[str(eps)] = sm
        out["by_noise"][str(noise)] = by_eps

    (out_dir / "identifiable_subspace_partitions.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8"
    )

    lines = [
        "# Identifiable shared-subspace candidate partitions (10 seeds)",
        "",
        "Correct coarse groups span 3-D subspaces; crossed pairings span 4-D.",
        "",
        "| Noise | eps | Correct mean±std | Cross1 mean±std | Cross2 mean±std |",
        "|---:|---:|---:|---:|---:|",
    ]
    for noise, by_eps in out["by_noise"].items():
        for eps, sm in by_eps.items():
            lines.append(
                f"| {noise} | {eps} | "
                f"{sm['correct']['mean']:.4f}±{sm['correct']['std']:.4f} | "
                f"{sm['cross1']['mean']:.4f}±{sm['cross1']['std']:.4f} | "
                f"{sm['cross2']['mean']:.4f}±{sm['cross2']['std']:.4f} |"
            )
    (out_dir / "identifiable_subspace_partitions.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    print("\n".join(lines))


if __name__ == "__main__":
    main()
