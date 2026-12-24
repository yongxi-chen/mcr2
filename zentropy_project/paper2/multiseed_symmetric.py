"""Multi-seed symmetric-subspace partition experiment (20 seeds).

Reports all three balanced binary pairings of the four leaves:
  correct : {A1,A2} vs {B1,B2}
  cross1  : {A1,B1} vs {A2,B2}
  cross2  : {A1,B2} vs {A2,B1}
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from paper2.hierarchical_model import coding_rate_split_gain
from shared.generate_data import make_subspace_dataset

NOISES = (0.1, 0.3, 0.5)
SEEDS = list(range(20))
EPS = 1.0


def pairing_labels(fine, pairing):
    if pairing == "correct":
        return np.isin(fine, [0, 1]).astype(int)
    if pairing == "cross1":
        return np.isin(fine, [1, 3]).astype(int)
    if pairing == "cross2":
        return np.isin(fine, [1, 2]).astype(int)
    raise ValueError(pairing)


def main():
    root = Path(__file__).resolve().parents[1]
    out_dir = root / "results" / "paper2"
    out_dir.mkdir(parents=True, exist_ok=True)

    pairings = ("correct", "cross1", "cross2")
    out = {
        "config": {
            "data": "symmetric orthogonal 2-D subspaces in R^8",
            "n_per_class": 500,
            "noises": list(NOISES),
            "seeds": SEEDS,
            "epsilon": EPS,
            "normalization": "none",
        },
        "by_noise": {},
    }

    for noise in NOISES:
        per_seed = {p: [] for p in pairings}
        for seed in SEEDS:
            ds = make_subspace_dataset(
                noise=noise, n_per_class=500, d=8, seed=seed
            )
            for p in pairings:
                labels = pairing_labels(ds["fine"], p)
                per_seed[p].append(
                    coding_rate_split_gain(ds["X"], labels, EPS)["delta"]
                )
        summary = {}
        for p in pairings:
            arr = np.asarray(per_seed[p])
            mean = float(arr.mean())
            std = float(arr.std(ddof=1))
            summary[p] = {
                "mean": mean,
                "std": std,
                "ci95_low": float(mean - 1.96 * std / np.sqrt(len(arr))),
                "ci95_high": float(mean + 1.96 * std / np.sqrt(len(arr))),
                "values": [float(v) for v in arr],
            }
        for cross in ("cross1", "cross2"):
            diff = np.asarray(per_seed["correct"]) - np.asarray(per_seed[cross])
            summary[f"correct_minus_{cross}"] = {
                "mean": float(diff.mean()),
                "std": float(diff.std(ddof=1)),
                "ci95_low": float(
                    diff.mean() - 1.96 * diff.std(ddof=1) / np.sqrt(len(diff))
                ),
                "ci95_high": float(
                    diff.mean() + 1.96 * diff.std(ddof=1) / np.sqrt(len(diff))
                ),
            }
        out["by_noise"][str(noise)] = summary

    (out_dir / "multiseed_symmetric_subspace.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8"
    )

    lines = [
        "# Symmetric subspace multi-seed (20 seeds, eps=1.0)",
        "",
        "| Noise | Correct mean±std | Cross1 mean±std | Cross2 mean±std | "
        "Correct−Cross1 mean [95%CI] |",
        "|---:|---:|---:|---:|---|",
    ]
    for noise, sm in out["by_noise"].items():
        d = sm["correct_minus_cross1"]
        lines.append(
            f"| {noise} | {sm['correct']['mean']:.4f}±{sm['correct']['std']:.4f} | "
            f"{sm['cross1']['mean']:.4f}±{sm['cross1']['std']:.4f} | "
            f"{sm['cross2']['mean']:.4f}±{sm['cross2']['std']:.4f} | "
            f"{d['mean']:.5f} [{d['ci95_low']:.5f}, {d['ci95_high']:.5f}] |"
        )
    (out_dir / "multiseed_symmetric_subspace.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    print("\n".join(lines))


if __name__ == "__main__":
    main()
