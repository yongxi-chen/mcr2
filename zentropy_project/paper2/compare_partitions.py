"""Compare fixed candidate partitions under the coding-rate split gain.

Candidate partitions for the 4-leaf hierarchy:
  - correct : A={A1,A2} vs B={B1,B2}
  - crossed : {A1,B1} vs {A2,B2}
  - random  : balanced random two-way splits (averaged over repetitions)
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from paper2.hierarchical_model import coding_rate_split_gain

NOISES = (0.1, 0.3, 0.5)
EPSILONS = (0.5, 1.0, 2.0)
RANDOM_REPS = 20


def random_balanced_split(n: int, rng) -> np.ndarray:
    labels = np.zeros(n, dtype=int)
    labels[: n // 2] = 1
    rng.shuffle(labels)
    return labels


def main():
    root = Path(__file__).resolve().parents[1]
    data_dir = root / "data" / "synthetic" / "subspace"
    out_dir = root / "results" / "paper2"
    out_dir.mkdir(parents=True, exist_ok=True)

    out = {
        "config": {
            "noises": list(NOISES),
            "epsilons": list(EPSILONS),
            "random_reps": RANDOM_REPS,
            "random_seed": 0,
            "normalization": "none (raw features; equal marginal variance by construction)",
        },
        "results": {},
    }

    for noise in NOISES:
        ds_path = data_dir / f"hier_subspace_8d_noise{noise}.npz"
        d = np.load(ds_path, allow_pickle=True)
        X, coarse, fine = d["X"], d["coarse"], d["fine"]
        correct = coarse
        crossed = np.where(np.isin(fine, [0, 2]), 0, 1)

        per_noise = {"dataset": ds_path.name, "n_samples": int(len(X)), "by_eps": {}}
        for eps in EPSILONS:
            correct_res = coding_rate_split_gain(X, correct, eps)
            crossed_res = coding_rate_split_gain(X, crossed, eps)

            rng = np.random.default_rng(0)
            random_deltas = []
            for _ in range(RANDOM_REPS):
                labels = random_balanced_split(len(X), rng)
                random_deltas.append(
                    coding_rate_split_gain(X, labels, eps)["delta"]
                )
            random_deltas = np.asarray(random_deltas)
            per_noise["by_eps"][str(eps)] = {
                "correct": {
                    "delta": correct_res["delta"],
                    "parent_rate": correct_res["parent_rate"],
                    "child_weighted_rate": correct_res["child_weighted_rate"],
                },
                "crossed": {
                    "delta": crossed_res["delta"],
                    "parent_rate": crossed_res["parent_rate"],
                    "child_weighted_rate": crossed_res["child_weighted_rate"],
                },
                "random": {
                    "delta_mean": float(random_deltas.mean()),
                    "delta_std": float(random_deltas.std()),
                    "delta_min": float(random_deltas.min()),
                    "delta_max": float(random_deltas.max()),
                },
                "branch_entropy_balanced": float(np.log(2.0)),
            }
        out["results"][str(noise)] = per_noise

    out_path = out_dir / "candidate_partitions.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")

    lines = [
        "# Paper 2 candidate-partition split gains on hierarchical subspace data",
        "",
        "Correct: {A1,A2} vs {B1,B2}; Crossed: {A1,B1} vs {A2,B2}; "
        f"Random: balanced random split averaged over {RANDOM_REPS} draws.",
        "",
        "| Noise | eps | Correct ΔR | Crossed ΔR | Random ΔR (mean ± std) |",
        "|---:|---:|---:|---:|---:|",
    ]
    for noise, pn in out["results"].items():
        for eps, row in pn["by_eps"].items():
            lines.append(
                f"| {noise} | {eps} | {row['correct']['delta']:.6f} | "
                f"{row['crossed']['delta']:.6f} | "
                f"{row['random']['delta_mean']:.6f} ± {row['random']['delta_std']:.6f} |"
            )
    lines += [
        "",
        "Note: for the symmetric orthogonal subspaces, correct and crossed "
        "partitions have the same theoretical spectrum; finite-sample differences "
        "are small. All deltas are reported separately from H(C)=ln(2); no "
        "DeltaR - H(C) stop rule is applied here.",
    ]
    (out_dir / "candidate_partitions.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    print("\n".join(lines))
    print(f"saved {out_path}")


if __name__ == "__main__":
    main()
