"""Train/test evaluation of recursive K-Means across easy/medium/hard datasets."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

from paper2.hierarchical_model import RecursiveKMeans
from paper2.run_baselines import _metrics_with_train_mapping


def main():
    root = Path(__file__).resolve().parents[1]
    data_dir = root / "data" / "synthetic" / "difficulty"
    out_dir = root / "results" / "paper2"
    out_dir.mkdir(parents=True, exist_ok=True)

    out = {"split": "60/20/20 stratified by fine label, seed=0", "results": {}}
    for name in ("easy", "medium", "hard"):
        ds_path = data_dir / f"{name}_hier_4cluster_8d.npz"
        d = np.load(ds_path, allow_pickle=True)
        X, coarse, fine = d["X"], d["coarse"], d["fine"]
        idx = np.arange(len(X))
        tr, rest = train_test_split(idx, test_size=0.4, random_state=0, stratify=fine)
        va, te = train_test_split(rest, test_size=0.5, random_state=0, stratify=fine[rest])
        t0 = time.time()
        rkm = RecursiveKMeans(depth=2, seed=0).fit(X[tr])
        c_tr, f_tr = rkm.predict(X[tr])
        c_va, f_va = rkm.predict(X[va])
        c_te, f_te = rkm.predict(X[te])
        elapsed = time.time() - t0
        out["results"][name] = {
            "params": {
                "mean_scale": float(d["mean_scale"]),
                "var0": float(d["var0"]),
                "var1": float(d["var1"]),
                "seed": int(d["seed"]),
            },
            "runtime_s": elapsed,
            "coarse": _metrics_with_train_mapping(
                coarse[tr], c_tr, coarse[te], c_te, coarse[va], c_va
            ),
            "fine": _metrics_with_train_mapping(
                fine[tr], f_tr, fine[te], f_te, fine[va], f_va
            ),
        }
        print(
            f"{name}: coarse test ARI={out['results'][name]['coarse']['test']['ari']:.3f}, "
            f"fine test ARI={out['results'][name]['fine']['test']['ari']:.3f}"
        )

    (out_dir / "difficulty_baselines.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8"
    )
    lines = [
        "# Recursive K-Means train/test across difficulty versions",
        "",
        "| Difficulty | Params (scale, var0, var1) | Coarse test ARI | Fine test ARI | Fine test ACC |",
        "|---|---|---:|---:|---:|",
    ]
    for name, r in out["results"].items():
        p = r["params"]
        lines.append(
            f"| {name} | ({p['mean_scale']}, {p['var0']}, {p['var1']}) | "
            f"{r['coarse']['test']['ari']:.4f} | {r['fine']['test']['ari']:.4f} | "
            f"{r['fine']['test']['acc']:.4f} |"
        )
    (out_dir / "difficulty_baselines.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    print("\n".join(lines))


if __name__ == "__main__":
    main()
