"""Train/validation/test evaluation of paper-2 clustering baselines."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from paper2.hierarchical_model import RecursiveKMeans
from paper2.make_hier_split import make_splits
from shared.metrics import fit_label_mapping, mapped_accuracy


def _unsup_metrics(y_true, y_pred):
    return {
        "ari": float(adjusted_rand_score(y_true, y_pred)),
        "nmi": float(normalized_mutual_info_score(y_true, y_pred)),
    }


def _metrics_with_train_mapping(y_train, y_pred_train, y_test, y_pred_test,
                                y_val=None, y_pred_val=None):
    mapping = fit_label_mapping(y_train, y_pred_train)
    out = {
        "train": {
            **_unsup_metrics(y_train, y_pred_train),
            "acc": mapped_accuracy(y_train, y_pred_train, mapping),
        },
        "test": {
            **_unsup_metrics(y_test, y_pred_test),
            "acc": mapped_accuracy(y_test, y_pred_test, mapping),
        },
        "label_mapping_from_train": {str(k): int(v) for k, v in mapping.items()},
    }
    if y_val is not None:
        out["val"] = {
            **_unsup_metrics(y_val, y_pred_val),
            "acc": mapped_accuracy(y_val, y_pred_val, mapping),
        }
    return out


def _assign_to_centroids(X, centroids):
    dist2 = ((X[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=-1)
    return dist2.argmin(axis=1)


def main():
    root = Path(__file__).resolve().parents[1]
    data_dir = root / "data" / "synthetic" / "easy_v1"
    split_path = data_dir / "hier_4cluster_8d_split.npz"
    if not split_path.exists():
        from paper2 import make_hier_split

        make_hier_split.main()
    out_dir = root / "results" / "paper2"
    out_dir.mkdir(parents=True, exist_ok=True)

    d = np.load(split_path, allow_pickle=True)
    X, coarse, fine = d["X"], d["coarse"], d["fine"]
    tr, va, te = d["train_idx"], d["val_idx"], d["test_idx"]

    results = {
        "dataset": split_path.name,
        "n_total": int(len(X)),
        "split_sizes": {"train": int(len(tr)), "val": int(len(va)), "test": int(len(te))},
        "seed": 0,
        "methods": {},
    }

    # 1) Flat K-Means (K=4)
    t0 = time.time()
    km = KMeans(n_clusters=4, n_init=10, random_state=0).fit(X[tr])
    centers = km.cluster_centers_
    fine_pred_tr = _assign_to_centroids(X[tr], centers)
    fine_pred_va = _assign_to_centroids(X[va], centers)
    fine_pred_te = _assign_to_centroids(X[te], centers)
    elapsed = time.time() - t0
    results["methods"]["flat_kmeans_k4"] = {
        "runtime_s": elapsed,
        "fine": _metrics_with_train_mapping(
            fine[tr], fine_pred_tr, fine[te], fine_pred_te,
            fine[va], fine_pred_va,
        ),
    }

    # 2) Recursive K-Means depth=2
    t0 = time.time()
    rkm = RecursiveKMeans(depth=2, seed=0).fit(X[tr])
    coarse_tr, fine_tr_p = rkm.predict(X[tr])
    coarse_va, fine_va_p = rkm.predict(X[va])
    coarse_te, fine_te_p = rkm.predict(X[te])
    elapsed = time.time() - t0
    results["methods"]["recursive_kmeans_depth2"] = {
        "runtime_s": elapsed,
        "coarse": _metrics_with_train_mapping(
            coarse[tr], coarse_tr, coarse[te], coarse_te,
            coarse[va], coarse_va,
        ),
        "fine": _metrics_with_train_mapping(
            fine[tr], fine_tr_p, fine[te], fine_te_p,
            fine[va], fine_va_p,
        ),
    }

    # 3) Agglomerative Ward (K=4)
    t0 = time.time()
    agg = AgglomerativeClustering(n_clusters=4, linkage="ward").fit(X[tr])
    labels_train = agg.labels_
    centroids = np.stack(
        [X[tr][labels_train == k].mean(axis=0) for k in range(4)], axis=0
    )
    agg_tr = _assign_to_centroids(X[tr], centroids)
    agg_va = _assign_to_centroids(X[va], centroids)
    agg_te = _assign_to_centroids(X[te], centroids)
    elapsed = time.time() - t0
    results["methods"]["agglomerative_ward_k4"] = {
        "runtime_s": elapsed,
        "fine": _metrics_with_train_mapping(
            fine[tr], agg_tr, fine[te], agg_te, fine[va], agg_va
        ),
    }

    out_path = out_dir / "baseline_train_test.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    lines = [
        "# Paper 2 baselines: train/val/test evaluation (test metrics shown)",
        "",
        "Label mapping (accuracy) fitted on train only and frozen for test.",
        "",
        "| Method | Level | Test ARI | Test NMI | Test mapped ACC | Runtime (s) |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for method, res in results["methods"].items():
        for level in ("coarse", "fine"):
            if level in res:
                m = res[level]["test"]
                lines.append(
                    f"| {method} | {level} | {m['ari']:.4f} | {m['nmi']:.4f} | "
                    f"{m['acc']:.4f} | {res['runtime_s']:.3f} |"
                )
    (out_dir / "baseline_train_test.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    print("\n".join(lines))
    print(f"saved {out_path}")


if __name__ == "__main__":
    main()
