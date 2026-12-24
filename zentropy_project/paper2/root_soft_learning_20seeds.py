"""20-seed root partition experiment with separate val_select / val_evaluate.

Splits per seed: 60% train, 10% val_select (model/initialization selection only),
10% val_evaluate (post-selection diagnostic), 20% test.
Includes paired differences between soft gate and GMM baselines over seeds.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from paper2.hierarchical_model import weighted_split_gain
from paper2.root_soft_learning import (
    EPS,
    INIT_SEEDS,
    N_PERM,
    _one_hot,
    fit_soft_root,
    product_features,
)
from shared.generate_data import make_shared_subspace_dataset

DATA_SEEDS = list(range(20))
NOISE = 0.1


def eval_partition(X_eval, q_eval, coarse_eval, seed=0, n_perm=N_PERM):
    obs = weighted_split_gain(X_eval, q_eval, EPS)["delta"]
    rng = np.random.default_rng(seed)
    null = np.empty(n_perm, dtype=float)
    for i in range(n_perm):
        perm = rng.permutation(len(q_eval))
        null[i] = weighted_split_gain(X_eval, q_eval[perm], EPS)["delta"]
    q95 = float(np.quantile(null, 0.95))
    pred = q_eval.argmax(axis=1)
    masses = q_eval.mean(axis=0)
    return {
        "delta": float(obs),
        "perm_q95": q95,
        "score": float(obs - q95),
        "mass_min": float(masses.min()),
        "mass_max": float(masses.max()),
        "ari": float(adjusted_rand_score(coarse_eval, pred)),
        "nmi": float(normalized_mutual_info_score(coarse_eval, pred)),
    }


def split_four_way(X, coarse, fine, seed):
    idx = np.arange(len(X))
    tr, rest = train_test_split(idx, test_size=0.4, random_state=seed, stratify=fine)
    te, val = train_test_split(rest, test_size=0.5, random_state=seed, stratify=fine[rest])
    vs, ve = train_test_split(val, test_size=0.5, random_state=seed, stratify=fine[val])
    return tr, vs, ve, te


def main():
    root = Path(__file__).resolve().parents[1]
    out_dir = root / "results" / "paper2"
    out_dir.mkdir(parents=True, exist_ok=True)

    per_seed = []
    for seed in DATA_SEEDS:
        t0 = time.time()
        ds = make_shared_subspace_dataset(noise=NOISE, n_per_class=500, d=6, seed=seed)
        X, coarse, fine = ds["X"], ds["coarse"], ds["fine"]
        tr, vs, ve, te = split_four_way(X, coarse, fine, seed)
        X_tr, X_vs, X_ve, X_te = X[tr], X[vs], X[ve], X[te]
        c_vs, c_ve, c_te = coarse[vs], coarse[ve], coarse[te]
        F_tr, F_vs, F_ve, F_te = map(product_features, (X_tr, X_vs, X_ve, X_te))
        f_scaler = StandardScaler().fit(F_tr)
        F_tr_s = f_scaler.transform(F_tr)
        F_vs_s = f_scaler.transform(F_vs)
        F_ve_s = f_scaler.transform(F_ve)
        F_te_s = f_scaler.transform(F_te)

        candidates = {}
        # KMeans raw
        km = KMeans(n_clusters=2, n_init=10, random_state=0).fit(X_tr)
        candidates["kmeans_raw"] = {
            "vs": _one_hot(km.predict(X_vs)),
            "ve": _one_hot(km.predict(X_ve)),
            "te": _one_hot(km.predict(X_te)),
        }
        # KMeans product
        km_p = KMeans(n_clusters=2, n_init=10, random_state=0).fit(F_tr)
        candidates["kmeans_product"] = {
            "vs": _one_hot(km_p.predict(F_vs)),
            "ve": _one_hot(km_p.predict(F_ve)),
            "te": _one_hot(km_p.predict(F_te)),
        }
        # GMM raw
        gmm_raw = GaussianMixture(
            n_components=2, covariance_type="full", random_state=0,
            reg_covar=1e-6, n_init=5,
        ).fit(X_tr)
        candidates["gmm2_raw_soft"] = {
            "vs": gmm_raw.predict_proba(X_vs),
            "ve": gmm_raw.predict_proba(X_ve),
            "te": gmm_raw.predict_proba(X_te),
        }
        # GMM product
        gmm_p = GaussianMixture(
            n_components=2, covariance_type="full", random_state=0,
            reg_covar=1e-6, n_init=5,
        ).fit(F_tr_s)
        candidates["gmm2_product_soft"] = {
            "vs": gmm_p.predict_proba(F_vs_s),
            "ve": gmm_p.predict_proba(F_ve_s),
            "te": gmm_p.predict_proba(F_te_s),
        }
        # Oracle
        candidates["oracle_true_coarse"] = {
            "vs": _one_hot(c_vs),
            "ve": _one_hot(c_ve),
            "te": _one_hot(c_te),
        }

        method_results = {}
        for name, q in candidates.items():
            method_results[name] = {
                "val_select": eval_partition(X_vs, q["vs"], c_vs, seed=0),
                "val_evaluate": eval_partition(X_ve, q["ve"], c_ve, seed=0),
                "test": eval_partition(X_te, q["te"], c_te, seed=0),
            }
        method_results["oracle_true_coarse"]["test"]["ari"] = 1.0
        method_results["oracle_true_coarse"]["test"]["nmi"] = 1.0

        # Soft gate 10 initializations
        init_results = []
        init_models = []
        for init_seed in INIT_SEEDS:
            model = fit_soft_root(X_tr, init_seed)
            q_vs = model.predict_proba(X_vs)
            q_ve = model.predict_proba(X_ve)
            q_te = model.predict_proba(X_te)
            res = {
                "init_seed": init_seed,
                "val_select": eval_partition(X_vs, q_vs, c_vs, seed=0),
                "val_evaluate": eval_partition(X_ve, q_ve, c_ve, seed=0),
                "test": eval_partition(X_te, q_te, c_te, seed=0),
            }
            init_results.append(res)
            init_models.append((model, q_vs, q_ve, q_te))

        best = int(np.argmax([r["val_select"]["score"] for r in init_results]))
        selected = init_results[best]
        model, q_vs, q_ve, q_te = init_models[best]
        method_results["soft_gate_selected"] = {
            "selected_init_seed": selected["init_seed"],
            "val_select": selected["val_select"],
            "val_evaluate": selected["val_evaluate"],
            "test": selected["test"],
            "all_init_test_ari_mean": float(np.mean([r["test"]["ari"] for r in init_results])),
            "all_init_test_ari_std": float(np.std([r["test"]["ari"] for r in init_results], ddof=1)),
            "all_init_test_ari_min": float(np.min([r["test"]["ari"] for r in init_results])),
            "all_init_test_ari_max": float(np.max([r["test"]["ari"] for r in init_results])),
            "all_init_val_select_score_mean": float(
                np.mean([r["val_select"]["score"] for r in init_results])
            ),
        }
        method_results["soft_gate_all_inits"] = init_results

        per_seed.append({
            "seed": seed,
            "runtime_s": time.time() - t0,
            "split_sizes": {
                "train": len(tr), "val_select": len(vs),
                "val_evaluate": len(ve), "test": len(te),
            },
            "methods": method_results,
        })
        print(
            f"seed={seed}: GMMraw ARI={method_results['gmm2_raw_soft']['test']['ari']:.3f} "
            f"GMMprod ARI={method_results['gmm2_product_soft']['test']['ari']:.3f} "
            f"soft ARI={selected['test']['ari']:.3f} "
            f"(all mean={method_results['soft_gate_selected']['all_init_test_ari_mean']:.3f}), "
            f"val_eval score soft={selected['val_evaluate']['score']:.3f}, "
            f"oracle={method_results['oracle_true_coarse']['val_evaluate']['score']:.3f}",
            flush=True,
        )

    def get_values(method, split, field):
        return np.array([
            r["methods"][method][split][field] for r in per_seed
        ], dtype=float)

    methods = ["kmeans_raw", "kmeans_product", "gmm2_product_soft",
               "gmm2_raw_soft", "soft_gate_selected", "oracle_true_coarse"]
    summary = {}
    for m in methods:
        summary[m] = {}
        for split in ("val_select", "val_evaluate", "test"):
            summary[m][split] = {}
            for field in ("delta", "score", "ari", "nmi", "mass_min"):
                vals = get_values(m, split, field)
                summary[m][split][field] = {
                    "mean": float(vals.mean()),
                    "std": float(vals.std(ddof=1)),
                }

    paired = {}
    for comp_method in ("gmm2_raw_soft", "gmm2_product_soft"):
        diff = get_values("soft_gate_selected", "test", "ari") - get_values(
            comp_method, "test", "ari"
        )
        sd = diff.std(ddof=1)
        paired[f"soft_minus_{comp_method}_test_ari"] = {
            "mean": float(diff.mean()),
            "std": float(sd),
            "ci95_low": float(diff.mean() - 1.96 * sd / np.sqrt(len(diff))),
            "ci95_high": float(diff.mean() + 1.96 * sd / np.sqrt(len(diff))),
            "soft_wins": int(np.sum(diff > 0)),
            "per_seed": [float(v) for v in diff],
        }
    diff_val = get_values("soft_gate_selected", "val_evaluate", "score") - get_values(
        "gmm2_raw_soft", "val_evaluate", "score"
    )
    paired["soft_minus_gmm2_raw_val_evaluate_score"] = {
        "mean": float(diff_val.mean()), "std": float(diff_val.std(ddof=1))
    }

    out = {
        "config": {
            "data": "identifiable shared-subspace 6-D, noise=0.1",
            "data_seeds": DATA_SEEDS,
            "init_seeds": INIT_SEEDS,
            "splits": "60% train / 10% val_select / 10% val_evaluate / 20% test",
            "epsilon": EPS,
            "n_perm": N_PERM,
            "selection": "best val_select permutation-calibrated score; labels never used",
        },
        "summary": summary,
        "paired_differences": paired,
        "per_seed": per_seed,
    }
    (out_dir / "root_soft_learning_20seeds.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8"
    )

    lines = [
        "# Paper 2 root partition: 20 seeds, val_select / val_evaluate / test",
        "",
        "Selection uses val_select score only (no labels). Test metrics are diagnostic.",
        "",
        "| Method | Test ARI mean±std | Test NMI mean±std | Val_evaluate score mean±std | Val_select score mean±std |",
        "|---|---:|---:|---:|---:|",
    ]
    for m in methods:
        s = summary[m]
        lines.append(
            f"| {m} | {s['test']['ari']['mean']:.4f}±{s['test']['ari']['std']:.4f} | "
            f"{s['test']['nmi']['mean']:.4f}±{s['test']['nmi']['std']:.4f} | "
            f"{s['val_evaluate']['score']['mean']:.4f}±{s['val_evaluate']['score']['std']:.4f} | "
            f"{s['val_select']['score']['mean']:.4f}±{s['val_select']['score']['std']:.4f} |"
        )
    lines += ["", "Paired differences over seeds:"]
    for key, val in paired.items():
        if "per_seed" in val:
            lines.append(
                f"- {key}: mean={val['mean']:.4f}, 95%CI=[{val['ci95_low']:.4f}, "
                f"{val['ci95_high']:.4f}], soft wins {val['soft_wins']}/20"
            )
        else:
            lines.append(f"- {key}: mean={val['mean']:.4f} ± {val['std']:.4f}")
    (out_dir / "root_soft_learning_20seeds.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    print("\n".join(lines))


if __name__ == "__main__":
    main()
