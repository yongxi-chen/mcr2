"""Depth-2 non-oracle recursive tree learning with hierarchical soft memberships.

Methods:
  - recursive_kmeans: hard K-Means(2) at each node
  - recursive_gmm: soft GMM(2) at each node, hierarchical propagation
  - recursive_soft_gate: MLP soft gate trained with -DeltaR + mass penalty
    (multiple initializations selected by val_select permutation score)

Split acceptance at each node uses val_select permutation-calibrated score > 0
and minimum child mass p_min; val_evaluate and test are never used for choices.

Datasets:
  - identifiable shared-subspace (5 seeds, noise 0.1)
  - easy / medium / hard hierarchy datasets
  - symmetric subspace negative control (3 seeds, noise 0.1)
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import train_test_split

from paper2.hierarchical_model import weighted_split_gain
from paper2.root_soft_learning import (
    EPS,
    SoftGate,
    _one_hot,
    product_features,
    rate_torch,
)
from shared.generate_data import make_shared_subspace_dataset, make_subspace_dataset

P_MIN = 0.05
MIN_SUBSET = 30
N_PERM = 100
INIT_SEEDS = (0, 1, 2, 3, 4)
STEPS = 300
LR = 0.02
LAMBDA_MASS = 10.0


def feature_map(X, mode):
    if mode == "product":
        return product_features(X)
    if mode == "raw":
        return X.copy()
    if mode == "raw_product":
        return np.hstack([X, product_features(X)])
    raise ValueError(mode)


def _make_perms(n, n_perm=N_PERM, seed=0):
    rng = np.random.default_rng(seed)
    return [rng.permutation(n) for _ in range(n_perm)]


def calibration_score(X, q, perms):
    obs = weighted_split_gain(X, q, EPS)["delta"]
    null = np.array([
        weighted_split_gain(X, q[p], EPS)["delta"] for p in perms
    ])
    q95 = float(np.quantile(null, 0.95))
    masses = q.mean(axis=0)
    return {
        "delta": float(obs),
        "perm_q95": q95,
        "score": float(obs - q95),
        "mass_min": float(masses.min()),
        "mass_max": float(masses.max()),
    }


def fit_kmeans_splitter(X):
    km = KMeans(n_clusters=2, n_init=10, random_state=0).fit(X)

    def predict(Xn):
        return _one_hot(km.predict(Xn))

    return predict


def fit_gmm_splitter(X):
    gmm = GaussianMixture(
        n_components=2, covariance_type="full", random_state=0,
        reg_covar=1e-6, n_init=5,
    ).fit(X)

    def predict(Xn):
        return gmm.predict_proba(Xn)

    return predict


def _train_gate(X, F_std, init_seed):
    torch.manual_seed(init_seed)
    Xt = torch.tensor(X, dtype=torch.float64)
    Ft = torch.tensor(F_std, dtype=torch.float64)
    model = SoftGate(F_std.shape[1]).double()
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    m = len(X)
    d = X.shape[1]
    for _ in range(STEPS):
        q = model(Ft)
        masses = q.sum(dim=0)
        M = (Xt.T @ Xt) / m
        r_parent = rate_torch(M, d)
        r_child = 0.0
        for j in range(2):
            Mj = (Xt.T * q[:, j]) @ Xt / masses[j]
            r_child = r_child + (masses[j] / m) * rate_torch(Mj, d)
        delta = r_parent - r_child
        p = masses / m
        pen = (torch.relu(P_MIN - p) ** 2).sum()
        loss = -delta + LAMBDA_MASS * pen
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model


def train_soft_candidates(X_train, mode, init_seeds=INIT_SEEDS):
    F = feature_map(X_train, mode)
    mu = F.mean(axis=0)
    sd = F.std(axis=0)
    sd = np.where(sd < 1e-12, 1.0, sd)
    F_std = (F - mu) / sd
    preds = []
    for init_seed in init_seeds:
        model = _train_gate(X_train, F_std, init_seed)

        def predict(Xn, model=model, mu=mu, sd=sd, mode=mode):
            Fn = (feature_map(Xn, mode) - mu) / sd
            with torch.no_grad():
                return model(torch.tensor(Fn, dtype=torch.float64)).numpy()

        preds.append(predict)
    return preds


def learn_tree(X_tr, X_vs, method, feature_mode="product"):
    tree = {"method": method, "children": {}, "root_accepted": False,
            "root_info": None, "child_info": {}}

    if method == "recursive_kmeans":
        root_pred = fit_kmeans_splitter(X_tr)
    elif method == "recursive_gmm":
        root_pred = fit_gmm_splitter(X_tr)
    elif method == "recursive_soft_gate":
        cands = train_soft_candidates(X_tr, feature_mode)
        perms = _make_perms(len(X_vs), N_PERM, seed=0)
        best = None
        for idx, cand in enumerate(cands):
            q = cand(X_vs)
            info = calibration_score(X_vs, q, perms)
            info["init_idx"] = idx
            if best is None or info["score"] > best[0]["score"]:
                best = (info, cand)
        info, root_pred = best
        tree["root_info"] = info
    else:
        raise ValueError(method)

    if tree["root_info"] is None:
        q_vs_tmp = root_pred(X_vs)
        tree["root_info"] = calibration_score(
            X_vs, q_vs_tmp, _make_perms(len(X_vs), N_PERM, seed=0)
        )
    q_tr = root_pred(X_tr)
    q_vs = root_pred(X_vs)
    tree["root_accepted"] = bool(
        tree["root_info"]["score"] > 0 and tree["root_info"]["mass_min"] >= P_MIN
    )
    tree["root_pred"] = root_pred

    if tree["root_accepted"]:
        root_tr_lab = q_tr.argmax(axis=1)
        root_vs_lab = q_vs.argmax(axis=1)
        for c in (0, 1):
            tr_idx = root_tr_lab == c
            vs_idx = root_vs_lab == c
            child = {"accepted": False, "pred": None, "info": None,
                     "n_train": int(tr_idx.sum()), "n_val_select": int(vs_idx.sum())}
            if tr_idx.sum() >= MIN_SUBSET and vs_idx.sum() >= MIN_SUBSET:
                Xc_tr = X_tr[tr_idx]
                Xc_vs = X_vs[vs_idx]
                if method == "recursive_kmeans":
                    pred = fit_kmeans_splitter(Xc_tr)
                    info = calibration_score(
                        Xc_vs, pred(Xc_vs), _make_perms(len(Xc_vs), N_PERM, seed=c)
                    )
                elif method == "recursive_gmm":
                    pred = fit_gmm_splitter(Xc_tr)
                    info = calibration_score(
                        Xc_vs, pred(Xc_vs), _make_perms(len(Xc_vs), N_PERM, seed=c)
                    )
                else:
                    cands = train_soft_candidates(Xc_tr, feature_mode)
                    perms = _make_perms(len(Xc_vs), N_PERM, seed=c)
                    best = None
                    for idx, cand in enumerate(cands):
                        q = cand(Xc_vs)
                        inf = calibration_score(Xc_vs, q, perms)
                        inf["init_idx"] = idx
                        if best is None or inf["score"] > best[0]["score"]:
                            best = (inf, cand)
                    info, pred = best
                child["pred"] = pred
                child["info"] = info
                child["accepted"] = bool(
                    info["score"] > 0 and info["mass_min"] >= P_MIN
                )
            tree["children"][c] = child
            tree["child_info"][str(c)] = {
                "n_train": child["n_train"],
                "n_val_select": child["n_val_select"],
                "accepted": child["accepted"],
                **({"score": child["info"]["score"],
                    "delta": child["info"]["delta"],
                    "mass_min": child["info"]["mass_min"]}
                   if child["info"] is not None else {}),
            }
    return tree


def predict_tree(tree, X):
    q_root = tree["root_pred"](X)
    if not tree["root_accepted"]:
        # A rejected root split means the tree is a single leaf.
        zeros = np.zeros(len(X), dtype=int)
        return zeros, zeros.copy(), 1
    coarse = q_root.argmax(axis=1)
    leaf_resps = []
    for c in (0, 1):
        child = tree["children"].get(c)
        if child is not None and child["accepted"]:
            qc = child["pred"](X)
            leaf_resps.append(q_root[:, c] * qc[:, 0])
            leaf_resps.append(q_root[:, c] * qc[:, 1])
        else:
            leaf_resps.append(q_root[:, c])
    if len(leaf_resps) == 1:
        fine = np.zeros(len(X), dtype=int)
    else:
        fine = np.stack(leaf_resps, axis=1).argmax(axis=1)
    return coarse, fine, len(leaf_resps)


def split_four_way(coarse, fine, seed):
    idx = np.arange(len(fine))
    tr, rest = train_test_split(idx, test_size=0.4, random_state=seed, stratify=fine)
    te, val = train_test_split(rest, test_size=0.5, random_state=seed, stratify=fine[rest])
    vs, ve = train_test_split(val, test_size=0.5, random_state=seed, stratify=fine[val])
    return tr, vs, ve, te


def evaluate_tree(X, coarse_true, fine_true, tree):
    coarse_pred, fine_pred, leaf_count = predict_tree(tree, X)
    return {
        "coarse_ari": float(adjusted_rand_score(coarse_true, coarse_pred)),
        "coarse_nmi": float(normalized_mutual_info_score(coarse_true, coarse_pred)),
        "fine_ari": float(adjusted_rand_score(fine_true, fine_pred)),
        "fine_nmi": float(normalized_mutual_info_score(fine_true, fine_pred)),
        "leaf_count": int(leaf_count),
        "root_accepted": bool(tree["root_accepted"]),
        "children_accepted": {
            str(c): tree["children"][c]["accepted"] for c in tree["children"]
        },
    }


def oracle_metrics(coarse_true, fine_true):
    return {
        "coarse_ari": 1.0, "coarse_nmi": 1.0,
        "fine_ari": 1.0, "fine_nmi": 1.0,
        "leaf_count": 4, "root_accepted": True,
        "children_accepted": {"0": True, "1": True},
    }


def run_dataset(X, coarse, fine, data_seed, feature_mode, methods):
    tr, vs, ve, te = split_four_way(coarse, fine, data_seed)
    out = {}
    for method in methods:
        t0 = time.time()
        tree = learn_tree(X[tr], X[vs], method, feature_mode=feature_mode)
        res = {
            "runtime_s": time.time() - t0,
            "root_info": tree["root_info"],
            "child_info": tree["child_info"],
            "val_evaluate": evaluate_tree(X[ve], coarse[ve], fine[ve], tree),
            "test": evaluate_tree(X[te], coarse[te], fine[te], tree),
        }
        out[method] = res
    out["oracle_true_hierarchy"] = {
        "val_evaluate": oracle_metrics(coarse[ve], fine[ve]),
        "test": oracle_metrics(coarse[te], fine[te]),
    }
    return out


def main():
    root = Path(__file__).resolve().parents[1]
    out_dir = root / "results" / "paper2"
    out_dir.mkdir(parents=True, exist_ok=True)
    methods = ["recursive_kmeans", "recursive_gmm", "recursive_soft_gate"]

    out = {"config": {
        "p_min": P_MIN, "n_perm": N_PERM, "init_seeds": list(INIT_SEEDS),
        "steps": STEPS, "lr": LR, "lambda_mass": LAMBDA_MASS,
        "splits": "60% train / 10% val_select / 10% val_evaluate / 20% test",
    }}
    all_res = {"identifiable_shared": {}, "difficulty": {}, "symmetric": {}}

    # 1) Identifiable shared subspace, 5 seeds, noise 0.1
    for seed in range(5):
        ds = make_shared_subspace_dataset(noise=0.1, n_per_class=500, d=6, seed=seed)
        res = run_dataset(ds["X"], ds["coarse"], ds["fine"], seed, "product", methods)
        all_res["identifiable_shared"][str(seed)] = res
        print(
            f"[identifiable seed={seed}] "
            + " | ".join(
                f"{m}: coarse={res[m]['test']['coarse_ari']:.3f}, "
                f"fine={res[m]['test']['fine_ari']:.3f}"
                for m in methods
            ),
            flush=True,
        )

    # 2) easy / medium / hard hierarchy datasets
    diff_dir = root / "data" / "synthetic" / "difficulty"
    for name in ("easy", "medium", "hard"):
        d = np.load(diff_dir / f"{name}_hier_4cluster_8d.npz", allow_pickle=True)
        res = run_dataset(d["X"], d["coarse"], d["fine"], 0, "raw", methods)
        all_res["difficulty"][name] = res
        print(
            f"[{name}] "
            + " | ".join(
                f"{m}: coarse={res[m]['test']['coarse_ari']:.3f}, "
                f"fine={res[m]['test']['fine_ari']:.3f}"
                for m in methods
            ),
            flush=True,
        )

    # 3) Symmetric negative control, 3 seeds, noise 0.1
    for seed in range(3):
        ds = make_subspace_dataset(noise=0.1, n_per_class=500, d=8, seed=seed)
        res = run_dataset(ds["X"], ds["coarse"], ds["fine"], seed, "product", methods)
        all_res["symmetric"][str(seed)] = res
        print(
            f"[symmetric seed={seed}] "
            + " | ".join(
                f"{m}: coarse={res[m]['test']['coarse_ari']:.3f}, "
                f"fine={res[m]['test']['fine_ari']:.3f}"
                for m in methods
            ),
            flush=True,
        )

    out["results"] = all_res
    (out_dir / "recursive_tree_learning.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8"
    )

    lines = [
        "# Paper 2 depth-2 non-oracle recursive tree learning (test metrics)",
        "",
        "Submission acceptance uses val_select permutation score only.",
        "",
        "## Identifiable shared-subspace (5 seeds, noise=0.1, product features for soft gate)",
        "",
        "| Method | Coarse ARI mean±std | Fine ARI mean±std | Fine NMI mean±std | Leaf count mean |",
        "|---|---:|---:|---:|---:|",
    ]
    for m in methods + ["oracle_true_hierarchy"]:
        rows = [all_res["identifiable_shared"][str(s)][m]["test"] for s in range(5)]
        def ms(key):
            a = np.array([r[key] for r in rows], dtype=float)
            return f"{a.mean():.4f}±{a.std(ddof=1):.4f}"
        lines.append(
            f"| {m} | {ms('coarse_ari')} | {ms('fine_ari')} | "
            f"{ms('fine_nmi')} | {np.mean([r['leaf_count'] for r in rows]):.2f} |"
        )
    lines += [
        "",
        "## Difficulty hierarchy datasets (seed 100, raw features for soft gate)",
        "",
        "| Dataset | Method | Coarse ARI | Fine ARI | Fine NMI | Leaf count |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for name in ("easy", "medium", "hard"):
        for m in methods + ["oracle_true_hierarchy"]:
            t = all_res["difficulty"][name][m]["test"]
            lines.append(
                f"| {name} | {m} | {t['coarse_ari']:.4f} | {t['fine_ari']:.4f} | "
                f"{t['fine_nmi']:.4f} | {t['leaf_count']} |"
            )
    lines += [
        "",
        "## Symmetric negative control (3 seeds, noise=0.1)",
        "",
        "Symmetric data has three equally valid pairings in theory; coarse ARI against "
        "one externally defined semantic pairing is not expected to be uniquely recoverable.",
        "",
        "| Method | Coarse ARI vs semantic pairing mean±std | Fine ARI mean±std | Leaf count mean |",
        "|---|---:|---:|---:|",
    ]
    for m in methods:
        rows = [all_res["symmetric"][str(s)][m]["test"] for s in range(3)]
        ca = np.array([r["coarse_ari"] for r in rows])
        fa = np.array([r["fine_ari"] for r in rows])
        lines.append(
            f"| {m} | {ca.mean():.4f}±{ca.std(ddof=1):.4f} | "
            f"{fa.mean():.4f}±{fa.std(ddof=1):.4f} | "
            f"{np.mean([r['leaf_count'] for r in rows]):.2f} |"
        )
    (out_dir / "recursive_tree_learning.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    print("\n".join(lines))


if __name__ == "__main__":
    main()
