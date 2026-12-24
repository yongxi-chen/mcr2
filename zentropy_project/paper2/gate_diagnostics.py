"""Paper-2 root diagnostics: gate expressiveness and oracle-parent decomposition.

Part A (root gate comparison, identifiable shared-subspace, noise 0.1, 5 seeds):
  - linear_raw        : linear softmax on raw z
  - quadratic_linear  : linear softmax on vech(z z^T)
  - mlp_product       : 1-hidden-layer MLP on vech(z z^T)
  - gmm2_raw_soft     : full-covariance GMM(2) on raw z
  - gmm2_product_soft : full-covariance GMM(2) on standardized vech(z z^T)
  Trained gates use 10 initializations; selection by val_select score only.
  Records score-ARI relations and partitioning consistency diagnostics.

Part B (oracle-parent vs predicted-parent fine-level error decomposition):
  Child learners: GMM(2) raw and soft gate on product features.
  Parent source: true coarse labels (oracle) or GMM(2)-raw predicted coarse.
  Splits: 60/10/10/20 train/val_select/val_evaluate/test.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from scipy.stats import spearmanr
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from paper2.hierarchical_model import weighted_split_gain
from paper2.root_soft_learning import (
    EPS,
    SoftGate,
    _one_hot,
    product_features,
    rate_torch,
)
from shared.generate_data import make_shared_subspace_dataset

DATA_SEEDS = [0, 1, 2, 3, 4]
INIT_SEEDS = list(range(10))
CHILD_INITS = (0, 1, 2)
N_PERM = 100
P_MIN = 0.1
LAMBDA_MASS = 10.0
STEPS = 400
LR = 0.02
NOISE = 0.1


def feature_map(X, mode):
    if mode == "raw":
        return X.copy()
    if mode == "product":
        return product_features(X)
    raise ValueError(mode)


class LinearGate(nn.Module):
    def __init__(self, in_dim):
        super().__init__()
        self.fc = nn.Linear(in_dim, 2)

    def forward(self, x):
        return torch.softmax(self.fc(x), dim=1)


def train_gate(X, F_std, init_seed, model_kind):
    torch.manual_seed(init_seed)
    Xt = torch.tensor(X, dtype=torch.float64)
    Ft = torch.tensor(F_std, dtype=torch.float64)
    if model_kind == "linear":
        model = LinearGate(F_std.shape[1]).double()
    else:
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


def fit_gate_candidate(X_train, mode, model_kind, init_seed):
    F = feature_map(X_train, mode)
    mu = F.mean(axis=0)
    sd = F.std(axis=0)
    sd = np.where(sd < 1e-12, 1.0, sd)
    F_std = (F - mu) / sd
    model = train_gate(X_train, F_std, init_seed, model_kind)

    def predict(Xn):
        Fn = (feature_map(Xn, mode) - mu) / sd
        with torch.no_grad():
            return model(torch.tensor(Fn, dtype=torch.float64)).numpy()

    return predict


def _make_perms(n, n_perm=N_PERM, seed=0):
    rng = np.random.default_rng(seed)
    return [rng.permutation(n) for _ in range(n_perm)]


def score_partition(X, q, perms):
    obs = weighted_split_gain(X, q, EPS)["delta"]
    null = np.array([weighted_split_gain(X, q[p], EPS)["delta"] for p in perms])
    q95 = float(np.quantile(null, 0.95))
    masses = q.mean(axis=0)
    pred = q.argmax(axis=1)
    ent = float(-np.mean(np.sum(np.where(q > 0, q * np.log(q + 1e-300), 0.0), axis=1)))
    return {
        "delta": float(obs),
        "perm_q95": q95,
        "score": float(obs - q95),
        "mass_min": float(masses.min()),
        "mass_max": float(masses.max()),
        "mean_entropy": ent,
        "pred": pred,
    }


def co_membership_agreement(y_true, y_pred):
    n = len(y_true)
    if n < 2:
        return 1.0
    same_true = y_true[:, None] == y_true[None, :]
    same_pred = y_pred[:, None] == y_pred[None, :]
    iu = np.triu_indices(n, k=1)
    return float(np.mean(same_true[iu] == same_pred[iu]))


def split_four_way(coarse, fine, seed):
    idx = np.arange(len(fine))
    tr, rest = train_test_split(idx, test_size=0.4, random_state=seed, stratify=fine)
    te, val = train_test_split(rest, test_size=0.5, random_state=seed, stratify=fine[rest])
    vs, ve = train_test_split(val, test_size=0.5, random_state=seed, stratify=fine[val])
    return tr, vs, ve, te


def evaluate_soft_method(q_vs, q_ve, q_te, X_vs, X_ve, X_te, c_vs, c_ve, c_te,
                         perms_vs, perms_ve, perms_te):
    vs = score_partition(X_vs, q_vs, perms_vs)
    ve = score_partition(X_ve, q_ve, perms_ve)
    te = score_partition(X_te, q_te, perms_te)
    return {
        "val_select": {k: v for k, v in vs.items() if k != "pred"},
        "val_evaluate": {k: v for k, v in ve.items() if k != "pred"},
        "test": {
            **{k: v for k, v in te.items() if k != "pred"},
            "ari": float(adjusted_rand_score(c_te, te["pred"])),
            "nmi": float(normalized_mutual_info_score(c_te, te["pred"])),
            "co_membership_agreement_oracle": co_membership_agreement(c_te, te["pred"]),
        },
    }


def main():
    root = Path(__file__).resolve().parents[1]
    out_dir = root / "results" / "paper2"
    out_dir.mkdir(parents=True, exist_ok=True)

    per_seed = []
    for seed in DATA_SEEDS:
        t0 = time.time()
        ds = make_shared_subspace_dataset(noise=NOISE, n_per_class=500, d=6, seed=seed)
        X, coarse, fine = ds["X"], ds["coarse"], ds["fine"]
        tr, vs, ve, te = split_four_way(coarse, fine, seed)
        X_tr, X_vs, X_ve, X_te = X[tr], X[vs], X[ve], X[te]
        c_vs, c_ve, c_te = coarse[vs], coarse[ve], coarse[te]
        F_tr, F_vs, F_ve, F_te = map(product_features, (X_tr, X_vs, X_ve, X_te))
        scaler = StandardScaler().fit(F_tr)
        F_tr_s, F_vs_s, F_ve_s, F_te_s = (
            scaler.transform(F_tr), scaler.transform(F_vs),
            scaler.transform(F_ve), scaler.transform(F_te),
        )
        perms_vs = _make_perms(len(X_vs), N_PERM, seed=0)
        perms_ve = _make_perms(len(X_ve), N_PERM, seed=1)
        perms_te = _make_perms(len(X_te), N_PERM, seed=2)

        methods = {}

        # Fixed GMM baselines
        gmm_raw = GaussianMixture(
            n_components=2, covariance_type="full", random_state=0,
            reg_covar=1e-6, n_init=5,
        ).fit(X_tr)
        gmm_raw_te_pred = gmm_raw.predict_proba(X_te).argmax(axis=1)
        methods["gmm2_raw_soft"] = evaluate_soft_method(
            gmm_raw.predict_proba(X_vs), gmm_raw.predict_proba(X_ve),
            gmm_raw.predict_proba(X_te), X_vs, X_ve, X_te,
            c_vs, c_ve, c_te, perms_vs, perms_ve, perms_te,
        )
        gmm_prod = GaussianMixture(
            n_components=2, covariance_type="full", random_state=0,
            reg_covar=1e-6, n_init=5,
        ).fit(F_tr_s)
        gmm_prod_te_pred = gmm_prod.predict_proba(F_te_s).argmax(axis=1)
        methods["gmm2_product_soft"] = evaluate_soft_method(
            gmm_prod.predict_proba(F_vs_s), gmm_prod.predict_proba(F_ve_s),
            gmm_prod.predict_proba(F_te_s), X_vs, X_ve, X_te,
            c_vs, c_ve, c_te, perms_vs, perms_ve, perms_te,
        )

        # Trained gate variants, 10 initializations each
        gate_specs = {
            "linear_raw": ("raw", "linear"),
            "quadratic_linear": ("product", "linear"),
            "mlp_product": ("product", "mlp"),
        }
        all_gate_records = {}
        for name, (mode, kind) in gate_specs.items():
            records = []
            records_preds = []
            for init_seed in INIT_SEEDS:
                pred = fit_gate_candidate(X_tr, mode, kind, init_seed)
                res = evaluate_soft_method(
                    pred(X_vs), pred(X_ve), pred(X_te),
                    X_vs, X_ve, X_te, c_vs, c_ve, c_te,
                    perms_vs, perms_ve, perms_te,
                )
                res["init_seed"] = init_seed
                records.append(res)
                records_preds.append(pred(X_te).argmax(axis=1))
            best = int(np.argmax([r["val_select"]["score"] for r in records]))
            sel = {**records[best], "selected_init_seed": records[best]["init_seed"]}
            sel["all_init_test_ari_mean"] = float(
                np.mean([r["test"]["ari"] for r in records])
            )
            sel["all_init_test_ari_std"] = float(
                np.std([r["test"]["ari"] for r in records], ddof=1)
            )
            sel["all_init_test_ari_min"] = float(
                np.min([r["test"]["ari"] for r in records])
            )
            sel["all_init_test_ari_max"] = float(
                np.max([r["test"]["ari"] for r in records])
            )
            pairwise_aris = [
                adjusted_rand_score(records_preds[i], records_preds[j])
                for i in range(len(records_preds))
                for j in range(i + 1, len(records_preds))
            ]
            sel["mean_pairwise_ari_between_inits"] = float(np.mean(pairwise_aris))
            sel["selected_vs_gmm_raw_test_agreement_ari"] = float(
                adjusted_rand_score(records_preds[best], gmm_raw_te_pred)
            )
            methods[name] = sel
            all_gate_records[name] = records

        # Score-ARI correlation and pairwise ARI across selected candidates.
        # Recompute predictions for pairwise ARI among gate initializations is costly;
        # store none; use correlation of scores with test ARI across all inits.
        score_ari = {}
        for name, records in all_gate_records.items():
            scores = [r["val_select"]["score"] for r in records]
            aris = [r["test"]["ari"] for r in records]
            rho, pval = spearmanr(scores, aris)
            score_ari[name] = {
                "spearman_val_select_score_vs_test_ari": float(rho),
                "pvalue": float(pval),
            }
        # Cross-method pooled correlation
        pooled_scores, pooled_aris = [], []
        for name, records in all_gate_records.items():
            pooled_scores.extend([r["val_select"]["score"] for r in records])
            pooled_aris.extend([r["test"]["ari"] for r in records])
        rho, pval = spearmanr(pooled_scores, pooled_aris)
        score_ari["pooled_gate_inits"] = {
            "spearman_val_select_score_vs_test_ari": float(rho),
            "pvalue": float(pval),
        }

        # Part B: oracle-parent vs predicted-parent fine-level decomposition
        def child_fit_predict_gmm(X_sub_tr, X_sub_te):
            gm = GaussianMixture(
                n_components=2, covariance_type="full", random_state=0,
                reg_covar=1e-6, n_init=5,
            ).fit(X_sub_tr)
            return gm.predict_proba(X_sub_te).argmax(axis=1)

        def child_fit_predict_soft(X_sub_tr, X_sub_vs, X_sub_te, seed_offset):
            Fs_tr = feature_map(X_sub_tr, "product")
            mu = Fs_tr.mean(axis=0)
            sd = Fs_tr.std(axis=0)
            sd = np.where(sd < 1e-12, 1.0, sd)
            F_std = (Fs_tr - mu) / sd
            perms = _make_perms(len(X_sub_vs), N_PERM, seed=seed_offset)
            best = None
            for init_seed in CHILD_INITS:
                model = train_gate(X_sub_tr, F_std, init_seed, "mlp")
                def predict(Xn, model=model, mu=mu, sd=sd):
                    Fn = (feature_map(Xn, "product") - mu) / sd
                    with torch.no_grad():
                        return model(torch.tensor(Fn, dtype=torch.float64)).numpy()
                q_vs = predict(X_sub_vs)
                sc = score_partition(X_sub_vs, q_vs, perms)["score"]
                if best is None or sc > best[0]:
                    best = (sc, predict)
            pred_fn = best[1]
            return pred_fn(X_sub_te).argmax(axis=1), best[0], pred_fn

        def run_child_learner(parent_train, parent_vs, parent_te, learner):
            fine_pred = np.zeros(len(parent_te), dtype=int)
            for c in (0, 1):
                tr_idx = parent_train == c
                vs_idx = parent_vs == c
                te_idx = parent_te == c
                if te_idx.sum() == 0:
                    continue
                if learner == "gmm_child":
                    sub = child_fit_predict_gmm(X_tr[tr_idx], X_te[te_idx])
                else:
                    sub, _, _ = child_fit_predict_soft(
                        X_tr[tr_idx], X_vs[vs_idx], X_te[te_idx], seed_offset=c + 10
                    )
                fine_pred[te_idx] = 2 * c + sub
            return float(adjusted_rand_score(fine[te], fine_pred))

        # Predicted parent via GMM2 raw root
        coarse_root_pred_tr = gmm_raw.predict(X_tr)
        coarse_root_pred_vs = gmm_raw.predict(X_vs)
        coarse_root_pred_te = gmm_raw.predict(X_te)
        decomposition = {
            "predicted_parent_coarse_test_ari": float(
                adjusted_rand_score(coarse[te], coarse_root_pred_te)
            ),
            "oracle_parent": {},
            "predicted_parent_gmm_root": {},
        }
        for learner in ("gmm_child", "soft_child"):
            decomposition["oracle_parent"][learner] = run_child_learner(
                coarse[tr], coarse[vs], coarse[te], learner
            )
            decomposition["predicted_parent_gmm_root"][learner] = run_child_learner(
                coarse_root_pred_tr, coarse_root_pred_vs, coarse_root_pred_te, learner
            )

        per_seed.append({
            "seed": seed,
            "runtime_s": time.time() - t0,
            "methods": methods,
            "score_ari": score_ari,
            "decomposition": decomposition,
        })
        print(
            f"seed={seed}: " + ", ".join(
                f"{m} ARI={methods[m]['test']['ari']:.3f}"
                for m in ("linear_raw", "quadratic_linear", "mlp_product",
                          "gmm2_raw_soft", "gmm2_product_soft")
            ) + f" | decomp GMM oracle={decomposition['oracle_parent']['gmm_child']:.3f} "
                f"pred={decomposition['predicted_parent_gmm_root']['gmm_child']:.3f}"
                f" | soft oracle={decomposition['oracle_parent']['soft_child']:.3f} "
                f"pred={decomposition['predicted_parent_gmm_root']['soft_child']:.3f}",
            flush=True,
        )

    methods = ["linear_raw", "quadratic_linear", "mlp_product",
               "gmm2_raw_soft", "gmm2_product_soft"]
    summary = {}
    for m in methods:
        summary[m] = {}
        for field in ("test_ari", "test_nmi", "val_select_score",
                      "val_evaluate_score", "test_score", "mass_min",
                      "mean_entropy", "co_membership_agreement_oracle"):
            vals = []
            for r in per_seed:
                mm = r["methods"][m]
                if field == "test_ari":
                    v = mm["test"]["ari"]
                elif field == "test_nmi":
                    v = mm["test"]["nmi"]
                elif field == "val_select_score":
                    v = mm["val_select"]["score"]
                elif field == "val_evaluate_score":
                    v = mm["val_evaluate"]["score"]
                elif field == "test_score":
                    v = mm["test"]["score"]
                elif field == "mass_min":
                    v = mm["val_select"]["mass_min"]
                elif field == "mean_entropy":
                    v = mm["val_select"]["mean_entropy"]
                else:
                    v = mm["test"]["co_membership_agreement_oracle"]
                vals.append(v)
            summary[m][field] = {
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals, ddof=1)),
            }
        if "all_init_test_ari_mean" in per_seed[0]["methods"][m]:
            summary[m]["all_init_test_ari_mean"] = {
                "mean": float(np.mean([r["methods"][m]["all_init_test_ari_mean"]
                                       for r in per_seed])),
                "std": float(np.std([r["methods"][m]["all_init_test_ari_mean"]
                                     for r in per_seed], ddof=1)),
            }
        for extra in ("mean_pairwise_ari_between_inits",
                      "selected_vs_gmm_raw_test_agreement_ari"):
            if extra in per_seed[0]["methods"][m]:
                vals = [r["methods"][m][extra] for r in per_seed]
                summary[m][extra] = {
                    "mean": float(np.mean(vals)),
                    "std": float(np.std(vals, ddof=1)),
                }

    decomp_summary = {}
    for parent_key in ("oracle_parent", "predicted_parent_gmm_root"):
        decomp_summary[parent_key] = {}
        for learner in ("gmm_child", "soft_child"):
            vals = np.array([r["decomposition"][parent_key][learner] for r in per_seed])
            decomp_summary[parent_key][learner] = {
                "mean": float(vals.mean()),
                "std": float(vals.std(ddof=1)),
            }
    paired = {}
    for learner in ("gmm_child", "soft_child"):
        diff = np.array([
            r["decomposition"]["oracle_parent"][learner]
            - r["decomposition"]["predicted_parent_gmm_root"][learner]
            for r in per_seed
        ])
        sd = diff.std(ddof=1)
        paired[learner] = {
            "mean": float(diff.mean()),
            "std": float(sd),
            "ci95_low": float(diff.mean() - 1.96 * sd / np.sqrt(len(diff))),
            "ci95_high": float(diff.mean() + 1.96 * sd / np.sqrt(len(diff))),
        }

    # Aggregate score-ARI correlations
    score_ari_summary = {}
    for key in ("linear_raw", "quadratic_linear", "mlp_product", "pooled_gate_inits"):
        vals = [r["score_ari"][key]["spearman_val_select_score_vs_test_ari"]
                for r in per_seed]
        score_ari_summary[key] = {
            "mean_spearman": float(np.mean(vals)),
            "std_spearman": float(np.std(vals, ddof=1)),
            "values": [float(v) for v in vals],
        }

    out = {
        "config": {
            "data": "identifiable shared-subspace 6-D, noise=0.1",
            "seeds": DATA_SEEDS,
            "init_seeds": INIT_SEEDS,
            "child_inits": list(CHILD_INITS),
            "splits": "60% train / 10% val_select / 10% val_evaluate / 20% test",
            "epsilon": EPS,
        },
        "root_methods_summary": summary,
        "score_ari_summary": score_ari_summary,
        "decomposition_summary": decomp_summary,
        "decomposition_paired_differences": paired,
        "per_seed": per_seed,
    }
    (out_dir / "gate_diagnostics.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8"
    )

    lines = [
        "# Paper 2 gate expressiveness and oracle-parent error decomposition",
        "",
        "## Root gate comparison (5 seeds, test coarse ARI/NMI)",
        "",
        "| Method | Test ARI mean±std | Test NMI mean±std | Val_select score | Val_evaluate score | Entropy | Mass min | Co-membership agreement |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m in methods:
        s = summary[m]
        lines.append(
            f"| {m} | {s['test_ari']['mean']:.4f}±{s['test_ari']['std']:.4f} | "
            f"{s['test_nmi']['mean']:.4f}±{s['test_nmi']['std']:.4f} | "
            f"{s['val_select_score']['mean']:.4f}±{s['val_select_score']['std']:.4f} | "
            f"{s['val_evaluate_score']['mean']:.4f}±{s['val_evaluate_score']['std']:.4f} | "
            f"{s['mean_entropy']['mean']:.3f}±{s['mean_entropy']['std']:.3f} | "
            f"{s['mass_min']['mean']:.3f}±{s['mass_min']['std']:.3f} | "
            f"{s['co_membership_agreement_oracle']['mean']:.4f}±"
            f"{s['co_membership_agreement_oracle']['std']:.4f} |"
        )
    lines += [
        "",
        "Partition consistency of trained gates:",
    ]
    for m in ("linear_raw", "quadratic_linear", "mlp_product"):
        s = summary[m]
        if "mean_pairwise_ari_between_inits" in s:
            lines.append(
                f"- {m}: mean pairwise test ARI between initializations = "
                f"{s['mean_pairwise_ari_between_inits']['mean']:.3f}±"
                f"{s['mean_pairwise_ari_between_inits']['std']:.3f}; "
                f"selected vs GMM raw test ARI agreement = "
                f"{s['selected_vs_gmm_raw_test_agreement_ari']['mean']:.3f}±"
                f"{s['selected_vs_gmm_raw_test_agreement_ari']['std']:.3f}"
            )
    lines += ["", "Score–ARI Spearman correlations (across initializations):"]
    for k, v in score_ari_summary.items():
        lines.append(f"- {k}: mean rho={v['mean_spearman']:.3f} ± {v['std_spearman']:.3f}")
    lines += [
        "",
        "## Oracle-parent vs predicted-parent fine-level error decomposition",
        "",
        "| Parent source | Child learner | Test fine ARI mean±std |",
        "|---|---|---:|",
    ]
    for parent_key in ("oracle_parent", "predicted_parent_gmm_root"):
        for learner in ("gmm_child", "soft_child"):
            v = decomp_summary[parent_key][learner]
            lines.append(
                f"| {parent_key} | {learner} | {v['mean']:.4f}±{v['std']:.4f} |"
            )
    lines += ["", "Paired oracle − predicted fine ARI differences:"]
    for learner, v in paired.items():
        lines.append(
            f"- {learner}: mean={v['mean']:.4f}, 95%CI=[{v['ci95_low']:.4f}, "
            f"{v['ci95_high']:.4f}]"
        )
    lines.append(
        f"\nPredicted-parent root coarse ARI mean: "
        f"{np.mean([r['decomposition']['predicted_parent_coarse_test_ari'] for r in per_seed]):.4f}"
    )
    (out_dir / "gate_diagnostics.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    print("\n".join(lines))


if __name__ == "__main__":
    main()
