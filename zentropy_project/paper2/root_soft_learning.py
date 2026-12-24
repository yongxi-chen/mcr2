"""Non-oracle root-level (A vs B) learning on identifiable shared-subspace data.

Compares:
  - K-Means on raw features
  - K-Means on external product features phi(x)=upper(x x^T)
  - GMM(2) on raw features (soft responsibilities)
  - Soft root gate trained with -DeltaR + mass penalty on product features
    (10 initializations; model selected by validation permutation-calibrated score)

Permutation calibration: shuffle validation responsibilities across samples to
preserve child masses, repeat 100 times, and subtract the 95th percentile.
No labels are used for training or model selection; labels are used only for
post-hoc test ARI/NMI and diagnostics.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from paper2.hierarchical_model import weighted_split_gain
from shared.generate_data import make_shared_subspace_dataset

DATA_SEEDS = [0, 1, 2, 3, 4]
INIT_SEEDS = list(range(10))
NOISE = 0.1
EPS = 1.0
N_PERM = 100
P_MIN = 0.1
LAMBDA_MASS = 10.0
STEPS = 400
LR = 0.02


def product_features(X):
    d = X.shape[1]
    iu, ju = np.triu_indices(d)
    return (X[:, iu] * X[:, ju]).astype(np.float64)


def _one_hot(labels):
    labels = np.asarray(labels)
    classes = np.unique(labels)
    q = np.zeros((len(labels), len(classes)), dtype=float)
    for idx, c in enumerate(classes):
        q[labels == c, idx] = 1.0
    return q


def evaluate_partition(X_val, q_val, X_test, q_test, coarse_val, coarse_test,
                       seed=0, n_perm=N_PERM):
    obs = weighted_split_gain(X_val, q_val, EPS)["delta"]
    rng = np.random.default_rng(seed)
    null = []
    for _ in range(n_perm):
        perm = rng.permutation(len(q_val))
        null.append(weighted_split_gain(X_val, q_val[perm], EPS)["delta"])
    null = np.asarray(null)
    q95 = float(np.quantile(null, 0.95))
    test_fit = weighted_split_gain(X_test, q_test, EPS)
    pred_test = q_test.argmax(axis=1)
    masses = q_val.mean(axis=0)
    return {
        "val_delta": float(obs),
        "val_perm_q95": q95,
        "val_score": float(obs - q95),
        "val_mass_min": float(masses.min()),
        "val_mass_max": float(masses.max()),
        "test_delta": float(test_fit["delta"]),
        "test_mass_min": float(q_test.mean(axis=0).min()),
        "test_ari": float(adjusted_rand_score(coarse_test, pred_test)),
        "test_nmi": float(normalized_mutual_info_score(coarse_test, pred_test)),
        "test_pred_masses": [float(v) for v in q_test.mean(axis=0)],
    }


def rate_torch(M, d):
    A = torch.eye(d, dtype=M.dtype) + (d / EPS**2) * M
    _, logdet = torch.linalg.slogdet(A)
    return 0.5 * logdet


class SoftGate(nn.Module):
    def __init__(self, in_dim, hidden=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 2),
        )

    def forward(self, x):
        return torch.softmax(self.net(x), dim=1)


def fit_soft_gate(X, Xfeat, init_seed):
    torch.manual_seed(init_seed)
    Xt = torch.tensor(X, dtype=torch.float64)
    Ft = torch.tensor(Xfeat, dtype=torch.float64)
    model = SoftGate(Xfeat.shape[1]).double()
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


class SoftRootModel:
    def __init__(self, model, feat_mean, feat_std):
        self.model = model
        self.feat_mean = feat_mean
        self.feat_std = feat_std

    def predict_proba(self, X):
        F = product_features(X)
        F = (F - self.feat_mean) / self.feat_std
        with torch.no_grad():
            q = self.model(torch.tensor(F, dtype=torch.float64)).numpy()
        return q


def fit_soft_root(X_train, init_seed):
    F_train = product_features(X_train)
    mu = F_train.mean(axis=0)
    sd = F_train.std(axis=0)
    sd = np.where(sd < 1e-12, 1.0, sd)
    F_std = (F_train - mu) / sd
    model = fit_soft_gate(X_train, F_std, init_seed)
    return SoftRootModel(model, mu, sd)


def main():
    root = Path(__file__).resolve().parents[1]
    out_dir = root / "results" / "paper2"
    out_dir.mkdir(parents=True, exist_ok=True)

    all_results = []
    for seed in DATA_SEEDS:
        ds = make_shared_subspace_dataset(noise=NOISE, n_per_class=500, d=6, seed=seed)
        X, coarse, fine = ds["X"], ds["coarse"], ds["fine"]
        idx = np.arange(len(X))
        tr, rest = train_test_split(idx, test_size=0.4, random_state=seed, stratify=fine)
        va, te = train_test_split(rest, test_size=0.5, random_state=seed, stratify=fine[rest])

        X_tr, X_va, X_te = X[tr], X[va], X[te]
        c_va, c_te = coarse[va], coarse[te]
        F_tr, F_va, F_te = product_features(X_tr), product_features(X_va), product_features(X_te)

        methods = {}

        # K-Means raw
        km = KMeans(n_clusters=2, n_init=10, random_state=0).fit(X_tr)
        methods["kmeans_raw"] = evaluate_partition(
            X_va, _one_hot(km.predict(X_va)),
            X_te, _one_hot(km.predict(X_te)),
            c_va, c_te, seed=0
        )

        # K-Means product features (raw product features)
        km_phi = KMeans(n_clusters=2, n_init=10, random_state=0).fit(F_tr)
        methods["kmeans_product"] = evaluate_partition(
            X_va, _one_hot(km_phi.predict(F_va)),
            X_te, _one_hot(km_phi.predict(F_te)),
            c_va, c_te, seed=0
        )

        # GMM(2) on standardized product features (strong simple baseline on phi)
        f_scaler = StandardScaler().fit(F_tr)
        F_tr_s = f_scaler.transform(F_tr)
        F_va_s = f_scaler.transform(F_va)
        F_te_s = f_scaler.transform(F_te)
        gmm_phi = GaussianMixture(
            n_components=2, covariance_type="full", random_state=0,
            reg_covar=1e-6, n_init=5
        ).fit(F_tr_s)
        methods["gmm2_product_soft"] = evaluate_partition(
            X_va, gmm_phi.predict_proba(F_va_s),
            X_te, gmm_phi.predict_proba(F_te_s),
            c_va, c_te, seed=0
        )

        # GMM(2) raw soft responsibilities
        gmm = GaussianMixture(
            n_components=2, covariance_type="full", random_state=0,
            reg_covar=1e-6, n_init=5
        ).fit(X_tr)
        q_va = gmm.predict_proba(X_va)
        q_te = gmm.predict_proba(X_te)
        methods["gmm2_raw_soft"] = evaluate_partition(
            X_va, q_va, X_te, q_te, c_va, c_te, seed=0
        )

        # Oracle reference (diagnostic only)
        oracle_va = _one_hot(c_va)
        oracle_te = _one_hot(c_te)
        methods["oracle_true_coarse"] = evaluate_partition(
            X_va, oracle_va, X_te, oracle_te, c_va, c_te, seed=0
        )
        methods["oracle_true_coarse"]["test_ari"] = 1.0
        methods["oracle_true_coarse"]["test_nmi"] = 1.0

        # Soft root model: 10 inits
        inits = []
        soft_models = []
        for init_seed in INIT_SEEDS:
            model = fit_soft_root(X_tr, init_seed)
            q_val = model.predict_proba(X_va)
            q_test = model.predict_proba(X_te)
            res = evaluate_partition(
                X_va, q_val, X_te, q_test, c_va, c_te, seed=0
            )
            res["init_seed"] = init_seed
            inits.append(res)
            soft_models.append(model)

        best_idx = int(np.argmax([r["val_score"] for r in inits]))
        selected = inits[best_idx]
        all_ari = np.array([r["test_ari"] for r in inits])
        methods["soft_gate_selected_by_val_score"] = {
            **selected,
            "selected_init_seed": selected["init_seed"],
            "all_init_test_ari_mean": float(all_ari.mean()),
            "all_init_test_ari_std": float(all_ari.std(ddof=1)),
            "all_init_test_ari_min": float(all_ari.min()),
            "all_init_test_ari_max": float(all_ari.max()),
        }
        methods["soft_gate_all_inits"] = inits

        all_results.append({"data_seed": seed, "methods": methods})
        print(
            f"seed={seed}: kmeans_raw ARI={methods['kmeans_raw']['test_ari']:.3f}, "
            f"kmeans_product ARI={methods['kmeans_product']['test_ari']:.3f}, "
            f"gmm2_product ARI={methods['gmm2_product_soft']['test_ari']:.3f}, "
            f"gmm2_raw ARI={methods['gmm2_raw_soft']['test_ari']:.3f}, "
            f"soft selected ARI={selected['test_ari']:.3f} "
            f"(all-init mean={all_ari.mean():.3f}, max={all_ari.max():.3f}), "
            f"oracle val_delta={methods['oracle_true_coarse']['val_delta']:.3f}"
        )

    out = {
        "config": {
            "data": "identifiable shared-subspace 6-D, noise=0.1, n=500/leaf",
            "data_seeds": DATA_SEEDS,
            "epsilon": EPS,
            "init_seeds": INIT_SEEDS,
            "n_perm": N_PERM,
            "p_min": P_MIN,
            "lambda_mass": LAMBDA_MASS,
            "steps": STEPS,
            "lr": LR,
            "selection": "best validation permutation-calibrated score; no labels",
        },
        "per_seed": all_results,
    }
    (out_dir / "root_soft_learning.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8"
    )

    keys = ["kmeans_raw", "kmeans_product", "gmm2_product_soft", "gmm2_raw_soft",
            "oracle_true_coarse", "soft_gate_selected_by_val_score"]
    lines = [
        "# Paper 2 non-oracle root partition (5 data seeds, test coarse metrics)",
        "",
        "Selection of soft-gate initialization uses validation score only; "
        "test ARI/NMI reported for diagnosis.",
        "",
        "| Method | Test ARI mean±std | Test NMI mean±std | Val ΔR mean±std | Val score mean±std |",
        "|---|---:|---:|---:|---:|",
    ]
    for key in keys:
        rows = [r["methods"][key] for r in all_results]
        def ms(field):
            a = np.array([r[field] for r in rows])
            return f"{a.mean():.4f}±{a.std(ddof=1):.4f}"
        lines.append(
            f"| {key} | {ms('test_ari')} | {ms('test_nmi')} | "
            f"{ms('val_delta')} | {ms('val_score')} |"
        )
    selected_all = [r["methods"]["soft_gate_selected_by_val_score"]["all_init_test_ari_mean"]
                    for r in all_results]
    lines += [
        "",
        f"Soft-gate all-init test ARI mean across seeds: "
        f"{np.mean(selected_all):.4f} "
        f"(selected-by-val model test ARI mean: "
        f"{np.mean([r['methods']['soft_gate_selected_by_val_score']['test_ari'] for r in all_results]):.4f})",
    ]
    (out_dir / "root_soft_learning.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    print("\n".join(lines))


if __name__ == "__main__":
    main()
