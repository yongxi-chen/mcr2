"""ZENN-inspired hybrid root model: Gaussian mixture likelihood + beta * DeltaR.

For root K=2 on identifiable shared-subspace data:
    L = L_fit - beta * DeltaR + lambda_mass * P_mass
  L_fit(Q,theta) = (1/n) sum_i sum_k q_ik[-log pi_k - log N(x_i|mu_k,Sigma_k)
                                           + tau log q_ik]
  tau = 1.0 (standard variational mixture when beta=0).
  beta=0  : exact EM (matches GMM baseline)
  beta>0  : alternating generalized EM (closed-form M-step; Adam on Q logits)

Multiple initializations (2 random + 1 GMM posterior); selection uses the
validation objective only. val_evaluate and test metrics are diagnostics.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import train_test_split

from paper2.hierarchical_model import weighted_split_gain
from paper2.root_soft_learning import EPS, rate_torch
from shared.generate_data import make_shared_subspace_dataset

DATA_SEEDS = [0, 1, 2, 3, 4]
BETAS = [0.0, 0.1, 1.0]
TAU = 1.0
P_MIN = 0.1
LAMBDA_MASS = 10.0
REG_COVAR = 1e-4
OUTER = 30
INNER = 30
LR = 0.05


def softmax_np(logits):
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def m_step(X, Q):
    n, d = X.shape
    weights = Q.sum(axis=0)
    weights = np.clip(weights, 1e-12, None)
    pi = weights / n
    means = (Q.T @ X) / weights[:, None]
    covs = []
    logN = np.zeros((n, 2), dtype=float)
    for k in range(2):
        Xc = X - means[k]
        C = (Xc.T * Q[:, k]) @ Xc / weights[k] + REG_COVAR * np.eye(d)
        sign, logdet = np.linalg.slogdet(C)
        inv = np.linalg.inv(C)
        diff = X - means[k]
        maha = np.einsum("ij,jk,ik->i", diff, inv, diff)
        logN[:, k] = -0.5 * (d * np.log(2 * np.pi) + logdet + maha)
        covs.append(C)
    log_pi = np.log(np.clip(pi, 1e-12, None))
    return {"log_pi": log_pi, "means": means, "covs": np.stack(covs, 0)}, logN


def log_prob_with_params(X, params):
    d = X.shape[1]
    means = params["means"]
    covs = params["covs"]
    logN = np.zeros((len(X), 2), dtype=float)
    for k in range(2):
        diff = X - means[k]
        inv = np.linalg.inv(covs[k])
        sign, logdet = np.linalg.slogdet(covs[k])
        maha = np.einsum("ij,jk,ik->i", diff, inv, diff)
        logN[:, k] = -0.5 * (d * np.log(2 * np.pi) + logdet + maha)
    return logN + params["log_pi"][None, :]


def fit_em(X, Q_init, max_iter=100, tol=1e-7):
    Q = Q_init.copy()
    for _ in range(max_iter):
        params, logN = m_step(X, Q)
        logits = logN + params["log_pi"][None, :]
        Q_new = softmax_np(logits)
        if np.max(np.abs(Q_new - Q)) < tol:
            Q = Q_new
            break
        Q = Q_new
    params, _ = m_step(X, Q)
    return params, Q


def _torch_objective_loss(logits, X_t, log_pi_t, logN_t, beta):
    q = torch.softmax(logits, dim=1)
    n, d = X_t.shape
    logq = torch.log(q + 1e-300)
    lfit = (q * (-log_pi_t[None, :] - logN_t + TAU * logq)).sum() / n
    masses = q.sum(dim=0)
    M = (X_t.T @ X_t) / n
    r_parent = rate_torch(M, d)
    r_child = 0.0
    for k in range(2):
        Mk = (X_t.T * q[:, k]) @ X_t / masses[k]
        r_child = r_child + (masses[k] / n) * rate_torch(Mk, d)
    delta = r_parent - r_child
    p = masses / n
    pen = (torch.relu(P_MIN - p) ** 2).sum()
    loss = lfit - beta * delta + LAMBDA_MASS * pen
    return loss, delta, pen


def fit_hybrid(X, beta, Q_init):
    Q = Q_init.copy()
    X_t = torch.tensor(X, dtype=torch.float64)
    if beta == 0.0:
        params, Q = fit_em(X, Q, max_iter=100)
        return params, Q
    for _ in range(OUTER):
        params, logN = m_step(X, Q)
        log_pi_t = torch.tensor(params["log_pi"], dtype=torch.float64)
        logN_t = torch.tensor(logN, dtype=torch.float64)
        logits_init = np.log(np.clip(Q, 1e-8, 1.0))
        logits = torch.tensor(logits_init, dtype=torch.float64, requires_grad=True)
        opt = torch.optim.Adam([logits], lr=LR)
        for _ in range(INNER):
            opt.zero_grad()
            loss, _, _ = _torch_objective_loss(logits, X_t, log_pi_t, logN_t, beta)
            loss.backward()
            opt.step()
        with torch.no_grad():
            Q = torch.softmax(logits, dim=1).numpy()
    params, _ = m_step(X, Q)
    return params, Q


def objective_and_metrics(X, Q, coarse, params, beta):
    log_prob = log_prob_with_params(X, params)
    q = Q
    n = len(X)
    logq = np.log(np.clip(q, 1e-300, 1.0))
    lfit = float(
        np.sum(q * (-log_prob + TAU * logq)) / n
    )
    delta = float(weighted_split_gain(X, q, EPS)["delta"])
    masses = q.mean(axis=0)
    pen = float(np.sum(np.clip(P_MIN - masses, 0.0, None) ** 2))
    obj = lfit - beta * delta + LAMBDA_MASS * pen
    pred = q.argmax(axis=1)
    ent = float(-np.mean(np.sum(np.where(q > 0, q * np.log(q + 1e-300), 0.0), axis=1)))
    return {
        "objective": obj,
        "lfit": lfit,
        "delta": delta,
        "mass_min": float(masses.min()),
        "entropy": ent,
        "ari": float(adjusted_rand_score(coarse, pred)),
        "nmi": float(normalized_mutual_info_score(coarse, pred)),
    }


def split_four_way(coarse, fine, seed):
    idx = np.arange(len(fine))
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
        ds = make_shared_subspace_dataset(noise=0.1, n_per_class=500, d=6, seed=seed)
        X, coarse, fine = ds["X"], ds["coarse"], ds["fine"]
        tr, vs, ve, te = split_four_way(coarse, fine, seed)
        X_tr, X_vs, X_ve, X_te = X[tr], X[vs], X[ve], X[te]
        c_vs, c_ve, c_te = coarse[vs], coarse[ve], coarse[te]

        # GMM baseline
        gmm = GaussianMixture(
            n_components=2, covariance_type="full", random_state=0,
            reg_covar=1e-6, n_init=5,
        ).fit(X_tr)
        q_gmm_tr = gmm.predict_proba(X_tr)
        Q_gmm_init = q_gmm_tr

        rng = np.random.default_rng(seed)
        init_map = {
            "random0": softmax_np(rng.normal(scale=1.0, size=(len(X_tr), 2))),
            "random1": softmax_np(rng.normal(scale=1.0, size=(len(X_tr), 2))),
            "gmm_init": Q_gmm_init,
        }

        seed_results = {"seed": seed, "betas": {}}
        # Explicit GaussianMixture baseline using posterior for evaluation
        gmm_params = {}
        gmm_res = {}
        q_vs_g = gmm.predict_proba(X_vs)
        q_ve_g = gmm.predict_proba(X_ve)
        q_te_g = gmm.predict_proba(X_te)
        # Build a params-like dict for objective evaluation using sklearn params
        means_g = gmm.means_
        covs_g = gmm.covariances_
        log_pi_g = np.log(np.clip(gmm.weights_, 1e-12, None))
        params_g = {"log_pi": log_pi_g, "means": means_g, "covs": covs_g}
        seed_results["gmm_baseline"] = {
            "val_select": objective_and_metrics(X_vs, q_vs_g, c_vs, params_g, 0.0),
            "val_evaluate": objective_and_metrics(X_ve, q_ve_g, c_ve, params_g, 0.0),
            "test": objective_and_metrics(X_te, q_te_g, c_te, params_g, 0.0),
        }

        for beta in BETAS:
            runs = []
            for init_name, Q_init in init_map.items():
                params, Q_train = fit_hybrid(X_tr, beta, Q_init)
                q_vs = softmax_np(log_prob_with_params(X_vs, params))
                q_ve = softmax_np(log_prob_with_params(X_ve, params))
                q_te = softmax_np(log_prob_with_params(X_te, params))
                res = {
                    "init": init_name,
                    "train": objective_and_metrics(X_tr, Q_train, coarse[tr], params, beta),
                    "val_select": objective_and_metrics(X_vs, q_vs, c_vs, params, beta),
                    "val_evaluate": objective_and_metrics(X_ve, q_ve, c_ve, params, beta),
                    "test": objective_and_metrics(X_te, q_te, c_te, params, beta),
                }
                runs.append(res)
            best = int(np.argmin([r["val_select"]["objective"] for r in runs]))
            selected = runs[best]
            seed_results["betas"][str(beta)] = {
                "runs": runs,
                "selected_init": selected["init"],
                "selected": {
                    "val_select": selected["val_select"],
                    "val_evaluate": selected["val_evaluate"],
                    "test": selected["test"],
                },
                "all_init_test_ari_mean": float(np.mean([r["test"]["ari"] for r in runs])),
                "all_init_test_ari_std": float(
                    np.std([r["test"]["ari"] for r in runs], ddof=1)
                ),
                "all_init_val_select_obj_min": float(
                    np.min([r["val_select"]["objective"] for r in runs])
                ),
            }
        seed_results["runtime_s"] = time.time() - t0
        per_seed.append(seed_results)
        print(
            f"seed={seed}: "
            + " | ".join(
                f"beta={b}: test ARI={seed_results['betas'][str(b)]['selected']['test']['ari']:.3f}, "
                f"val_obj={seed_results['betas'][str(b)]['selected']['val_select']['objective']:.3f}"
                for b in BETAS
            )
            + f" | GMM test ARI={seed_results['gmm_baseline']['test']['ari']:.3f}",
            flush=True,
        )

    summary = {}
    for name in [f"hybrid_beta_{b}" for b in BETAS] + ["gmm_baseline"]:
        summary[name] = {}
        for split in ("val_select", "val_evaluate", "test"):
            summary[name][split] = {}
            for field in ("objective", "lfit", "delta", "ari", "nmi", "mass_min", "entropy"):
                vals = []
                for r in per_seed:
                    if name == "gmm_baseline":
                        vals.append(r["gmm_baseline"][split][field])
                    else:
                        beta = float(name.replace("hybrid_beta_", ""))
                        vals.append(r["betas"][str(beta)]["selected"][split][field])
                summary[name][split][field] = {
                    "mean": float(np.mean(vals)),
                    "std": float(np.std(vals, ddof=1)),
                }

    out = {
        "config": {
            "data": "identifiable shared-subspace 6-D, noise=0.1",
            "seeds": DATA_SEEDS,
            "betas": BETAS,
            "inits": ["random0", "random1", "gmm_init"],
            "tau": TAU,
            "p_min": P_MIN,
            "lambda_mass": LAMBDA_MASS,
            "outer": OUTER,
            "inner": INNER,
            "lr": LR,
            "selection": "minimum val_select objective; labels never used",
            "splits": "60% train / 10% val_select / 10% val_evaluate / 20% test",
        },
        "summary": summary,
        "per_seed": per_seed,
    }
    (out_dir / "hybrid_root_model.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8"
    )

    lines = [
        "# Paper 2 hybrid root model (GMM likelihood + beta * DeltaR)",
        "",
        "Selection by val_select objective only; test ARI/NMI diagnostic.",
        "",
        "| Method | Test ARI mean±std | Test NMI mean±std | Val_select objective | Val_evaluate objective | Val_evaluate ΔR |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name in ["gmm_baseline"] + [f"hybrid_beta_{b}" for b in BETAS]:
        s = summary[name]
        lines.append(
            f"| {name} | {s['test']['ari']['mean']:.4f}±{s['test']['ari']['std']:.4f} | "
            f"{s['test']['nmi']['mean']:.4f}±{s['test']['nmi']['std']:.4f} | "
            f"{s['val_select']['objective']['mean']:.4f} | "
            f"{s['val_evaluate']['objective']['mean']:.4f} | "
            f"{s['val_evaluate']['delta']['mean']:.4f} |"
        )
    (out_dir / "hybrid_root_model.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    print("\n".join(lines))


if __name__ == "__main__":
    main()
