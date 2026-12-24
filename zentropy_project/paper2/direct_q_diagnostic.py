"""Direct responsibility-matrix (Q) optimization diagnostic.

Not a deployable model: gives an upper-bound/gate-free check on whether the
encoding-rate objective itself identifies the intended partition on the
identifiable shared-subspace test data.

For each data seed (test split, 400 samples):
  - 10 random softmax-logit initializations optimize -DeltaR + mass penalty
  - 1 oracle-initialized run tests whether optimization moves away from the
    correct coarse partition while changing DeltaR
  - analytical gradient of -DeltaR wrt logits is checked by finite differences
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.model_selection import train_test_split

from paper2.hierarchical_model import weighted_split_gain
from paper2.root_soft_learning import EPS, rate_torch
from shared.generate_data import make_shared_subspace_dataset
from shared.metrics import cluster_accuracy

DATA_SEEDS = [0, 1, 2, 3, 4]
INITS = list(range(10))
STEPS = 500
LR = 0.05
P_MIN = 0.1
LAMBDA_MASS = 10.0
N_PERM = 100


def split_test(X, coarse, fine, seed):
    idx = np.arange(len(X))
    tr, rest = train_test_split(idx, test_size=0.4, random_state=seed, stratify=fine)
    te, val = train_test_split(rest, test_size=0.5, random_state=seed, stratify=fine[rest])
    return te


def objective_parts(X_t, logits):
    q = torch.softmax(logits, dim=1)
    m, d = X_t.shape
    masses = q.sum(dim=0)
    M = (X_t.T @ X_t) / m
    r_parent = rate_torch(M, d)
    r_child = 0.0
    for k in range(2):
        Mk = (X_t.T * q[:, k]) @ X_t / masses[k]
        r_child = r_child + (masses[k] / m) * rate_torch(Mk, d)
    delta = r_parent - r_child
    p = masses / m
    pen = (torch.relu(P_MIN - p) ** 2).sum()
    loss = -delta + LAMBDA_MASS * pen
    return loss, delta, q


def optimize_q(X, init_logits, steps=STEPS, lr=LR, seed=0):
    torch.manual_seed(seed)
    X_t = torch.tensor(X, dtype=torch.float64)
    logits = torch.tensor(init_logits, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.Adam([logits], lr=lr)
    losses = []
    for _ in range(steps):
        opt.zero_grad()
        loss, delta, q = objective_parts(X_t, logits)
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))
    with torch.no_grad():
        loss, delta, q = objective_parts(X_t, logits)
    losses.append(float(loss))
    losses = np.asarray(losses)
    frac_decreasing = float(np.mean(np.diff(losses) <= 1e-12))
    return {
        "q": q.detach().numpy(),
        "delta": float(delta),
        "loss": float(loss),
        "final_logits": logits.detach().numpy(),
        "loss_initial": float(losses[0]),
        "loss_final": float(losses[-1]),
        "frac_steps_nonincreasing": frac_decreasing,
    }


def q_diagnostics(X, q, coarse):
    fit = weighted_split_gain(X, q, EPS)
    pred = q.argmax(axis=1)
    masses = q.mean(axis=0)
    ent = float(-np.mean(np.sum(np.where(q > 0, q * np.log(q + 1e-300), 0.0), axis=1)))
    return {
        "delta": float(fit["delta"]),
        "parent_rate": float(fit["parent_rate"]),
        "child_weighted_rate": float(fit["child_weighted_rate"]),
        "mass_min": float(masses.min()),
        "entropy": ent,
        "test_ari": float(adjusted_rand_score(coarse, pred)),
        "test_nmi": float(normalized_mutual_info_score(coarse, pred)),
        "test_acc": float(cluster_accuracy(coarse, pred)),
    }


def gradient_check(X, logits_init):
    X_t = torch.tensor(X, dtype=torch.float64)
    logits = torch.tensor(logits_init.copy(), dtype=torch.float64, requires_grad=True)
    loss, _, _ = objective_parts(X_t, logits)
    loss.backward()
    grad = logits.grad.detach().numpy().copy()
    # central finite differences on 6 selected entries
    eps = 1e-5
    diffs = []
    rng = np.random.default_rng(0)
    entries = [(int(rng.integers(len(logits_init))),
                int(rng.integers(2))) for _ in range(6)]
    for i, j in entries:
        lp = logits_init.copy(); lp[i, j] += eps
        lm = logits_init.copy(); lm[i, j] -= eps
        fp = float(objective_parts(X_t, torch.tensor(lp, dtype=torch.float64))[0])
        fm = float(objective_parts(X_t, torch.tensor(lm, dtype=torch.float64))[0])
        fd = (fp - fm) / (2 * eps)
        diffs.append(abs(fd - grad[i, j]))
    return {
        "max_abs_diff": float(np.max(diffs)),
        "entries_checked": len(entries),
        "grad_norm": float(np.linalg.norm(grad)),
    }


def main():
    root = Path(__file__).resolve().parents[1]
    out_dir = root / "results" / "paper2"
    out_dir.mkdir(parents=True, exist_ok=True)

    per_seed = []
    for seed in DATA_SEEDS:
        ds = make_shared_subspace_dataset(noise=0.1, n_per_class=500, d=6, seed=seed)
        X, coarse, fine = ds["X"], ds["coarse"], ds["fine"]
        te = split_test(X, coarse, fine, seed)
        X_te, c_te = X[te], coarse[te]
        rng = np.random.default_rng(seed)
        # oracle partition and permutation-calibrated score
        q_oracle = np.zeros((len(X_te), 2), dtype=float)
        q_oracle[np.arange(len(X_te)), c_te] = 1.0
        oracle_diag = q_diagnostics(X_te, q_oracle, c_te)
        perms = [np.random.default_rng(seed * 100 + i).permutation(len(X_te))
                 for i in range(N_PERM)]
        null = np.array([
            weighted_split_gain(X_te, q_oracle[p], EPS)["delta"] for p in perms
        ])
        oracle_q95 = float(np.quantile(null, 0.95))
        oracle_diag["perm_q95"] = oracle_q95
        oracle_diag["score"] = float(oracle_diag["delta"] - oracle_q95)

        # gradient check on first 80 test samples (small for speed)
        init_gc = rng.normal(scale=0.5, size=(80, 2))
        grad_check = gradient_check(X_te[:80], init_gc)

        random_runs = []
        for init_seed in INITS:
            init_logits = rng.normal(scale=1.0, size=(len(X_te), 2))
            res = optimize_q(X_te, init_logits, seed=seed * 100 + init_seed)
            diag = q_diagnostics(X_te, res["q"], c_te)
            random_runs.append({
                "init_seed": init_seed,
                **diag,
                "loss_initial": res["loss_initial"],
                "loss_final": res["loss_final"],
                "frac_steps_nonincreasing": res["frac_steps_nonincreasing"],
            })

        # oracle-initialized run
        oracle_logits = np.where(c_te[:, None] == 0, 2.0, -2.0)
        oracle_logits = np.stack([-2.0 * (c_te * 2 - 1), 2.0 * (c_te * 2 - 1)], axis=1)
        res_oi = optimize_q(X_te, oracle_logits, seed=seed * 100 + 99)
        oracle_init_diag = q_diagnostics(X_te, res_oi["q"], c_te)
        oracle_init_diag.update({
            "loss_initial": res_oi["loss_initial"],
            "loss_final": res_oi["loss_final"],
        })

        deltas = np.array([r["delta"] for r in random_runs])
        aris = np.array([r["test_ari"] for r in random_runs])
        rho, pval = spearmanr(deltas, aris)
        idx_max_delta = int(np.argmax(deltas))
        idx_max_ari = int(np.argmax(aris))
        seed_res = {
            "seed": seed,
            "n_test": int(len(X_te)),
            "oracle": oracle_diag,
            "gradient_check": grad_check,
            "random_runs": random_runs,
            "summary_random": {
                "max_delta": float(deltas.max()),
                "delta_at_max_ari": float(deltas[idx_max_ari]),
                "max_ari": float(aris.max()),
                "ari_at_max_delta": float(aris[idx_max_delta]),
                "mean_ari": float(aris.mean()),
                "std_ari": float(aris.std(ddof=1)),
                "spearman_delta_vs_ari": float(rho),
                "pvalue": float(pval),
                "n_runs_ari_gt_095": int((aris > 0.95).sum()),
                "max_delta_exceeds_oracle": bool(deltas.max() > oracle_diag["delta"]),
            },
            "oracle_initialized_run": oracle_init_diag,
        }
        per_seed.append(seed_res)
        print(
            f"seed={seed}: oracle ΔR={oracle_diag['delta']:.3f} ARI=1 | "
            f"direct Q maxΔR={deltas.max():.3f} (ARI={aris[idx_max_delta]:.3f}), "
            f"maxARI={aris.max():.3f} (ΔR={deltas[idx_max_ari]:.3f}), "
            f"rho={rho:.3f} | oracle-init -> ARI={oracle_init_diag['test_ari']:.3f} "
            f"ΔR={oracle_init_diag['delta']:.3f} | grad_err={grad_check['max_abs_diff']:.2e}",
            flush=True,
        )

    # aggregate summary
    agg = {}
    for key in ("max_delta", "delta_at_max_ari", "max_ari", "ari_at_max_delta",
                "mean_ari", "spearman_delta_vs_ari"):
        vals = [r["summary_random"][key] for r in per_seed]
        agg[key] = {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=1))}
    agg["n_runs_ari_gt_095"] = {
        "total": int(sum(r["summary_random"]["n_runs_ari_gt_095"] for r in per_seed)),
        "out_of": len(DATA_SEEDS) * len(INITS),
    }
    agg["max_delta_exceeds_oracle_count"] = int(
        sum(r["summary_random"]["max_delta_exceeds_oracle"] for r in per_seed)
    )
    agg["gradient_check_max_abs_diff"] = float(
        max(r["gradient_check"]["max_abs_diff"] for r in per_seed)
    )
    agg["oracle_init_ari"] = {
        "mean": float(np.mean([r["oracle_initialized_run"]["test_ari"] for r in per_seed])),
        "std": float(np.std([r["oracle_initialized_run"]["test_ari"] for r in per_seed], ddof=1)),
    }
    agg["oracle_init_delta"] = {
        "mean": float(np.mean([r["oracle_initialized_run"]["delta"] for r in per_seed])),
        "std": float(np.std([r["oracle_initialized_run"]["delta"] for r in per_seed], ddof=1)),
    }

    out = {
        "config": {
            "data": "identifiable shared-subspace 6-D, noise=0.1",
            "seeds": DATA_SEEDS,
            "test_split_n": 400,
            "init_seeds": INITS,
            "steps": STEPS,
            "lr": LR,
            "p_min": P_MIN,
            "lambda_mass": LAMBDA_MASS,
            "epsilon": EPS,
        },
        "aggregate": agg,
        "per_seed": per_seed,
    }
    (out_dir / "direct_q_diagnostic.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8"
    )

    lines = [
        "# Paper 2 direct Q optimization diagnostic (test split, 5 seeds)",
        "",
        "Directly optimizing softmax logits for Q (not deployable); 10 random inits + "
        "oracle-initialized run per seed.",
        "",
        "| Seed | Oracle ΔR | max ΔR (ARI) | max ARI (ΔR) | mean ARI±std | Spearman ΔR–ARI | Oracle-init ARI | Oracle-init ΔR | grad max diff |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in per_seed:
        sr = r["summary_random"]
        oi = r["oracle_initialized_run"]
        lines.append(
            f"| {r['seed']} | {r['oracle']['delta']:.4f} | "
            f"{sr['max_delta']:.4f} ({sr['ari_at_max_delta']:.3f}) | "
            f"{sr['max_ari']:.3f} ({sr['delta_at_max_ari']:.4f}) | "
            f"{sr['mean_ari']:.3f}±{sr['std_ari']:.3f} | "
            f"{sr['spearman_delta_vs_ari']:.3f} | {oi['test_ari']:.3f} | "
            f"{oi['delta']:.4f} | {r['gradient_check']['max_abs_diff']:.2e} |"
        )
    lines += [
        "",
        f"Runs with ARI > 0.95: {agg['n_runs_ari_gt_095']['total']}/{agg['n_runs_ari_gt_095']['out_of']}",
        f"Seeds where max random-init ΔR exceeded oracle ΔR: "
        f"{agg['max_delta_exceeds_oracle_count']}/{len(DATA_SEEDS)}",
        f"Gradient check max abs diff: {agg['gradient_check_max_abs_diff']:.2e}",
        f"Oracle-initialized run final ARI mean: {agg['oracle_init_ari']['mean']:.3f}±"
        f"{agg['oracle_init_ari']['std']:.3f}; final ΔR mean: "
        f"{agg['oracle_init_delta']['mean']:.4f}±{agg['oracle_init_delta']['std']:.4f}",
    ]
    (out_dir / "direct_q_diagnostic.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    print("\n".join(lines))


if __name__ == "__main__":
    main()
