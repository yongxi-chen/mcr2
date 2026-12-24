"""Paper-1 high-dimensional / small-sample go/no-go experiment (d=64).

Four Gaussian groups in R^64 with low effective signal rank (2): dims 0-1 carry
the signal variance; the other 62 dims are isotropic noise. The state swaps a
correlation/independence covariance between A1 and A2 (spectral task corr).

Compared within-window group-level summaries (true group labels = oracle
diagnostic; group proportions are fixed at 1/4 in the generating model):
  - sample : uncentered second-moment coding rate (compact summary)
  - lw     : Ledoit-Wolf shrinkage covariance + mean energy
  - oas    : OAS shrinkage covariance + mean energy
  - lowrank: rank-2 PCA-denoised covariance + median noise floor + mean energy

Reports classification Accuracy/F1, RMSE/bias of p_k, R_k, p_k R_k vs exact
generator values, storage, runtime per window, and paired differences across
seeds (95% CI).
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from sklearn.covariance import LedoitWolf, OAS
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler

from paper1.make_windows import make_splits

D = 64
EPS = 1.0
SIGNAL_VAR = 2.0
NOISE_VAR = 0.1
RHO = 0.6
MEAN_SCALE = 1.4
SIZES = (20, 50, 100)
SEEDS = [300, 301, 302, 303, 304]
N_WINDOWS = 600
ESTIMATORS = ("sample", "lw", "oas", "lowrank")


def _means(d):
    means = np.zeros((4, d), dtype=float)
    means[0, 0] = -3.0 * MEAN_SCALE
    means[1, :2] = [-1.5 * MEAN_SCALE, 0.5 * MEAN_SCALE]
    means[2, 0] = 1.5 * MEAN_SCALE
    means[3, :2] = [3.0 * MEAN_SCALE, -0.5 * MEAN_SCALE]
    return means


def _covs(d, state):
    var = np.full(d, NOISE_VAR, dtype=float)
    var[0] = SIGNAL_VAR
    var[1] = SIGNAL_VAR
    ind = np.diag(var)
    corr = ind.copy()
    corr[0, 1] = RHO * SIGNAL_VAR
    corr[1, 0] = RHO * SIGNAL_VAR
    return [corr, ind, ind, ind] if state == 0 else [ind, corr, ind, ind]


def _theory(d):
    means = _means(d)
    probs = np.full(4, 0.25)
    R = {}
    for state in (0, 1):
        covs = _covs(d, state)
        rates = []
        for k in range(4):
            M = covs[k] + np.outer(means[k], means[k])
            sign, logdet = np.linalg.slogdet(
                np.eye(d) + (d / EPS**2) * M
            )
            assert sign > 0
            rates.append(float(0.5 * logdet))
        R[state] = rates
    return probs, R


def make_highdim_windows(n_windows=600, window_len=100, d=D, seed=300):
    rng = np.random.default_rng(seed)
    means = _means(d)
    probs = np.full(4, 0.25)
    y = np.repeat([0, 1], n_windows // 2)
    rng.shuffle(y)
    X = np.empty((n_windows, window_len, d), dtype=float)
    comp = np.empty((n_windows, window_len), dtype=int)
    for b in range(n_windows):
        covs = _covs(d, int(y[b]))
        c = rng.choice(4, size=window_len, p=probs)
        comp[b] = c
        for k in range(4):
            mask = c == k
            if mask.any():
                X[b, mask] = rng.multivariate_normal(
                    means[k], covs[k], size=int(mask.sum())
                )
    return X, y.astype(int), comp


def _rate_from_M(M, d):
    sign, logdet = np.linalg.slogdet(np.eye(d) + (d / EPS**2) * M)
    if sign <= 0:
        return np.nan
    return float(0.5 * logdet)


def _lowrank_cov(Xc, rank=2):
    """PPCA-style rank-r covariance + isotropic residual variance.

    When m < d, the sample covariance has only m-1 nonzero eigenvalues; the
    isotropic residual variance is therefore estimated from the remaining
    total variance: (trace - sum_top_r) / (d - r).
    """
    m, d = Xc.shape
    if m < 2:
        return None
    _, s, vt = np.linalg.svd(Xc, full_matrices=False)
    eig = (s ** 2) / (m - 1)
    r = min(rank, len(eig))
    v = vt[:r].T
    top = eig[:r]
    total = float(eig.sum())
    noise = max((total - float(top.sum())) / (d - r), 1e-8)
    C = (v * top) @ v.T + noise * (np.eye(d) - v @ v.T)
    return C


def estimator_rates(X_window, comp, d=D):
    n = len(X_window)
    counts = np.bincount(comp, minlength=4).astype(float)
    p = counts / n
    rates = {e: np.zeros(4, dtype=float) for e in ESTIMATORS}
    timings = {e: 0.0 for e in ESTIMATORS}
    fallback = {e: 0 for e in ESTIMATORS}

    for k in range(4):
        Xk = X_window[comp == k]
        m = len(Xk)
        if m == 0:
            continue
        # sample uncentered second moment
        t0 = time.perf_counter()
        M = (Xk.T @ Xk) / m
        rates["sample"][k] = _rate_from_M(M, d)
        timings["sample"] += time.perf_counter() - t0

        if m >= 2:
            mu = Xk.mean(axis=0)
            mu_outer = np.outer(mu, mu)
            Xc = Xk - mu

            t0 = time.perf_counter()
            lw = LedoitWolf().fit(Xk)
            rates["lw"][k] = _rate_from_M(lw.covariance_ + mu_outer, d)
            timings["lw"] += time.perf_counter() - t0

            t0 = time.perf_counter()
            oas = OAS().fit(Xk)
            rates["oas"][k] = _rate_from_M(oas.covariance_ + mu_outer, d)
            timings["oas"] += time.perf_counter() - t0

            t0 = time.perf_counter()
            C_lr = _lowrank_cov(Xc, rank=2)
            rates["lowrank"][k] = _rate_from_M(C_lr + mu_outer, d)
            timings["lowrank"] += time.perf_counter() - t0
        else:
            for e in ("lw", "oas", "lowrank"):
                rates[e][k] = rates["sample"][k]
                fallback[e] += 1

    h = float(-(p[p > 0] * np.log(p[p > 0])).sum())
    features = {}
    for e in ESTIMATORS:
        pr = p * rates[e]
        features[e] = np.concatenate([p, pr, [h]])
    return p, rates, features, timings, fallback


def line_features(F, y, tr, va, te):
    scaler = StandardScaler().fit(F[tr])
    clf = LogisticRegression(max_iter=2000, random_state=0).fit(
        scaler.transform(F[tr]), y[tr]
    )
    pred = clf.predict(scaler.transform(F[te]))
    return {
        "test_acc": float(accuracy_score(y[te], pred)),
        "test_f1": float(f1_score(y[te], pred, average="macro")),
    }


def main():
    root = Path(__file__).resolve().parents[1]
    out_dir = root / "results" / "paper1"
    out_dir.mkdir(parents=True, exist_ok=True)
    p_true, R_true = _theory(D)

    per_run = {}
    for seed in SEEDS:
        X, y, comp = make_highdim_windows(
            n_windows=N_WINDOWS, window_len=max(SIZES), d=D, seed=seed
        )
        # Nested per-window permutation.
        rng = np.random.default_rng(seed + 20000)
        Xp = np.empty_like(X)
        cp = np.empty_like(comp)
        for b in range(N_WINDOWS):
            perm = rng.permutation(max(SIZES))
            Xp[b] = X[b, perm]
            cp[b] = comp[b, perm]
        tr, va, te = make_splits(N_WINDOWS, y, seed=seed % 100)
        per_run[str(seed)] = {}
        for n in SIZES:
            Xn, cn = Xp[:, :n], cp[:, :n]
            feats = {e: np.zeros((N_WINDOWS, 9), dtype=float) for e in ESTIMATORS}
            R_est = {e: np.zeros((N_WINDOWS, 4), dtype=float) for e in ESTIMATORS}
            timings = {e: 0.0 for e in ESTIMATORS}
            fallback = {e: 0 for e in ESTIMATORS}
            p_est = np.zeros((N_WINDOWS, 4), dtype=float)
            for b in range(N_WINDOWS):
                p_b, rates_b, feat_b, t_b, fb_b = estimator_rates(Xn[b], cn[b], D)
                p_est[b] = p_b
                for e in ESTIMATORS:
                    feats[e][b] = feat_b[e]
                    R_est[e][b] = rates_b[e]
                    timings[e] += t_b[e]
                    fallback[e] += fb_b[e]

            res = {"n": n, "classification": {}, "estimation": {},
                   "timing_ms_per_window": {}, "fallback_rates": fallback}
            for e in ESTIMATORS:
                res["classification"][e] = line_features(feats[e], y, tr, va, te)
                res["timing_ms_per_window"][e] = 1000.0 * timings[e] / N_WINDOWS

            # Estimation errors on test windows (against generator truth).
            p_err_sq, p_bias = [], []
            for k in range(4):
                p_err_sq.extend(((p_est[te, k] - p_true[k]) ** 2).tolist())
                p_bias.extend((p_est[te, k] - p_true[k]).tolist())
            p_rmse = float(np.sqrt(np.mean(p_err_sq)))
            p_bias_m = float(np.mean(p_bias))
            for e in ESTIMATORS:
                sq_R, sq_pR, bias_R, bias_pR = [], [], [], []
                for b in te:
                    state = int(y[b])
                    Rt = np.asarray(R_true[state])
                    for k in range(4):
                        rh = R_est[e][b, k]
                        sq_R.append((rh - Rt[k]) ** 2)
                        bias_R.append(rh - Rt[k])
                        pR_h = p_est[b, k] * rh
                        pR_t = p_true[k] * Rt[k]
                        sq_pR.append((pR_h - pR_t) ** 2)
                        bias_pR.append(pR_h - pR_t)
                res["estimation"][e] = {
                    "p_rmse": p_rmse,
                    "p_bias": p_bias_m,
                    "R_rmse": float(np.sqrt(np.mean(sq_R))),
                    "R_bias": float(np.mean(bias_R)),
                    "pR_rmse": float(np.sqrt(np.mean(sq_pR))),
                    "pR_bias": float(np.mean(bias_pR)),
                }
            res["storage"] = {
                "compact_summary_floats": 9,
                "full_group_cov_floats": 4 * D * (D + 1) // 2,
                "lowrank_group_rep_floats": 4 * (D + 2 * 2 * D + 2),
                "note": (
                    "All four feature vectors have 9 scalars; full/group covariance "
                    "storage counts the matrix needed before forming the scalar summary."
                ),
            }
            per_run[str(seed)][str(n)] = res
            print(
                f"seed={seed} n={n}: "
                + " ".join(
                    f"{e}={res['classification'][e]['test_acc']:.3f}"
                    for e in ESTIMATORS
                )
                + f" | R_rmse sample={res['estimation']['sample']['R_rmse']:.3f} "
                f"lw={res['estimation']['lw']['R_rmse']:.3f} "
                f"lowrank={res['estimation']['lowrank']['R_rmse']:.3f}",
                flush=True,
            )

    # Aggregate across seeds and paired differences.
    summary = {}
    for n in SIZES:
        nn = str(n)
        entry = {"classification_mean": {}, "classification_std": {},
                 "estimation_mean": {}, "estimation_std": {},
                 "timing_ms_mean": {}}
        for e in ESTIMATORS:
            accs = [per_run[str(s)][nn]["classification"][e]["test_acc"] for s in SEEDS]
            f1s = [per_run[str(s)][nn]["classification"][e]["test_f1"] for s in SEEDS]
            entry["classification_mean"][e] = {
                "acc": float(np.mean(accs)), "f1": float(np.mean(f1s))
            }
            entry["classification_std"][e] = {
                "acc": float(np.std(accs, ddof=1)),
                "f1": float(np.std(f1s, ddof=1)),
            }
            entry["estimation_mean"][e] = {}
            entry["estimation_std"][e] = {}
            for key in ("p_rmse", "R_rmse", "pR_rmse", "R_bias"):
                vals = [per_run[str(s)][nn]["estimation"][e][key] for s in SEEDS]
                entry["estimation_mean"][e][key] = float(np.mean(vals))
                entry["estimation_std"][e][key] = float(np.std(vals, ddof=1))
            entry["timing_ms_mean"][e] = float(np.mean(
                [per_run[str(s)][nn]["timing_ms_per_window"][e] for s in SEEDS]
            ))
        summary[nn] = entry

    paired = {}
    for n in SIZES:
        nn = str(n)
        for other in ("lw", "oas", "lowrank"):
            diff_acc = np.array([
                per_run[str(s)][nn]["classification"]["sample"]["test_acc"]
                - per_run[str(s)][nn]["classification"][other]["test_acc"]
                for s in SEEDS
            ])
            sd = diff_acc.std(ddof=1)
            paired[f"n{n}_sample_minus_{other}_acc"] = {
                "mean": float(diff_acc.mean()),
                "std": float(sd),
                "ci95_low": float(diff_acc.mean() - 1.96 * sd / np.sqrt(len(diff_acc))),
                "ci95_high": float(diff_acc.mean() + 1.96 * sd / np.sqrt(len(diff_acc))),
            }
    out = {
        "config": {
            "d": D, "signal_var": SIGNAL_VAR, "noise_var": NOISE_VAR,
            "rho": RHO, "epsilon": EPS, "sizes": list(SIZES),
            "seeds": SEEDS, "n_windows": N_WINDOWS,
            "group_labels": "true generating groups (oracle diagnostic)",
            "task": "corr spectral swap between A1 and A2",
        },
        "summary": summary,
        "paired_differences": paired,
        "per_seed": per_run,
    }
    (out_dir / "high_dim_go_no_go.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8"
    )

    lines = [
        "# Paper 1 high-dimensional go/no-go (d=64, low-rank signal, 5 seeds)",
        "",
        "Task: spectral correlation swap; group labels = oracle diagnostic. "
        "Features: [p, p_k R_k, H] (9 scalars) for each covariance estimator.",
        "",
        "| n | Estimator | Test ACC mean±std | Test F1 mean±std | R_rmse | pR_rmse | ms/window |",
        "|---:|---|---:|---:|---:|---:|---:|",
    ]
    for n in SIZES:
        s = summary[str(n)]
        for e in ESTIMATORS:
            cm = s["classification_mean"][e]
            cs = s["classification_std"][e]
            em = s["estimation_mean"][e]
            lines.append(
                f"| {n} | {e} | {cm['acc']:.3f}±{cs['acc']:.3f} | "
                f"{cm['f1']:.3f}±{cs['f1']:.3f} | {em['R_rmse']:.4f} | "
                f"{em['pR_rmse']:.4f} | {s['timing_ms_mean'][e]:.3f} |"
            )
    lines += [
        "",
        "Storage per window: compact scalar summary 9 floats (36 bytes); "
        "full group covariance matrices 8320 floats (~33.3 KB); "
        "low-rank group representation ~780 floats (~3.1 KB).",
        "",
        "Paired accuracy differences (sample minus other estimator):",
    ]
    for key, val in paired.items():
        lines.append(
            f"- {key}: mean={val['mean']:.4f}, 95%CI=[{val['ci95_low']:.4f}, "
            f"{val['ci95_high']:.4f}]"
        )
    (out_dir / "high_dim_go_no_go.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    print("\n".join(lines))


if __name__ == "__main__":
    main()
