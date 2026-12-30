"""Paper 1, round 3 -- is it the *coding rate*, or just *a second-moment estimator*?

Rounds 1-2 showed that adding the within-configuration coding rate to the configuration
probabilities improves state discrimination, and that the centered rate beats the
uncentered one.  Two confounds remain:

1. **Estimator confound.** ``R`` is a scalar summary of the centered scatter spectrum of a
   configuration.  A full covariance has many more parameters, so the comparison is not at
   matched information.  This round compares functionals of the *same* centered spectrum:
   the rate, the unregularised log-volume, the trace, the effective dimension, and the raw
   / log spectrum at matched dimension.

2. **Mechanism confound.** In rounds 1-2 the two states differed in intrinsic dimension,
   which is exactly what the rate measures.  This round adds two controlled variants where
   the states differ in *orientation* (the spectrum is identical in distribution -- a
   negative control on which the rate must *not* help) or in *scale* (the spectrum differs
   strongly).

All rates here are the **centered** MCR^2 coding rate; the uncentered convention was
established in rounds 1-2 and is not re-mixed.

Outputs under `research/paper1/results/round03/`.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common.data import switching_system_variant                     # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


# --------------------------------------------------------------------------------------
# per-configuration spectrum summaries (all from the same centered scatter)
# --------------------------------------------------------------------------------------
def config_spectra(X, post, K, eps):
    """Centered scatter eigenvalues of every configuration of every segment.

    Returns:
        evals (array (n_seg, K, d)): eigenvalues of the responsibility-weighted centered
            scatter, in descending order.
    """
    n_seg, seg_len, d = X.shape
    out = np.zeros((n_seg, K, d))
    for i in range(n_seg):
        for k in range(K):
            w = post[i, :, k]
            if w.sum() < 1e-6:
                continue
            mu = (w[:, None] * X[i]).sum(0) / w.sum()
            Xc = X[i] - mu
            scatter = (Xc * w[:, None]).T @ Xc / max(w.sum(), 1e-9)
            ev = np.linalg.eigvalsh(scatter)[::-1]
            out[i, k] = np.maximum(ev, 0.0)
    return out


def build_representations(evals, p, eps, d):
    """Functionals of the same centered spectrum, plus the probability baseline."""
    c = d / eps                                     # the MCR^2 scaling p/(m*eps) -> d/eps
    rep = {}
    rep['p'] = p
    rep['rate'] = 0.5 * np.log1p(c * evals).sum(axis=2)                  # (n, K)
    rep['logdet'] = np.log(np.maximum(evals, 1e-12) + 1e-3).sum(axis=2)  # (n, K)
    rep['trace'] = evals.sum(axis=2)                                     # (n, K)
    # effective dimension: exp of the entropy of the normalised spectrum
    lam = evals / np.maximum(evals.sum(axis=2, keepdims=True), 1e-12)
    H = -(lam * np.log(np.maximum(lam, 1e-12))).sum(axis=2)
    rep['neff'] = np.exp(H)                                              # (n, K)
    rep['logspec'] = np.log1p(c * evals).reshape(evals.shape[0], -1)     # (n, K*d)
    rep['spec'] = evals.reshape(evals.shape[0], -1)                      # (n, K*d)
    rep['top2'] = evals[:, :, :2].reshape(evals.shape[0], -1)            # (n, 2K)
    rep['p_plus_rate'] = np.concatenate([p, rep['rate']], axis=1)
    rep['p_plus_logspec'] = np.concatenate([p, rep['logspec']], axis=1)
    rep['p_plus_spec'] = np.concatenate([p, rep['spec']], axis=1)
    return rep


def probe(rep, y, seed):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    out = {}
    for name, X in rep.items():
        clf = make_pipeline(StandardScaler(),
                            LogisticRegression(max_iter=5000, random_state=seed))
        pred = cross_val_predict(clf, X, y, cv=cv)
        out[name] = dict(acc=float(np.mean(pred == y)), dim=int(X.shape[1]))
    return out


def run_condition(variant, seg_len, noise, r_low, r_high, scale, seed, eps, n_modes):
    kw = dict(dim=6, n_modes=n_modes, variant=variant, r_low=r_low, r_high=r_high,
              scale=scale, noise=noise)
    Xp, _, _, _ = switching_system_variant(n_segments=160, seg_len=256, seed=seed, **kw)
    g = GaussianMixture(n_components=n_modes, covariance_type='full', reg_covar=1e-4,
                        random_state=seed, max_iter=300).fit(Xp.reshape(-1, 6))
    X, y, y_mode, _ = switching_system_variant(n_segments=320, seg_len=seg_len,
                                               seed=seed + 1000 + seg_len, **kw)
    post = g.predict_proba(X.reshape(-1, 6)).reshape(len(X), seg_len, n_modes)
    p = post.mean(axis=1)
    evals = config_spectra(X, post, n_modes, eps)
    rep = build_representations(evals, p, eps, 6)
    res = probe(rep, y, seed)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--eps', type=float, default=0.5)
    ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    ap.add_argument('--variants', nargs='+', default=['dim', 'orientation', 'scale'])
    ap.add_argument('--seg_lens', type=int, nargs='+', default=[16, 32, 64, 128])
    ap.add_argument('--noise', type=float, default=0.1)
    ap.add_argument('--n_modes', type=int, default=5)
    ap.add_argument('--out', default=os.path.join(HERE, 'results', 'round03'))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    order = ['p', 'trace', 'neff', 'logdet', 'rate', 'top2', 'spec', 'logspec',
             'p_plus_rate', 'p_plus_spec', 'p_plus_logspec']
    rows = []
    for variant in args.variants:
        for seg_len in args.seg_lens:
            for seed in args.seeds:
                res = run_condition(variant, seg_len, args.noise, 1, 3, 3.0, seed,
                                    args.eps, args.n_modes)
                for m, r in res.items():
                    rows.append(dict(variant=variant, seg_len=seg_len, seed=seed,
                                     representation=m, **r))
                print('{:12s} seg {:4d} seed {} | {}'.format(
                    variant, seg_len, seed,
                    {m: round(res[m]['acc'], 3) for m in order}), flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(args.out, 'sweep.csv'), index=False)
    agg = (df.groupby(['variant', 'seg_len', 'representation'])
             .agg(acc=('acc', 'mean'), acc_std=('acc', 'std'), dim=('dim', 'mean'))
             .reset_index())
    agg.to_csv(os.path.join(args.out, 'sweep_mean.csv'), index=False)

    fig, axes = plt.subplots(1, len(args.variants), figsize=(5.2 * len(args.variants), 4.6),
                             dpi=180, squeeze=False)
    colors = {'p': '#7f7f7f', 'trace': '#bcbd22', 'neff': '#17becf', 'logdet': '#ff7f0e',
              'rate': '#d62728', 'top2': '#8c564b', 'spec': '#9467bd',
              'logspec': '#1f77b4', 'p_plus_rate': '#2ca02c',
              'p_plus_spec': '#e377c2', 'p_plus_logspec': '#7f7f7f'}
    for ax, variant in zip(axes[0], args.variants):
        sub = agg[agg.variant == variant]
        for m in order:
            s = sub[sub.representation == m].sort_values('seg_len')
            if len(s) == 0:
                continue
            ax.errorbar(s['seg_len'], s['acc'], yerr=s['acc_std'], marker='o', ms=4,
                        capsize=2, lw=1.4, color=colors.get(m), label=m)
        ax.set_xscale('log', base=2)
        ax.set_xlabel('segment length')
        ax.set_ylabel('state accuracy (5-fold CV)')
        ax.set_title('variant: {}'.format(variant))
        ax.grid(alpha=0.3)
        ax.legend(fontsize=6, ncol=2)
    fig.suptitle('paper 1 / round 3: functionals of the same centered configuration '
                 'spectrum', fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, 'fig_estimator.png'))
    plt.close(fig)

    with open(os.path.join(args.out, 'meta.json'), 'w') as f:
        json.dump(dict(args=vars(args)), f, indent=2)

    print('\n=== mean accuracy (3 seeds) ===')
    piv = agg.pivot_table(index=['variant', 'seg_len'], columns='representation',
                          values='acc')
    print(piv[order].to_string(float_format=lambda v: f'{v:.3f}'))
    print('\nwrote results to', args.out)


if __name__ == '__main__':
    main()
