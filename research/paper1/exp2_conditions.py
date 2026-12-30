"""Paper 1, round 2 -- hard-condition sweep for the continuous-zentropy state
representation: when does the within-configuration coding rate add information beyond
the configuration probabilities?

Conditions swept (one at a time):
    noise        : 0.05 / 0.1 / 0.3 / 0.6   (observation noise inside a configuration)
    dim_gap      : intrinsic dimension of the "high-rate" state: 2 / 3 / 4 / 6
                   (state 0 has r=1; states 0 and 1 share configuration probabilities)
    seg_len      : 16 / 32 / 64 / 128       (finite-sample regime)
    n_modes      : 3 / 5 / 8                (number of estimated configurations)

Primary metric: the *pairwise* accuracy of states 0 vs 1 (identical configuration
probabilities, different intrinsic dimension) -- this is where the probability-only
representation is blind by construction and the coding-rate representation has to earn
its keep.  Secondary: 4-class accuracy and macro-F1.

Representations compared (same estimated configurations, same probe):
    p            configuration probabilities only            (baseline)
    R            within-configuration coding rates only      (rate-only)
    p+R          the zentropy decomposition                  (full model)
    p+R_centered same with centered rates                    (different model version)
    cov          full covariance                             (strong external baseline)

Outputs under `research/paper1/results/round02/`.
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
from sklearn.metrics import f1_score
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common.data import switching_system                            # noqa: E402
from exp1_state_representation import (oracle_representations,      # noqa: E402
                                       segment_representations)

HERE = os.path.dirname(os.path.abspath(__file__))

REPR_ORDER = ['p', 'R', 'p_plus_R', 'p_plus_R_centered', 'cov']


def probe_all(reprs, y, seed):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    sel = np.isin(y, [0, 1])
    yb = (y[sel] == 1).astype(int)
    out = {}
    for name in REPR_ORDER:
        X = reprs[name]
        clf = make_pipeline(StandardScaler(),
                            LogisticRegression(max_iter=5000, random_state=seed))
        pred4 = cross_val_predict(clf, X, y, cv=cv)
        pred2 = cross_val_predict(clf, X[sel], yb, cv=cv)
        out[name] = dict(acc4=float(np.mean(pred4 == y)),
                         f14=float(f1_score(y, pred4, average='macro')),
                         acc01=float(np.mean(pred2 == yb)),
                         dim=int(X.shape[1]))
    return out


def run_condition(seg_len, noise, dim_gap, n_modes, seed, eps):
    kw = dict(dim=6, n_modes=n_modes, intrinsic_dims=(1, dim_gap, 1, 1), noise=noise)
    Xp, _, _, _ = switching_system(n_segments=160, seg_len=256, seed=seed, **kw)
    g = GaussianMixture(n_components=n_modes, covariance_type='full', reg_covar=1e-4,
                        random_state=seed, max_iter=300).fit(Xp.reshape(-1, 6))
    X, y, y_mode, _ = switching_system(n_segments=320, seg_len=seg_len,
                                       seed=seed + 1000 + seg_len, **kw)
    reprs, _, _ = segment_representations(X, g, 6, eps=eps)
    reprs.update(oracle_representations(X, y_mode, eps=eps))
    res = probe_all(reprs, y, seed)
    # oracle diagnostic: true configurations, same probe
    sel = np.isin(y, [0, 1]); yb = (y[sel] == 1).astype(int)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    orc = {}
    for name in ['oracle_p', 'oracle_R', 'oracle_p_plus_R', 'oracle_p_plus_R_centered']:
        Xo = reprs[name]
        clf = make_pipeline(StandardScaler(),
                            LogisticRegression(max_iter=5000, random_state=seed))
        orc[name] = dict(acc4=float(np.mean(cross_val_predict(clf, Xo, y, cv=cv) == y)),
                         acc01=float(np.mean(cross_val_predict(clf, Xo[sel], yb, cv=cv) == yb)),
                         dim=int(Xo.shape[1]))
    return res, orc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--eps', type=float, default=0.5)
    ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    ap.add_argument('--out', default=os.path.join(HERE, 'results', 'round02'))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    base = dict(seg_len=64, noise=0.1, dim_gap=3, n_modes=5)
    sweeps = {'noise': [0.05, 0.1, 0.3, 0.6],
              'dim_gap': [2, 3, 4, 6],
              'seg_len': [16, 32, 64, 128],
              'n_modes': [3, 5, 8]}
    rows, orc_rows = [], []
    for cond, values in sweeps.items():
        for v in values:
            for seed in args.seeds:
                cfg = dict(base); cfg[cond] = v
                res, orc = run_condition(seed=seed, eps=args.eps, **cfg)
                for m, r in res.items():
                    rows.append(dict(condition=cond, value=v, seed=seed, representation=m,
                                     **r))
                for m, r in orc.items():
                    orc_rows.append(dict(condition=cond, value=v, seed=seed,
                                         representation=m, **r))
                print('{:9s} {:>5} seed {} | 0vs1: {}'.format(
                    cond, v, seed, {m: round(r['acc01'], 3) for m, r in res.items()}),
                    flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(args.out, 'sweep.csv'), index=False)
    odf = pd.DataFrame(orc_rows)
    odf.to_csv(os.path.join(args.out, 'sweep_oracle.csv'), index=False)
    agg = (df.groupby(['condition', 'value', 'representation'])
             .agg(acc4=('acc4', 'mean'), f14=('f14', 'mean'), acc01=('acc01', 'mean'),
                  acc01_std=('acc01', 'std'), dim=('dim', 'mean'))
             .reset_index())
    agg.to_csv(os.path.join(args.out, 'sweep_mean.csv'), index=False)

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), dpi=180)
    colors = {'p': '#7f7f7f', 'R': '#d62728', 'p_plus_R': '#1f77b4',
              'p_plus_R_centered': '#2ca02c', 'cov': '#ff7f0e'}
    for ax, cond in zip(axes.ravel(), sweeps):
        sub = agg[agg.condition == cond]
        for m in REPR_ORDER:
            s = sub[sub.representation == m]
            if len(s) == 0:
                continue
            ax.errorbar(s['value'], s['acc01'], yerr=s['acc01_std'], marker='o', ms=5,
                        capsize=3, color=colors[m], label=m)
        ax.set_xscale('log')
        ax.set_xlabel(cond)
        ax.set_ylabel('accuracy, states 0 vs 1')
        ax.set_title('condition: {}'.format(cond))
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    fig.suptitle('paper 1 / round 2: incremental value of the within-configuration rate\n'
                 '(states 0 and 1 have identical configuration probabilities)', fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, 'fig_acc01.png'))
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), dpi=180)
    for ax, cond in zip(axes.ravel(), sweeps):
        sub = agg[agg.condition == cond]
        for m in REPR_ORDER:
            s = sub[sub.representation == m]
            if len(s) == 0:
                continue
            ax.plot(s['value'], s['acc4'], marker='o', ms=5, color=colors[m], label=m)
        ax.set_xscale('log')
        ax.set_xlabel(cond)
        ax.set_ylabel('4-class accuracy')
        ax.set_title('condition: {}'.format(cond))
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    fig.suptitle('paper 1 / round 2: 4-class state accuracy', fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, 'fig_acc4.png'))
    plt.close(fig)

    with open(os.path.join(args.out, 'meta.json'), 'w') as f:
        json.dump(dict(args=vars(args), base=base, sweeps=sweeps), f, indent=2)
    print('\nwrote results to', args.out)


if __name__ == '__main__':
    main()
