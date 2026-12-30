"""Paper 1, round 5 -- the configuration / coding-rate representation on real sensor data.

Rounds 1-4 used a synthetic regime-switching system.  This round uses MotionSense: 11024 windows
of 128 samples (2.56 s at 50 Hz) from a 3-axis phone accelerometer, labelled with one of six
activities, over 24 subjects.  See `common/motionsense.py`.

The question is the paper's own: can the configuration probabilities *plus* the
within-configuration coding rate give a state representation that is better than the
probabilities alone?  Everything downstream of the features is exp1's code, unchanged --
`segment_representations` builds every candidate representation from a configuration model, and
`probe` runs the same 5-fold linear probe.

Two things are specific to real data and are recorded rather than tuned away:

  * the split is **subject-independent** (16 subjects train, 8 test, no window shared).  A random
    window split would let the probe memorise the subject, which is not the paper's claim.
  * the configuration model is fitted on training observations only, so `p` and the rates are
    out-of-sample for the test windows.

`eps` sets the operating point of the coding rate and is swept; the sweep is reported in full
rather than reduced to its best cell, because on 3-dimensional data the rate is close to linear in
the eigenvalues when `eps` is large and the choice matters.

Outputs under `research/paper1/results/round05/`.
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
from sklearn.mixture import GaussianMixture

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from common.motionsense import load_motionsense, subject_split, ACTIVITIES  # noqa: E402
from paper1.exp1_state_representation import (oracle_representations,          # noqa: E402
                                             probe, segment_representations)

KEY = ['mean', 'var', 'cov', 'cov_shrunk', 'p', 'R', 'R_centered', 'p_plus_R',
       'p_plus_R_centered', 'p_plus_R_soft', 'zentropy', 'zentropy_centered']


def run_condition(n_modes, eps, window, n_train_subjects, seed, reg_covar=1e-4):
    X, y, subject, trial = load_motionsense(window=window)
    tr, te = subject_split(subject, n_train_subjects, seed)
    Xtr, ytr = X[tr], y[tr]
    Xte, yte = X[te], y[te]
    dim = X.shape[2]
    # configuration model: fitted on training observations only, without activity labels
    gmm = GaussianMixture(n_components=n_modes, covariance_type='full', reg_covar=reg_covar,
                          random_state=seed, max_iter=300, n_init=2)
    gmm.fit(Xtr.reshape(-1, dim))
    reprs, post, hard = segment_representations(Xte, gmm, dim, eps=eps)
    res = probe(reprs, yte, seed=seed)
    rows = []
    for name, r in res.items():
        rows.append(dict(representation=name, n_modes=n_modes, eps=eps, window=window,
                         seed=seed, n_test=len(te), **r))
    # how much of the representation is the configuration model vs the raw moment?
    return pd.DataFrame(rows), dict(n_windows=int(len(X)), n_test=int(len(te)),
                                    n_train=int(len(tr)), n_modes=n_modes,
                                    activities=ACTIVITIES)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n_modes', type=int, nargs='+', default=[8])
    ap.add_argument('--epss', type=float, nargs='+',
                    default=[0.003, 0.01, 0.03, 0.1, 0.3])
    ap.add_argument('--window', type=int, default=128)
    ap.add_argument('--n_train_subjects', type=int, default=16)
    ap.add_argument('--seeds', type=int, nargs='+', default=[0])
    ap.add_argument('--out', default=os.path.join(HERE, 'results', 'round05'))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    rows, meta = [], {}
    for nm in args.n_modes:
        for eps in args.epss:
            for s in args.seeds:
                df, m = run_condition(nm, eps, args.window, args.n_train_subjects, s)
                df['seed'] = s
                rows.append(df)
                meta = m
                best = df.set_index('representation')['acc']
                print('n_modes={} eps={:<6} seed {} | p={:.3f} R_c={:.3f} p+R_c={:.3f} '
                      'zent_c={:.3f} cov={:.3f} mean={:.3f}'.format(
                          nm, eps, s, best['p'], best['R_centered'],
                          best['p_plus_R_centered'], best['zentropy_centered'],
                          best['cov'], best['mean']), flush=True)

    sweep = pd.concat(rows, ignore_index=True)
    sweep.to_csv(os.path.join(args.out, 'sweep.csv'), index=False)
    mean = sweep.groupby(['n_modes', 'eps', 'representation']).agg(
        acc=('acc', 'mean'), acc_std=('acc', 'std'), f1=('f1', 'mean'),
        dim=('dim', 'mean')).reset_index()
    mean.to_csv(os.path.join(args.out, 'sweep_mean.csv'), index=False)
    with open(os.path.join(args.out, 'meta.json'), 'w') as f:
        json.dump(dict(vars(args), **meta), f, indent=2)

    print('\n=== 6-class activity accuracy (mean over seeds) ===')
    piv = mean.pivot_table(index='representation', columns=['n_modes', 'eps'], values='acc')
    piv = piv.loc[[r for r in KEY if r in piv.index]]
    print(piv.to_string(float_format=lambda v: f'{v:.4f}'))

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for nm in args.n_modes:
        sub = mean[mean.n_modes == nm]
        for rep in ['p', 'R_centered', 'p_plus_R_centered', 'zentropy_centered', 'cov']:
            d = sub[sub.representation == rep].sort_values('eps')
            if len(d):
                ax.plot(d['eps'], d['acc'], marker='o', label='{} (n_modes={})'.format(rep, nm))
    ax.set_xscale('log')
    ax.set_xlabel('eps')
    ax.set_ylabel('6-class accuracy')
    ax.set_title('MotionSense: does the within-configuration rate add to the probabilities?')
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, 'fig_motionsense.png'), dpi=150)
    print('\nwrote results to', args.out)


if __name__ == '__main__':
    main()
