"""Paper 1, round 7 -- the configuration / coding-rate representation on bearing vibration.

Rounds 1-6 used a synthetic regime-switching system and MotionSense accelerometer data.  This
round uses the CWRU bearing fault dataset: 56 recordings of drive-end and fan-end vibration at
12 kHz, four fault states (Normal, ball, inner race, outer race) and fourteen leaves
(fault x severity x outer-race position).  See `common/cwru.py`.

Two things are specific to this dataset and are handled rather than tuned away:

  * **The split is by recording, not by window.**  Every window from one recording shares its
    label, severity, fault position and motor load, so a random window split would let the probe
    memorise the recording.  `cwru_split` puts whole recordings on one side or the other.
  * **Channels are standardised with training statistics.**  The drive-end accelerometer's
    variance dominates the fan-end channel by more than an order of magnitude, and the coding rate
    is a log-determinant of a covariance, so an unnormalised channel would set the scale of the
    whole representation.

The question is the paper's own and is unchanged: does the within-configuration coding rate add to
the configuration probabilities?  Everything downstream of the features is exp1's code.

Outputs under `research/paper1/results/round07/`.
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
from common.cwru import load_cwru, cwru_split                            # noqa: E402
from paper1.exp1_state_representation import segment_representations, probe  # noqa: E402
from paper1.exp5_motionsense import KEY                                  # noqa: E402

OURS = '#c0392b'

_CACHE = {}


def _loaded(window):
    if window not in _CACHE:
        _CACHE[window] = load_cwru(window=window)
    return _CACHE[window]


def _standardize(Xtr, Xte):
    """Per-channel mean/std from the training windows only."""
    mu = Xtr.reshape(-1, Xtr.shape[2]).mean(axis=0)
    sd = Xtr.reshape(-1, Xtr.shape[2]).std(axis=0) + 1e-12
    return (Xtr - mu) / sd, (Xte - mu) / sd


def run_condition(n_modes, eps, window, seed, reg_covar=1e-4, test_size=0.3, label='coarse'):
    X, y_coarse, y_leaf, recording, coarse_names, leaf_names = _loaded(window)
    y = y_coarse if label == 'coarse' else y_leaf
    tr, te = cwru_split(recording, y, test_size=test_size, seed=seed)
    Xtr, Xte = _standardize(X[tr], X[te])
    ytr, yte = y[tr], y[te]
    dim = X.shape[2]
    # configuration model: fitted on training observations only, without state labels
    gmm = GaussianMixture(n_components=n_modes, covariance_type='full', reg_covar=reg_covar,
                          random_state=seed, max_iter=300, n_init=2)
    gmm.fit(Xtr.reshape(-1, dim))
    reprs, post, hard = segment_representations(Xte, gmm, dim, eps=eps)
    res = probe(reprs, yte, seed=seed)
    rows = []
    for name, r in res.items():
        rows.append(dict(representation=name, n_modes=n_modes, eps=eps, window=window,
                         seed=seed, n_test=int(len(te)), n_windows=int(len(X)), **r))
    return pd.DataFrame(rows), dict(n_windows=int(len(X)), n_test=int(len(te)),
                                    n_train=int(len(tr)), n_recordings=int(len(set(recording))),
                                    n_classes=int(y.max() + 1), label=label,
                                    class_names=coarse_names if label == 'coarse' else leaf_names)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n_modes', type=int, nargs='+', default=[4, 8, 16])
    ap.add_argument('--epss', type=float, nargs='+', default=[0.003, 0.01, 0.03, 0.1])
    ap.add_argument('--windows', type=int, nargs='+', default=[1200, 2400, 4800])
    ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2, 3, 4])
    ap.add_argument('--label', choices=['coarse', 'leaf'], default='coarse')
    ap.add_argument('--out', default=os.path.join(HERE, 'results', 'round07'))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    rows, meta = [], {}
    for w in args.windows:
        # the window cache is cleared per window: holding all of them at once is ~450 MB of
        # float64 and the representations add more on top
        _CACHE.clear()
        for nm in args.n_modes:
            for eps in args.epss:
                for s in args.seeds:
                    df, m = run_condition(nm, eps, w, s, label=args.label)
                    df['seed'] = s
                    rows.append(df)
                    meta = m
                    b = df.set_index('representation')['acc']
                    print('w={:<5} nm={:<3} eps={:<6} seed {} | p={:.3f} R_c={:.3f} p+R_c={:.3f} '
                          'zent_c={:.3f} cov={:.3f} mean={:.3f}'.format(
                              w, nm, eps, s, b['p'], b['R_centered'], b['p_plus_R_centered'],
                              b['zentropy_centered'], b['cov'], b['mean']), flush=True)

    sweep = pd.concat(rows, ignore_index=True)
    sweep.to_csv(os.path.join(args.out, 'sweep.csv'), index=False)
    mean = sweep.groupby(['n_modes', 'eps', 'window', 'representation']).agg(
        acc=('acc', 'mean'), acc_std=('acc', 'std'), f1=('f1', 'mean'),
        dim=('dim', 'mean'), n_seeds=('seed', 'nunique')).reset_index()
    mean.to_csv(os.path.join(args.out, 'sweep_mean.csv'), index=False)
    with open(os.path.join(args.out, 'meta.json'), 'w') as f:
        json.dump(dict(vars(args), **meta), f, indent=2)

    print('\n=== accuracy by window (mean over seeds, best config per window) ===')
    for w in args.windows:
        sub = mean[(mean.window == w) & mean.representation.isin(KEY)]
        best = sub.loc[sub.groupby('representation')['acc'].idxmax()]
        print('  window {}: '.format(w) + '  '.join(
            '{}={:.3f}'.format(r.representation, r.acc) for r in
            best.sort_values('acc', ascending=False).itertuples()))

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for rep, col in zip(['p', 'R_centered', 'p_plus_R_centered', 'zentropy_centered'],
                        ['#333333', '#e07b39', OURS, '#8e44ad']):
        d = mean[(mean.representation == rep) & (mean.eps == 0.03)].groupby('window').acc.mean()
        if len(d):
            axes[0].plot(d.index, d.values, marker='o', color=col, label=rep)
    axes[0].set_xscale('log'); axes[0].set_xticks(args.windows)
    axes[0].set_xticklabels([str(w) for w in args.windows])
    axes[0].set_xlabel('window (samples at 12 kHz)')
    axes[0].set_ylabel('accuracy'); axes[0].legend(fontsize=8); axes[0].grid(alpha=0.3)
    axes[0].set_title('CWRU: accuracy vs window length (eps=0.03)', fontsize=10)
    sub = mean[mean.representation.isin(KEY)]
    for rep in ['p', 'R_centered', 'p_plus_R_centered', 'zentropy_centered', 'cov', 'mean']:
        d = sub[sub.representation == rep].groupby('eps').acc.mean()
        if len(d):
            axes[1].plot(d.index, d.values, marker='o', label=rep)
    axes[1].set_xscale('log'); axes[1].set_xlabel('eps'); axes[1].set_ylabel('accuracy')
    axes[1].legend(fontsize=8); axes[1].grid(alpha=0.3)
    axes[1].set_title('CWRU: accuracy vs eps (mean over windows/seeds)', fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, 'fig_cwru.png'), dpi=150)
    print('\nwrote results to', args.out)


if __name__ == '__main__':
    main()
