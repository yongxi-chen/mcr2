"""Paper 1, round 6 -- a dedicated accuracy study.

Rounds 1-5 reported accuracy as a *secondary* number (exp1's probe returns acc and macro-F1).
This round makes accuracy the primary outcome and asks four things the earlier rounds could not
answer, because they used a single window length, a single seed and a single split.

  1. **Robustness to the split.** 5 subject splits instead of 1.  A single 16/8 split of 24
     subjects is one draw out of C(24,8) = 735471; anything that holds only on that draw is not a
     result about the representation.

  2. **Robustness to the window.** 4 window lengths (0.64 s / 1.28 s / 2.56 s / 5.12 s).  The
     coding rate of a segment depends on how many samples the segment has, so a representation
     that only works at one window length is measuring the window, not the activity.

  3. **Which classes the rate helps.** Per-class precision / recall / F1 and a confusion matrix.
     Macro-F1 hides this; the interesting question is whether the within-configuration rate helps
     the classes that share a configuration *probability* -- i.e. whether the mechanism claimed in
     round 1 shows up where it predicts.

  4. **Whether accuracy is even the right metric here.** MotionSense has a strong subject effect
     and 6 classes with very different difficulty.  A 2.56 s window of an accelerometer contains
     almost no within-window configuration change, which is exactly the signal the rate measures.

Everything downstream of the features is exp1's code, unchanged.  The configuration model is
fitted on training observations only, without activity labels, and the split is
subject-independent.

Outputs under `research/paper1/results/round06/`.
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
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score)

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from common.motionsense import load_motionsense, subject_split, ACTIVITIES  # noqa: E402
from paper1.exp1_state_representation import segment_representations        # noqa: E402
from paper1.exp5_motionsense import KEY                                     # noqa: E402


def predict_split(reprs, y, seed, n_splits=5):
    """Same probe as exp1 but returning the predictions, so per-class metrics are computable."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    out = {}
    for name, X in reprs.items():
        clf = make_pipeline(StandardScaler(),
                            LogisticRegression(max_iter=5000, multi_class='multinomial',
                                               C=1.0, random_state=seed))
        out[name] = cross_val_predict(clf, X, y, cv=cv)
    return out


_CACHE = {}


def _loaded(window):
    """Load and segment once per window length; the CSVs are re-read otherwise."""
    if window not in _CACHE:
        _CACHE[window] = load_motionsense(window=window)
    return _CACHE[window]


def run(n_modes, eps, window, n_train_subjects, seed, reg_covar=1e-4):
    X, y, subject, trial = _loaded(window)
    tr, te = subject_split(subject, n_train_subjects, seed)
    Xtr, ytr, Xte, yte = X[tr], y[tr], X[te], y[te]
    dim = X.shape[2]
    gmm = GaussianMixture(n_components=n_modes, covariance_type='full', reg_covar=reg_covar,
                          random_state=seed, max_iter=300, n_init=2)
    gmm.fit(Xtr.reshape(-1, dim))
    reprs, post, hard = segment_representations(Xte, gmm, dim, eps=eps)
    preds = predict_split(reprs, yte, seed)
    rows, cms = [], {}
    for name, pred in preds.items():
        rows.append(dict(representation=name, n_modes=n_modes, eps=eps, window=window,
                         seed=seed, n_test=len(te), n_windows=int(len(X)),
                         acc=float(accuracy_score(yte, pred)),
                         f1=float(f1_score(yte, pred, average='macro')),
                         dim=int(reprs[name].shape[1])))
        if name in ('p', 'R_centered', 'p_plus_R_centered', 'zentropy_centered'):
            rep = classification_report(yte, pred, labels=sorted(set(y)), output_dict=True,
                                        zero_division=0)
            for cls in sorted(set(y)):
                rows[-1][f'recall_{ACTIVITIES[cls]}'] = rep[str(cls)]['recall']
                rows[-1][f'precision_{ACTIVITIES[cls]}'] = rep[str(cls)]['precision']
            cms[name] = confusion_matrix(yte, pred, labels=sorted(set(y)))
    return pd.DataFrame(rows), cms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n_modes', type=int, nargs='+', default=[8])
    ap.add_argument('--epss', type=float, nargs='+', default=[0.003, 0.01, 0.03, 0.1, 0.3])
    ap.add_argument('--windows', type=int, nargs='+', default=[32, 64, 128, 256])
    ap.add_argument('--n_train_subjects', type=int, default=16)
    ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2, 3, 4])
    ap.add_argument('--out', default=os.path.join(HERE, 'results', 'round06'))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    rows, all_cms = [], {}
    for w in args.windows:
        for nm in args.n_modes:
            for eps in args.epss:
                for s in args.seeds:
                    df, cms = run(nm, eps, w, args.n_train_subjects, s)
                    df['seed'] = s
                    rows.append(df)
                    for k, v in cms.items():
                        all_cms.setdefault((w, nm, eps, k), []).append(v)
                    b = df.set_index('representation')['acc']
                    print('w={:<4} nm={} eps={:<6} seed {} | p={:.3f} R_c={:.3f} p+R_c={:.3f} '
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
        json.dump(vars(args), f, indent=2)

    print('\n=== accuracy by window (mean over 5 seeds, best eps per window) ===')
    for w in args.windows:
        sub = mean[(mean.window == w) & mean.representation.isin(KEY)]
        best = sub.loc[sub.groupby('representation')['acc'].idxmax()]
        print(f'  window {w}: ' + '  '.join(
            f'{r.representation}={r.acc:.3f}' for r in
            best.sort_values('acc', ascending=False).itertuples()))

    # per-class recall for the four headline representations, averaged over seeds
    print('\n=== per-class recall (window 128, eps fixed, mean over seeds) ===')
    sub = sweep[(sweep.window == 128) & (sweep.eps == 0.03)]
    for rep in ('p', 'R_centered', 'p_plus_R_centered', 'zentropy_centered'):
        d = sub[sub.representation == rep]
        if not len(d):
            continue
        cols = [c for c in d.columns if c.startswith('recall_')]
        print(f'  {rep:20s} ' + ' '.join(f'{c[7:][:9]}={d[c].mean():.3f}' for c in cols))

    # figures
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for rep, col in zip(['p', 'R_centered', 'p_plus_R_centered', 'zentropy_centered'],
                        ['#333333', '#e07b39', '#c0392b', '#8e44ad']):
        d = mean[(mean.representation == rep) & (mean.eps == 0.03)].sort_values('window')
        if len(d):
            axes[0].plot(d['window'], d['acc'], marker='o', color=col, label=rep)
    axes[0].set_xscale('log'); axes[0].set_xlabel('window (samples, 50 Hz)')
    axes[0].set_ylabel('accuracy'); axes[0].set_yscale('log') if False else None
    axes[0].set_title('Accuracy vs window length (eps=0.03, mean of 5 seeds)')
    axes[0].legend(fontsize=7); axes[0].grid(alpha=0.3)

    sub = mean[mean.representation.isin(KEY)]
    for rep in ['p', 'R_centered', 'p_plus_R_centered', 'zentropy_centered', 'cov', 'mean']:
        d = sub[sub.representation == rep].sort_values('eps')
        if len(d):
            axes[1].plot(d['eps'], d['acc'], marker='o', label=rep)
    axes[1].set_xscale('log'); axes[1].set_xlabel('eps')
    axes[1].set_ylabel('accuracy'); axes[1].set_title('Accuracy vs eps (mean over windows/seeds)')
    axes[1].legend(fontsize=7); axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, 'fig_accuracy.png'), dpi=150)

    # confusion matrix for the two headline representations at window 128, eps 0.03
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, rep in zip(axes, ['p', 'p_plus_R_centered']):
        key = (128, 8, 0.03, rep)
        if key in all_cms:
            cm = np.mean(all_cms[key], axis=0)
            im = ax.imshow(cm, cmap='Blues')
            ax.set_xticks(range(len(ACTIVITIES))); ax.set_yticks(range(len(ACTIVITIES)))
            ax.set_xticklabels(ACTIVITIES, rotation=45, ha='right', fontsize=7)
            ax.set_yticklabels(ACTIVITIES, fontsize=7)
            ax.set_title(f'{rep} (mean of {len(all_cms[key])} splits)')
            for i in range(cm.shape[0]):
                for j in range(cm.shape[1]):
                    if cm[i, j] > 0.02 * cm.sum():
                        ax.text(j, i, f'{cm[i,j]:.2f}', ha='center', va='center',
                                fontsize=6, color='white' if cm[i, j] > 0.4 * cm.sum() else 'black')
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, 'fig_confusion.png'), dpi=150)
    print('\nwrote results to', args.out)


if __name__ == '__main__':
    main()
