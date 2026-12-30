"""Paper 2, round 2 -- hard-condition sweep: when does the recursive zentropy criterion
help, and when does it become ambiguous or fail?

Conditions swept (one at a time, everything else fixed):
    noise      : 0.1 / 0.3 / 0.6      (observation noise inside each subspace)
    dim        : 16 / 32 / 64         (ambient dimension, i.e. how much the subspaces
                                       can hide)
    overlap    : 0.0 / 0.5 / 0.9      (fraction of a child's directions shared with its
                                       parent: the hierarchy becomes harder to separate)
    n_samples  : 500 / 2000 / 8000    (finite-sample behaviour of the criterion)

For every condition we compare, on the *same* candidate family:
    * ``S_total`` selection  (full recursive zentropy)
    * ``S_path``  selection  (entropy-only ablation)
    * ``S_resid`` selection  (rate-only ablation)
    * ``bic``     selection  (likelihood baseline)
    * ``flat_gmm``            (flat GMM with the true number of leaves -- external strong
                               baseline; it knows K, so it is reported separately)

Metrics: leaf ARI, coarse ARI, parent recovery of the selected tree, and the *margin*
``S_total(best) - S_total(true tree)`` which tells us how ambiguous the criterion is.

Outputs under `research/paper2/results/round02/`.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common.data import hierarchical_subspaces                     # noqa: E402
from common.hierarchy import (attach_features, branching, depth,  # noqa: E402
                              leaf_labels, n_leaves, parent_labels)
from common.metrics import cluster_report, match_accuracy         # noqa: E402
from exp1_hierarchy_recovery import (evaluate_tree, flat_tree_from_labels,  # noqa: E402
                                     recursive_gmm_tree, true_tree, tree_criteria)

HERE = os.path.dirname(os.path.abspath(__file__))


def build_candidates(X, n_fine, seed):
    cands = {}
    for bf in [(2,), (3,), (4,), (5,), (6,), (2, 2), (2, 3), (3, 2), (2, 4), (4, 2),
               (2, 2, 2), (3, 3), (2, 3, 2)]:
        tree = recursive_gmm_tree(X, bf, seed=seed)
        if tree is not None and n_leaves(tree) >= 2:
            cands['rgmm_{}'.format('x'.join(map(str, bf)))] = tree
    gmm = GaussianMixture(n_components=n_fine, covariance_type='full', reg_covar=1e-6,
                          random_state=seed, max_iter=200).fit(X)
    cands['gmm_{}'.format(n_fine)] = flat_tree_from_labels(X, gmm.predict(X))
    return cands


def run_condition(n_samples, dim, noise, overlap, seed, eps, n_fine_true=6):
    X, y_fine, y_coarse, info = hierarchical_subspaces(
        n_samples=n_samples, dim=dim, noise=noise, overlap=overlap, seed=seed)
    cands = build_candidates(X, info['n_fine'], seed)
    rows = []
    for name, tree in cands.items():
        crit = tree_criteria(tree, X, eps=eps)
        met = evaluate_tree(tree, X, y_fine, y_coarse, info, eps=eps)
        rows.append(dict(candidate=name, **crit, **met))
    df = pd.DataFrame(rows)
    truth = true_tree(info, y_fine)
    tc = tree_criteria(truth, X, eps=eps)

    out = {}
    for crit in ['S_total', 'S_path', 'S_resid', 'bic']:
        b = df.loc[df[crit].idxmin()]
        out[crit] = dict(selected=b['candidate'], leaf_ari=float(b['leaf_ari']),
                         par_ari=float(b['par_ari']), parent_recovery=float(b['parent_recovery']),
                         n_leaves=int(b['n_leaves']),
                         margin=float(b['S_total'] - tc['S_total']))
    # external strong baseline: flat GMM with the true K
    flat = df[df['candidate'] == 'gmm_{}'.format(info['n_fine'])].iloc[0]
    out['flat_gmm_trueK'] = dict(selected=flat['candidate'], leaf_ari=float(flat['leaf_ari']),
                                 par_ari=float(flat['par_ari']),
                                 parent_recovery=float(flat['parent_recovery']),
                                 n_leaves=int(flat['n_leaves']), margin=float(flat['S_total'] - tc['S_total']))
    return out, dict(true_S_total=tc['S_total'], true_leaf_ari=1.0, n_candidates=len(df))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--eps', type=float, default=0.5)
    ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1])
    ap.add_argument('--out', default=os.path.join(HERE, 'results', 'round02'))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    base = dict(n_samples=2000, dim=32, noise=0.1, overlap=0.0)
    sweeps = {
        'noise': [0.1, 0.3, 0.6],
        'dim': [16, 32, 64],
        'overlap': [0.0, 0.5, 0.9],
        'n_samples': [500, 2000, 8000],
    }
    rows = []
    for cond, values in sweeps.items():
        for v in values:
            for seed in args.seeds:
                cfg = dict(base); cfg[cond] = v
                res, ref = run_condition(seed=seed, eps=args.eps, **cfg)
                for method, r in res.items():
                    rows.append(dict(condition=cond, value=v, seed=seed, method=method,
                                     **r, true_S_total=ref['true_S_total']))
                print('{:10s} {:>6} seed {}  S_total->{} (leaf {:.3f} par {:.3f}) | '
                      'flat_gmm (leaf {:.3f} par {:.3f}) | bic->{} (leaf {:.3f})'.format(
                          cond, v, seed, res['S_total']['selected'], res['S_total']['leaf_ari'],
                          res['S_total']['par_ari'], res['flat_gmm_trueK']['leaf_ari'],
                          res['flat_gmm_trueK']['par_ari'], res['bic']['selected'],
                          res['bic']['leaf_ari']), flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(args.out, 'sweep.csv'), index=False)

    # aggregate: mean over seeds per (condition, value, method)
    agg = (df.groupby(['condition', 'value', 'method'])
             .agg(leaf_ari=('leaf_ari', 'mean'), par_ari=('par_ari', 'mean'),
                  parent_recovery=('parent_recovery', 'mean'), margin=('margin', 'mean'))
             .reset_index())
    agg.to_csv(os.path.join(args.out, 'sweep_mean.csv'), index=False)

    # ---- figures -------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), dpi=180)
    methods = ['S_total', 'S_path', 'S_resid', 'bic', 'flat_gmm_trueK']
    colors = {'S_total': '#d62728', 'S_path': '#7f7f7f', 'S_resid': '#bcbd22',
              'bic': '#1f77b4', 'flat_gmm_trueK': '#2ca02c'}
    for ax, cond in zip(axes.ravel(), sweeps):
        sub = agg[agg.condition == cond]
        for m in methods:
            s = sub[sub.method == m]
            if len(s) == 0:
                continue
            ax.plot(s['value'], s['leaf_ari'], marker='o', ms=5, color=colors[m], label=m)
        ax.set_xscale('log')
        ax.set_xlabel(cond)
        ax.set_ylabel('leaf ARI of the selected tree')
        ax.set_title('condition: {}'.format(cond))
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    fig.suptitle('paper 2 / round 2: leaf-clustering quality of each selection criterion', fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, 'fig_leaf_ari.png'))
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), dpi=180)
    for ax, cond in zip(axes.ravel(), sweeps):
        sub = agg[agg.condition == cond]
        for m in methods:
            s = sub[sub.method == m]
            if len(s) == 0:
                continue
            ax.plot(s['value'], s['par_ari'], marker='o', ms=5, color=colors[m], label=m)
        ax.set_xscale('log')
        ax.set_xlabel(cond)
        ax.set_ylabel('coarse ARI of the selected tree')
        ax.set_title('condition: {}'.format(cond))
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    fig.suptitle('paper 2 / round 2: coarse-level quality of each selection criterion', fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, 'fig_par_ari.png'))
    plt.close(fig)

    with open(os.path.join(args.out, 'meta.json'), 'w') as f:
        json.dump(dict(args=vars(args), base=base, sweeps=sweeps), f, indent=2)
    print('\nwrote results to', args.out)


if __name__ == '__main__':
    main()
