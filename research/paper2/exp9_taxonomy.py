"""Paper 2, round 18 -- does the recursion help on data whose hierarchy is *real*?

Rounds 14-17 closed the synthetic line on `hierarchical_subspaces`, where every leaf is nested
inside its parent's subspace.  There the whole tree is one kind of object, a flat GMM with enough
components represents it directly, and the recursion and the flat baseline tied (rounds 15/16).
That generator cannot test the hierarchy claim, because it contains nothing a flat model lacks.

This round uses `taxonomy_subspaces` (`common/data.py`), where the two levels are separated by
*different kinds* of variation:

    coarse group  ->  distinct centre        (a location split)
    leaf          ->  distinct orientation   (a shape split, at nearly the same location)

`leaf_shift` controls how far a leaf centre moves from its parent centre.  At `leaf_shift=0` the
leaves of a parent coincide in location and differ only in orientation, so the leaf structure is
visible only *after* conditioning on the parent -- the regime a top-down recursion should win.
At large `leaf_shift` the leaves are also location-separated and a flat model has no disadvantage.
Sweeping `leaf_shift` therefore maps *where* (if anywhere) the recursion's advantage lives.

Methods (all on the same data, same `reg_covar`, same seeds):
    induce_rate          the recursion with the MCR^2 coding-rate leaf   (the model)
    induce_nll           the same recursion with an unregularised Gaussian log-volume leaf
    flat_select_S_total  flat GMM, K selected by the same stacked-entropy criterion
    flat_select_bic      flat GMM, K selected by BIC
    flat_oracle_K        flat GMM at the *true* K  -- ORACLE diagnostic, separates "K selection
                         fails" from "the flat model cannot represent the structure"

`reg_covar` is scale-relative (`--reg_rel` x per-coordinate variance), because round 13 showed a
fixed `reg_covar` is not comparable across feature scales and `leaf_shift` changes the scale.

Outputs under `research/paper2/results/round18/`.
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
from common.data import taxonomy_subspaces                      # noqa: E402
from common.hierarchy import n_leaves                           # noqa: E402
from common.metrics import cluster_report                       # noqa: E402
from exp1_hierarchy_recovery import (evaluate_tree, flat_tree_from_labels,  # noqa: E402
                                     true_tree, tree_criteria)
from exp3_model_ablation import induce_tree, flat_gmm_selected, LEAF_FNS  # noqa: E402


def flat_oracle_k(X, y_fine, seed, eps, reg_covar):
    """ORACLE: a flat GMM given the true number of leaves.  Diagnostic only."""
    k = int(y_fine.max()) + 1
    g = GaussianMixture(n_components=k, covariance_type='full', reg_covar=reg_covar,
                        random_state=seed, max_iter=300, n_init=3).fit(X)
    return flat_tree_from_labels(X, g.predict(X)), k


def run_condition(leaf_shift, noise, dim, n_samples, seed, eps, max_depth, max_children,
                  k_grid, coarse, reg_rel, leaf_scale, parent_sep):
    X, y_fine, y_coarse, info = taxonomy_subspaces(
        n_samples=n_samples, dim=dim, noise=noise, seed=seed, coarse=tuple(coarse),
        leaf_shift=leaf_shift, leaf_scale=leaf_scale, parent_sep=parent_sep)
    per_coord_var = float(X.var())
    reg_covar = reg_rel * per_coord_var
    rows = []

    for name in ['rate', 'nll']:
        tree, S = induce_tree(X, np.arange(len(X)), 0, max_depth, max_children,
                              LEAF_FNS[name], eps, seed, reg_covar=reg_covar)
        met = evaluate_tree(tree, X, y_fine, y_coarse, info, eps=eps)
        crit = tree_criteria(tree, X, eps=eps)
        rows.append(dict(method='induce_{}'.format(name), S_induced=S,
                         S_total=crit['S_total'], n_leaves=n_leaves(tree),
                         reg_covar=reg_covar, per_coord_var=per_coord_var, **met))

    for criterion in ['S_total', 'bic']:
        tree, k = flat_gmm_selected(X, k_grid, seed, eps, criterion, reg_covar=reg_covar)
        met = evaluate_tree(tree, X, y_fine, y_coarse, info, eps=eps)
        crit = tree_criteria(tree, X, eps=eps)
        rows.append(dict(method='flat_select_{}'.format(criterion),
                         S_induced=crit['S_total'], S_total=crit['S_total'], n_leaves=k,
                         reg_covar=reg_covar, per_coord_var=per_coord_var,
                         **{k2: v for k2, v in met.items() if k2 != 'n_leaves'}))

    tree, k = flat_oracle_k(X, y_fine, seed, eps, reg_covar)
    met = evaluate_tree(tree, X, y_fine, y_coarse, info, eps=eps)
    crit = tree_criteria(tree, X, eps=eps)
    rows.append(dict(method='flat_oracle_K', S_induced=crit['S_total'],
                     S_total=crit['S_total'], n_leaves=k,
                     reg_covar=reg_covar, per_coord_var=per_coord_var,
                     **{k2: v for k2, v in met.items() if k2 != 'n_leaves'}))

    truth = true_tree(info, y_fine)
    tm = evaluate_tree(truth, X, y_fine, y_coarse, info, eps=eps)
    return pd.DataFrame(rows), dict(n_true_leaves=info['n_fine'], n_true_coarse=info['n_coarse'],
                                    **tm), info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--eps', type=float, default=0.5)
    ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    ap.add_argument('--leaf_shifts', type=float, nargs='+', default=[0.0, 0.5, 1.0, 2.0, 4.0])
    ap.add_argument('--noise', type=float, default=0.1)
    ap.add_argument('--dim', type=int, default=32)
    ap.add_argument('--n_samples', type=int, default=3000)
    ap.add_argument('--max_depth', type=int, default=2)
    ap.add_argument('--max_children', type=int, default=4)
    ap.add_argument('--k_grid', type=int, nargs='+', default=list(range(2, 13)))
    ap.add_argument('--coarse', type=int, nargs='+', default=[2, 3, 5])
    ap.add_argument('--reg_rel', type=float, default=0.02,
                    help='reg_covar as a fraction of the per-coordinate variance')
    ap.add_argument('--leaf_scale', type=float, default=1.0)
    ap.add_argument('--parent_sep', type=float, default=4.0)
    ap.add_argument('--out', default=os.path.join(HERE, 'results', 'round18'))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    all_rows, truths = [], {}
    for ls in args.leaf_shifts:
        for s in args.seeds:
            df, truth, info = run_condition(
                ls, args.noise, args.dim, args.n_samples, s, args.eps, args.max_depth,
                args.max_children, args.k_grid, args.coarse, args.reg_rel, args.leaf_scale,
                args.parent_sep)
            df['leaf_shift'] = ls
            df['seed'] = s
            all_rows.append(df)
            truths[ls] = truth
            print('leaf_shift={:<5} seed {} | '.format(ls, s) + ' | '.join(
                '{}: {:.3f} ({} leaves)'.format(r['method'], r['leaf_ari'], r['n_leaves'])
                for _, r in df.iterrows()), flush=True)

    sweep = pd.concat(all_rows, ignore_index=True)
    sweep.to_csv(os.path.join(args.out, 'sweep.csv'), index=False)
    keys = ['leaf_shift', 'method']
    mean = sweep.groupby(keys).agg(
        leaf_ari=('leaf_ari', 'mean'), leaf_std=('leaf_ari', 'std'),
        par_ari_matched=('par_ari_matched', 'mean'),
        n_leaves=('n_leaves', 'mean'), S_total=('S_total', 'mean'),
        parent_recovery=('parent_recovery', 'mean')).reset_index()
    mean.to_csv(os.path.join(args.out, 'sweep_mean.csv'), index=False)
    pd.DataFrame([dict(leaf_shift=k, **v) for k, v in truths.items()]).to_csv(
        os.path.join(args.out, 'truth.csv'), index=False)
    with open(os.path.join(args.out, 'meta.json'), 'w') as f:
        json.dump(vars(args), f, indent=2)

    print('\n=== leaf ARI by leaf_shift (mean over seeds) ===')
    piv = mean.pivot(index='leaf_shift', columns='method', values='leaf_ari')
    print(piv.to_string(float_format=lambda v: f'{v:.4f}'))
    print('\n=== induced leaves by leaf_shift ===')
    print(mean.pivot(index='leaf_shift', columns='method', values='n_leaves').to_string(
        float_format=lambda v: f'{v:.2f}'))

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for m in piv.columns:
        ax.errorbar(piv.index, piv[m], yerr=mean[mean.method == m].set_index('leaf_shift')
                    .loc[piv.index, 'leaf_std'], marker='o', capsize=3, label=m)
    ax.set_xlabel('leaf_shift  (0 = leaves differ only in orientation)')
    ax.set_ylabel('leaf ARI')
    ax.set_title('Paper 2 round 18: does recursion help when the hierarchy is real?')
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, 'fig_leaf_shift.png'), dpi=150)
    print('\nwrote results to', args.out)


if __name__ == '__main__':
    main()
