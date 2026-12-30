"""Paper 2, round 20 -- the second real taxonomy (RCV1-v2), as a contrast to WOS.

Round 19 found that on WOS-11967 the recursion recovers the *coarse* hierarchy far better than any
flat baseline while losing on leaves.  One dataset cannot say whether that is a property of the
method or of WOS.  RCV1 is the contrast case: news text instead of scientific abstracts, 4 coarse
groups instead of 7, and leaf frequencies spanning 47 to 1562 documents instead of being roughly
uniform.

`common/rcv1.py` records the two restrictions that make RCV1 usable for the same single-label
evaluation (single-topic documents only; at most 8 leaves per coarse group so that a depth-2 tree
with `max_children=8` can represent the truth at all).  Without the second, the recursion would be
limited by capacity rather than by its criterion, and the comparison would not mean anything.

Everything else -- the methods, the metrics, `max_depth`, `eps`, the scale-relative `reg_covar` --
is identical to round 19, so the two rounds are directly comparable.

Outputs under `research/paper2/results/round20/`.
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

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from common.hierarchy import n_leaves                            # noqa: E402
from common.rcv1 import load_rcv1, rcv1_features, rcv1_split     # noqa: E402
from exp1_hierarchy_recovery import evaluate_tree, tree_criteria  # noqa: E402
from exp3_model_ablation import induce_tree, LEAF_FNS            # noqa: E402
from exp10_wos import flat_oracle_k, flat_select, ward_two_level  # noqa: E402


def run_condition(dim, seed, eps, max_depth, max_children, k_grid, reg_rel, test_size):
    docs, y_leaf, y_coarse, parent_of_fine, leaf_names, coarse_names = load_rcv1()
    tr, te = rcv1_split(y_leaf, test_size=test_size, seed=seed)
    X, evr = rcv1_features(docs, dim=dim, seed=seed, train_idx=tr)
    Xte = X[te]
    yf, yc = y_leaf[te], y_coarse[te]
    n_true_leaves = int(yf.max()) + 1
    n_true_coarse = int(yc.max()) + 1
    info = dict(n_coarse=n_true_coarse, n_fine=n_true_leaves, parent_of_fine=parent_of_fine)
    per_coord_var = float(Xte.var())
    reg_covar = reg_rel * per_coord_var
    rows = []

    def record(method, tree, S_induced, k=None):
        met = evaluate_tree(tree, Xte, yf, yc, info, eps=eps)
        crit = tree_criteria(tree, Xte, eps=eps)
        rows.append(dict(method=method, S_induced=S_induced, S_total=crit['S_total'],
                         n_leaves=k if k is not None else n_leaves(tree),
                         reg_covar=reg_covar, per_coord_var=per_coord_var,
                         explained_var=evr, **met))

    for name in ['rate', 'nll']:
        tree, S = induce_tree(Xte, np.arange(len(Xte)), 0, max_depth, max_children,
                              LEAF_FNS[name], eps, seed, reg_covar=reg_covar)
        record('induce_{}'.format(name), tree, S)

    for criterion in ['S_total', 'bic']:
        tree, k = flat_select(Xte, k_grid, seed, eps, criterion, reg_covar, 'gmm')
        record('flat_select_{}'.format(criterion), tree,
               tree_criteria(tree, Xte, eps=eps)['S_total'], k)

    tree, k = flat_oracle_k(Xte, n_true_leaves, seed, eps, reg_covar)
    record('flat_oracle_K', tree, tree_criteria(tree, Xte, eps=eps)['S_total'], k)

    tree, k = flat_select(Xte, k_grid, seed, eps, 'S_total', reg_covar, 'kmeans')
    record('kmeans_select', tree, tree_criteria(tree, Xte, eps=eps)['S_total'], k)

    tree = ward_two_level(Xte, n_true_coarse, n_true_leaves, seed)
    record('ward_oracle', tree, tree_criteria(tree, Xte, eps=eps)['S_total'], n_true_leaves)

    counts = np.bincount(yf)
    return pd.DataFrame(rows), dict(n_docs=int(len(docs)), n_test=int(len(te)),
                                    n_true_leaves=n_true_leaves,
                                    n_true_coarse=n_true_coarse, explained_var=evr,
                                    leaf_count_min=int(counts.min()),
                                    leaf_count_median=float(np.median(counts)),
                                    leaf_count_max=int(counts.max()),
                                    coarse_names=coarse_names), info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dim', type=int, default=32)
    ap.add_argument('--seeds', type=int, nargs='+', default=[0])
    ap.add_argument('--eps', type=float, default=0.5)
    ap.add_argument('--max_depth', type=int, default=2)
    ap.add_argument('--max_children', type=int, default=8)
    ap.add_argument('--k_grid', type=int, nargs='+',
                    default=[2, 3, 4, 5, 7, 10, 14, 20, 28, 35])
    ap.add_argument('--reg_rel', type=float, default=0.02)
    ap.add_argument('--test_size', type=float, default=0.3)
    ap.add_argument('--out', default=os.path.join(HERE, 'results', 'round20'))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    rows, meta = [], {}
    for s in args.seeds:
        df, m, info = run_condition(args.dim, s, args.eps, args.max_depth, args.max_children,
                                    args.k_grid, args.reg_rel, args.test_size)
        df['seed'] = s
        rows.append(df)
        meta = m
        print('seed {} | '.format(s) + ' | '.join(
            '{}: {:.3f} ({} leaves)'.format(r['method'], r['leaf_ari'], r['n_leaves'])
            for _, r in df.iterrows()), flush=True)

    sweep = pd.concat(rows, ignore_index=True)
    sweep.to_csv(os.path.join(args.out, 'sweep.csv'), index=False)
    mean = sweep.groupby('method').agg(
        leaf_ari=('leaf_ari', 'mean'), leaf_std=('leaf_ari', 'std'),
        leaf_acc=('leaf_acc', 'mean'), par_ari_matched=('par_ari_matched', 'mean'),
        parent_recovery=('parent_recovery', 'mean'),
        n_leaves=('n_leaves', 'mean'), S_total=('S_total', 'mean')).reset_index()
    mean.to_csv(os.path.join(args.out, 'sweep_mean.csv'), index=False)
    with open(os.path.join(args.out, 'meta.json'), 'w') as f:
        json.dump(dict(vars(args), **meta), f, indent=2)

    print('\n=== leaf ARI (mean over seeds) ===')
    print(mean.set_index('method')[['leaf_ari', 'leaf_std', 'n_leaves', 'par_ari_matched',
                                    'parent_recovery']].to_string(float_format=lambda v: f'{v:.4f}'))
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.barh(mean['method'], mean['leaf_ari'], xerr=mean['leaf_std'], capsize=3)
    ax.set_xlabel('leaf ARI vs the 32 true topics')
    ax.set_title('RCV1-v2: leaf recovery by method')
    ax.grid(alpha=0.3, axis='x')
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, 'fig_rcv1.png'), dpi=150)
    print('\nwrote results to', args.out)


if __name__ == '__main__':
    main()
