"""Paper 2, round 22 -- the recursion on a third real taxonomy (BlurbGenreCollection-EN).

Rounds 19 and 20 ran on WOS-11967 (7 coarse x 33 leaves, scientific abstracts) and RCV1-v2
(4 x 32, news).  This round uses book-marketing blurbs from BlurbGenreCollection-EN: 5 coarse
genres x 29 leaf genres over 43,646 documents.  See `common/bgc.py` for the source, the label
parsing, and the three restrictions that make a multi-label, variable-depth corpus usable as a
single-label two-level one.

The point of a third dataset is not a third number -- it is to test whether the two findings that
disagreed between WOS and RCV1 reproduce here:

  * `parent_recovery`: ours beats every flat baseline on both WOS and RCV1.  Does it hold on a
    third taxonomy with a different group-size distribution (8/8/8/3/2 rather than balanced)?
  * `par_ari_matched`: ours wins on WOS and **loses to Ward on RCV1**.  Which way does BGC go?

Setup is identical to rounds 19/20 except `max_children`, which must reach the largest per-group
leaf count (8 here, as for RCV1).

Methods:
    induce_rate          the model: recursion with the MCR^2 coding-rate leaf
    induce_nll           the same recursion with an unregularised Gaussian log-volume leaf
    flat_select_S_total  flat GMM, K selected by the same stacked-entropy criterion
    flat_select_bic      flat GMM, K selected by BIC
    flat_oracle_K        flat GMM at the true K          -- ORACLE diagnostic
    kmeans_select        K-Means, K selected by S_total  -- external flat baseline
    ward_oracle          Ward agglomerative, 2 levels at the true K -- ORACLE external baseline

Outputs under `research/paper2/results/round22/`.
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
from common.bgc import load_bgc, bgc_features, bgc_split               # noqa: E402
from common.hierarchy import n_leaves                                  # noqa: E402
from exp1_hierarchy_recovery import evaluate_tree, tree_criteria       # noqa: E402
from exp3_model_ablation import induce_tree, LEAF_FNS                  # noqa: E402
from exp10_wos import flat_select, flat_oracle_k, ward_two_level       # noqa: E402


def run_condition(dim, seed, eps, max_depth, max_children, k_grid, reg_rel, test_size,
                  max_leaves_per_group=8):
    docs, y_leaf, y_coarse, parent_of_fine, leaf_names, coarse_names = load_bgc(
        max_leaves_per_group=max_leaves_per_group)
    tr, te = bgc_split(y_leaf, test_size=test_size, seed=seed)
    X, evr = bgc_features(docs, dim=dim, seed=seed, train_idx=tr)
    Xte = X[te]
    yf, yc = y_leaf[te], y_coarse[te]
    n_true_leaves = int(yf.max()) + 1
    n_true_coarse = int(yc.max()) + 1
    info = dict(n_coarse=n_true_coarse, n_fine=n_true_leaves, parent_of_fine=parent_of_fine)
    reg_covar = reg_rel * float(Xte.var())
    rows = []

    def record(method, tree, k=None):
        met = evaluate_tree(tree, Xte, yf, yc, info, eps=eps)
        rows.append(dict(method=method, S_total=tree_criteria(tree, Xte, eps=eps)['S_total'],
                         n_leaves=k if k is not None else n_leaves(tree),
                         reg_covar=reg_covar, explained_var=evr, **met))

    for name in ['rate', 'nll']:
        tree, S = induce_tree(Xte, np.arange(len(Xte)), 0, max_depth, max_children,
                              LEAF_FNS[name], eps, seed, reg_covar=reg_covar)
        record('induce_' + name, tree)

    for criterion in ['S_total', 'bic']:
        tree, k = flat_select(Xte, k_grid, seed, eps, criterion, reg_covar, 'gmm')
        record('flat_select_' + criterion, tree, k)

    tree, k = flat_oracle_k(Xte, n_true_leaves, seed, eps, reg_covar)
    record('flat_oracle_K', tree, k)

    tree, k = flat_select(Xte, k_grid, seed, eps, 'S_total', reg_covar, 'kmeans')
    record('kmeans_select', tree, k)

    tree = ward_two_level(Xte, n_true_coarse, n_true_leaves, seed)
    record('ward_oracle', tree, n_true_leaves)

    return pd.DataFrame(rows), dict(n_true_leaves=n_true_leaves, n_true_coarse=n_true_coarse,
                                    n_test=len(te), n_docs=len(docs), explained_var=evr,
                                    coarse_names=coarse_names,
                                    leaves_per_group=[int((parent_of_fine == c).sum())
                                                      for c in range(n_true_coarse)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dim', type=int, default=32)
    ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    ap.add_argument('--eps', type=float, default=0.5)
    ap.add_argument('--max_depth', type=int, default=2)
    ap.add_argument('--max_children', type=int, default=8)
    ap.add_argument('--k_grid', type=int, nargs='+', default=[2, 3, 4, 5, 7, 10, 14, 20, 28, 35])
    ap.add_argument('--reg_rel', type=float, default=0.02)
    ap.add_argument('--test_size', type=float, default=0.3)
    ap.add_argument('--max_leaves_per_group', type=int, default=8)
    ap.add_argument('--out', default=os.path.join(HERE, 'results', 'round22'))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    rows, meta = [], {}
    for s in args.seeds:
        df, m = run_condition(args.dim, s, args.eps, args.max_depth, args.max_children,
                              args.k_grid, args.reg_rel, args.test_size,
                              args.max_leaves_per_group)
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
        leaf_acc=('leaf_acc', 'mean'), leaf_nmi=('leaf_nmi', 'mean'),
        par_ari_matched=('par_ari_matched', 'mean'),
        parent_recovery=('parent_recovery', 'mean'),
        n_leaves=('n_leaves', 'mean'), S_total=('S_total', 'mean')).reset_index()
    mean.to_csv(os.path.join(args.out, 'sweep_mean.csv'), index=False)
    with open(os.path.join(args.out, 'meta.json'), 'w') as f:
        json.dump(dict(vars(args), **meta), f, indent=2)

    print('\n=== BGC: leaf ARI and coarse metrics (mean over seeds) ===')
    print(mean.set_index('method')[['leaf_ari', 'leaf_std', 'leaf_acc', 'n_leaves',
                                    'par_ari_matched', 'parent_recovery']].to_string(
        float_format=lambda v: f'{v:.4f}'))
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.barh(mean['method'], mean['leaf_ari'], xerr=mean['leaf_std'], capsize=3)
    ax.set_xlabel('leaf ARI vs the 29 true genres')
    ax.set_title('BlurbGenreCollection: leaf recovery by method')
    ax.grid(alpha=0.3, axis='x')
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, 'fig_bgc.png'), dpi=150)
    print('\nwrote results to', args.out)


if __name__ == '__main__':
    main()
