"""Paper 2, round 19 -- the recursion on a real two-level taxonomy (WOS-11967).

Rounds 14-18 ran on synthetic subspaces.  This round moves to WOS-11967: 11967 Web-of-Science
abstracts with a *verified* two-level hierarchy of 7 coarse groups and 33 leaf topics
(3-5 leaves per coarse group).  See `common/wos.py` for the source, the file formats and the
verification that the coarse label is a function of the leaf label.

Question: on real data whose hierarchy is labelled, does minimising the recursive coding rate
recover the leaves better than (a) the same recursion with an unregularised Gaussian leaf and
(b) flat and hierarchical baselines that are not told the number of leaves?

Setup, and why each choice is what it is:
  * features  TF-IDF (fit on the training split only) -> TruncatedSVD(`dim`) -> L2 normalize.
    SVD is not optional: the coding rate is a `p x p` log-determinant with `p` the feature
    dimension, and `p` would otherwise be the vocabulary size.
  * split     stratified by leaf label, 70/30.  The feature pipeline is fitted on train; every
    method then clusters the *test* batch.  All methods are transductive on that same batch, so
    the comparison is within one inference mode.
  * capacity  the true tree has 7 coarse groups and 33 leaves, so `max_children` must be >= 7 and
    the flat `k_grid` must reach past 33.  Round 18's `max_children=4` would have capped the
    recursion at 16 leaves, below the truth -- that ceiling, not the criterion, would have
    decided the result.
  * reg_covar scale-relative (`--reg_rel` x per-coordinate variance), per round 13.

Methods:
    induce_rate          the model: recursion with the MCR^2 coding-rate leaf
    induce_nll           the same recursion with an unregularised Gaussian log-volume leaf
    flat_select_S_total  flat GMM, K selected by the same stacked-entropy criterion
    flat_select_bic      flat GMM, K selected by BIC
    flat_oracle_K        flat GMM at the true K          -- ORACLE diagnostic
    kmeans_select        K-Means, K selected by S_total  -- external flat baseline
    ward_oracle          Ward agglomerative, 2 levels at the true K -- ORACLE external baseline

Outputs under `research/paper2/results/round19/`.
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
from scipy.cluster.hierarchy import cut_tree, linkage
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from common.hierarchy import n_leaves                            # noqa: E402
from common.wos import load_wos, wos_features, wos_split         # noqa: E402
from exp1_hierarchy_recovery import (evaluate_tree, flat_tree_from_labels,  # noqa: E402
                                     tree_criteria)
from exp3_model_ablation import induce_tree, LEAF_FNS            # noqa: E402


def flat_select(X, k_grid, seed, eps, criterion, reg_covar, kind='gmm'):
    """Flat clustering whose K is selected by `criterion` (no oracle K)."""
    best = None
    for k in k_grid:
        if kind == 'gmm':
            g = GaussianMixture(n_components=k, covariance_type='full', reg_covar=reg_covar,
                                random_state=seed, max_iter=200).fit(X)
            lab = g.predict(X)
        else:
            lab = KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(X)
        tree = flat_tree_from_labels(X, lab)
        crit = tree_criteria(tree, X, eps=eps)
        if best is None or crit[criterion] < best[0]:
            best = (crit[criterion], tree, k)
    return best[1], best[2]


def flat_oracle_k(X, k, seed, eps, reg_covar):
    """ORACLE: flat GMM at the true number of leaves."""
    g = GaussianMixture(n_components=k, covariance_type='full', reg_covar=reg_covar,
                        random_state=seed, max_iter=300, n_init=3).fit(X)
    return flat_tree_from_labels(X, g.predict(X)), k


def ward_two_level(X, n_coarse, n_fine, seed):
    """ORACLE external hierarchical baseline: Ward cut at the true coarse and leaf counts.

    The dendrogram is cut at `n_coarse` to give parents and at `n_fine` to give leaves; each
    leaf is attached to the parent holding the majority of its samples.
    """
    Z = linkage(X, method='ward')
    par = cut_tree(Z, n_clusters=[n_coarse]).ravel()
    leaf = cut_tree(Z, n_clusters=[n_fine]).ravel()
    tree = {'children': []}
    for c in range(n_coarse):
        ch = []
        for f in np.unique(leaf[par == c]):
            ch.append({'indices': np.where(leaf == f)[0], 'leaf': True})
        if ch:
            tree['children'].append({'children': ch})
    return tree


def run_condition(dim, seed, eps, max_depth, max_children, k_grid, reg_rel, test_size,
                  n_init_kmeans=10):
    docs, y_leaf, y_coarse, parent_of_fine = load_wos()
    tr, te = wos_split(y_leaf, test_size=test_size, seed=seed)
    X, evr = wos_features(docs, dim=dim, seed=seed, train_idx=tr)
    Xte = X[te]
    yf, yc = y_leaf[te], y_coarse[te]
    n_true_leaves = int(yf.max()) + 1
    n_true_coarse = int(yc.max()) + 1
    info = dict(n_coarse=n_true_coarse, n_fine=n_true_leaves,
                parent_of_fine=parent_of_fine)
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
        record('flat_select_{}'.format(criterion), tree, tree_criteria(tree, Xte, eps=eps)['S_total'], k)

    tree, k = flat_oracle_k(Xte, n_true_leaves, seed, eps, reg_covar)
    record('flat_oracle_K', tree, tree_criteria(tree, Xte, eps=eps)['S_total'], k)

    tree, k = flat_select(Xte, k_grid, seed, eps, 'S_total', reg_covar, 'kmeans')
    record('kmeans_select', tree, tree_criteria(tree, Xte, eps=eps)['S_total'], k)

    tree = ward_two_level(Xte, n_true_coarse, n_true_leaves, seed)
    record('ward_oracle', tree, tree_criteria(tree, Xte, eps=eps)['S_total'], n_true_leaves)

    return pd.DataFrame(rows), dict(n_true_leaves=n_true_leaves,
                                    n_true_coarse=n_true_coarse, n_test=len(te),
                                    explained_var=evr), info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dim', type=int, default=32)
    ap.add_argument('--seeds', type=int, nargs='+', default=[0])
    ap.add_argument('--eps', type=float, default=0.5)
    ap.add_argument('--max_depth', type=int, default=2)
    ap.add_argument('--max_children', type=int, default=7)
    ap.add_argument('--k_grid', type=int, nargs='+',
                    default=[2, 3, 4, 5, 7, 10, 14, 20, 28, 35])
    ap.add_argument('--reg_rel', type=float, default=0.02)
    ap.add_argument('--test_size', type=float, default=0.3)
    ap.add_argument('--out', default=os.path.join(HERE, 'results', 'round19'))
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
    ax.set_xlabel('leaf ARI vs the 33 true topics')
    ax.set_title('WOS-11967: leaf recovery by method')
    ax.grid(alpha=0.3, axis='x')
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, 'fig_wos.png'), dpi=150)
    print('\nwrote results to', args.out)


if __name__ == '__main__':
    main()
