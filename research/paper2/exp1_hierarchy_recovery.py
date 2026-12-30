"""Paper 2, round 1 -- can the recursive (stacked) coding-rate criterion select the
right configuration hierarchy, and what does the coding-rate term contribute?

Research question
-----------------
When the configuration partition *and* its hierarchy are unknown, a probabilistic model
(GMM) plus a recursive grouping rule produces a family of candidate trees.  The question
is whether the recursive zentropy

    S(v) = H(p_children(v)) + sum_c p_c(v) S(c),   S(leaf) = R(Z_leaf, eps)

is a useful *selection* criterion: does minimising ``S(root)`` over the candidate family
recover the true tree, and does it do so better than (i) an entropy-only criterion
(ablating the coding rate), (ii) a likelihood/BIC criterion, and (iii) plain flat
clustering?

Design
------
* data: `common.data.hierarchical_subspaces` -- a known two-level tree (coarse groups of
  low-rank subspaces -> fine groups), with the intrinsic dimension of every leaf known.
* candidate trees: recursive GMM with a grid of branching factors, plus flat GMM/KMeans.
* criteria compared on the same candidates:
    - ``S_total``  : full recursive zentropy (path entropy + residual coding rate)
    - ``S_path``   : entropy only (ablation -- the coding-rate term removed)
    - ``S_resid``  : residual rate only (ablation -- the recursion/path term removed)
    - ``bic``      : -2 logL + (#params) log N of the equivalent flat mixture (baseline)
* metrics: leaf ARI / matched ACC, coarse (parent) ARI / matched ACC, parent recovery,
  and whether the selected tree is the true one.

Outputs under `research/paper2/results/round01/`.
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
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.data import hierarchical_subspaces                 # noqa: E402
from common.hierarchy import (attach_features, branching, depth, leaf_labels,  # noqa: E402
                              leaves_of, n_leaves, parent_labels,
                              tree_entropy_decomposition)
from common.metrics import cluster_report, match_accuracy     # noqa: E402


def n_parent_groups(tree):
    """Number of coarse (parent) groups the induced tree defines."""
    root_children = tree.get('children') or []
    return len(root_children)


def merge_to_n_groups(X, groups, n_target):
    """Label-free agglomerative merge of `groups` down to `n_target` groups.

    Groups are merged by cosine similarity of their sample means, so the metric is
    size-matched across methods without using any ground-truth label.  Returns the
    relabelled group array.
    """
    groups = np.asarray(groups).ravel().astype(int)
    labels = list(np.unique(groups))
    if len(labels) <= n_target:
        return groups
    cur = {g: np.where(groups == g)[0] for g in labels}
    while len(cur) > n_target:
        keys = list(cur.keys())
        means = {g: X[cur[g]].mean(axis=0) for g in keys}
        norms = {g: np.linalg.norm(means[g]) + 1e-12 for g in keys}
        best, bi, bj = -2.0, None, None
        for i in range(len(keys)):
            for j in range(i + 1, len(keys)):
                a, b = keys[i], keys[j]
                sim = float(means[a] @ means[b] / (norms[a] * norms[b]))
                if sim > best:
                    best, bi, bj = sim, a, b
        cur[bi] = np.concatenate([cur[bi], cur[bj]])
        del cur[bj]
    out = np.zeros_like(groups)
    for new_id, g in enumerate(sorted(cur.keys())):
        out[cur[g]] = new_id
    return out

HERE = os.path.dirname(os.path.abspath(__file__))


# --------------------------------------------------------------------------------------
# candidate tree construction
# --------------------------------------------------------------------------------------
def recursive_gmm_tree(X, branching_factors, seed=0, reg_covar=1e-6, max_iter=200):
    """Build a tree by recursively fitting a GMM inside every node.

    Parameters:
        X (array (n, d)): samples.
        branching_factors (tuple): number of children at each level, e.g. ``(3, 2)``.
        seed (int): random seed.

    Returns:
        tree (dict) with ``'indices'`` on the leaves, or ``None`` when a node has fewer
        samples than components.
    """
    n, d = X.shape

    def build(idx, level):
        if level == len(branching_factors):
            return {'indices': np.asarray(idx), 'leaf': True}
        k = branching_factors[level]
        if len(idx) < 2 * k:
            return None
        g = GaussianMixture(n_components=k, covariance_type='full', reg_covar=reg_covar,
                            random_state=seed, max_iter=max_iter, n_init=1)
        g.fit(X[idx])
        lab = g.predict(X[idx])
        children = []
        for c in range(k):
            sub = np.asarray(idx)[lab == c]
            if len(sub) == 0:
                sub = np.asarray(idx)[np.argsort(g.predict_proba(X[idx])[:, c])[:max(1, len(idx) // k)]]
            child = build(sub, level + 1)
            if child is None:
                return None
            children.append(child)
        return {'children': children}

    return build(np.arange(n), 0)


def flat_tree_from_labels(X, labels):
    """One-level tree whose leaves are the clusters of a flat clustering."""
    labels = np.asarray(labels).ravel()
    children = []
    for c in np.unique(labels):
        children.append({'indices': np.where(labels == c)[0], 'leaf': True})
    return {'children': children}


# --------------------------------------------------------------------------------------
# criteria
# --------------------------------------------------------------------------------------
def tree_criteria(tree, X, eps=0.5, centered=False):
    """All selection criteria for one candidate tree."""
    attach_features(tree, X)
    dec = tree_entropy_decomposition(tree, eps=eps, centered=centered)
    n_leaves_ = n_leaves(tree)
    n, d = X.shape
    # equivalent flat Gaussian mixture: k full-covariance components
    n_params = n_leaves_ * (d + d * (d + 1) / 2 + 1)
    g = GaussianMixture(n_components=n_leaves_, covariance_type='full', reg_covar=1e-6,
                        random_state=0, max_iter=200)
    g.fit(X)
    logL = float(g.score(X) * n)
    bic = -2 * logL + n_params * np.log(n)
    return dict(S_total=dec['total'], S_path=dec['path'], S_resid=dec['residual'],
                bic=float(bic), logL=logL, n_leaves=n_leaves_,
                depth=depth(tree), branching=branching(tree))


# --------------------------------------------------------------------------------------
# evaluation
# --------------------------------------------------------------------------------------
def evaluate_tree(tree, X, y_fine, y_coarse, info, eps=0.5):
    """Clustering metrics of a candidate tree against the ground truth."""
    attach_features(tree, X)
    y_leaf = leaf_labels(tree, len(X))
    y_par = parent_labels(tree, len(X))
    rep_leaf = cluster_report(y_fine, y_leaf)
    rep_par = cluster_report(y_coarse, y_par)

    # does the predicted parent of each *true* leaf agree with the true parent?
    # (majority vote over the samples of the true leaf, then label-matched accuracy)
    n_true_leaves = int(y_fine.max()) + 1
    pred_parent_of_true_leaf = np.zeros(n_true_leaves, dtype=int)
    for t in range(n_true_leaves):
        idx = y_fine == t
        if idx.sum() == 0:
            continue
        vals, cnt = np.unique(y_par[idx], return_counts=True)
        pred_parent_of_true_leaf[t] = vals[np.argmax(cnt)]
    prec = match_accuracy(info['parent_of_fine'], pred_parent_of_true_leaf)
    # size-matched coarse metric: merge the induced parent groups down to the true
    # number of coarse groups *without* using labels, then compare.  This removes the
    # granularity mismatch that makes a 16-leaf tree look better at the coarse level.
    n_true_coarse = int(info['n_coarse'])
    y_par_matched = merge_to_n_groups(X, y_par, n_true_coarse)
    rep_par_m = cluster_report(y_coarse, y_par_matched)
    return dict(leaf_ari=rep_leaf['ari'], leaf_acc=rep_leaf['acc'], leaf_nmi=rep_leaf['nmi'],
                par_ari=rep_par['ari'], par_acc=rep_par['acc'], par_nmi=rep_par['nmi'],
                par_ari_matched=rep_par_m['ari'], par_acc_matched=rep_par_m['acc'],
                n_parents=n_parent_groups(tree),
                parent_recovery=prec, tree_depth=depth(tree),
                tree_branching=str(branching(tree)))


def true_tree(info, y_fine):
    tree = {'children': []}
    for c in range(info['n_coarse']):
        ch = [{'indices': np.where(y_fine == f)[0], 'leaf': True}
              for f in np.where(info['parent_of_fine'] == c)[0]]
        tree['children'].append({'children': ch})
    return tree


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n_samples', type=int, default=2000)
    ap.add_argument('--dim', type=int, default=32)
    ap.add_argument('--noise', type=float, default=0.1)
    ap.add_argument('--overlap', type=float, default=0.0)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--eps', type=float, default=0.5)
    ap.add_argument('--out', default=os.path.join(HERE, 'results', 'round01'))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    X, y_fine, y_coarse, info = hierarchical_subspaces(
        n_samples=args.n_samples, dim=args.dim, noise=args.noise,
        overlap=args.overlap, seed=args.seed)
    print('data: n={} d={} coarse={} fine={} true branching={}'.format(
        len(X), X.shape[1], info['n_coarse'], info['n_fine'],
        [int(np.sum(info['parent_of_fine'] == c)) for c in range(info['n_coarse'])]))

    # ---- candidate trees -----------------------------------------------------------
    candidates = {}
    # recursive GMM over a grid of branching factors (2 and 3 levels)
    for bf in [(2,), (3,), (4,), (5,), (6,), (2, 2), (2, 3), (3, 2), (2, 4), (4, 2),
               (2, 2, 2), (3, 3), (2, 3, 2)]:
        tree = recursive_gmm_tree(X, bf, seed=args.seed)
        if tree is not None and n_leaves(tree) >= 2:
            candidates['rgmm_{}'.format('x'.join(map(str, bf)))] = tree
    # flat baselines
    km = KMeans(n_clusters=info['n_fine'], random_state=args.seed, n_init=10).fit(X)
    candidates['kmeans_{}'.format(info['n_fine'])] = flat_tree_from_labels(X, km.labels_)
    gmm = GaussianMixture(n_components=info['n_fine'], covariance_type='full',
                          reg_covar=1e-6, random_state=args.seed, max_iter=200).fit(X)
    candidates['gmm_{}'.format(info['n_fine'])] = flat_tree_from_labels(X, gmm.predict(X))
    # the true tree (oracle reference, not a candidate for selection)
    truth = true_tree(info, y_fine)

    rows = []
    for name, tree in candidates.items():
        crit = tree_criteria(tree, X, eps=args.eps)
        met = evaluate_tree(tree, X, y_fine, y_coarse, info, eps=args.eps)
        rows.append(dict(candidate=name, **crit, **met))
    df = pd.DataFrame(rows).sort_values('S_total').reset_index(drop=True)
    df.to_csv(os.path.join(args.out, 'candidates.csv'), index=False)

    # oracle reference
    truth_crit = tree_criteria(truth, X, eps=args.eps)
    truth_met = evaluate_tree(truth, X, y_fine, y_coarse, info, eps=args.eps)

    # ---- selection: which criterion picks which candidate --------------------------
    sel_rows = []
    for crit_name in ['S_total', 'S_path', 'S_resid', 'bic']:
        best = df.loc[df[crit_name].idxmin()]
        sel_rows.append(dict(criterion=crit_name, selected=best['candidate'],
                             leaf_ari=best['leaf_ari'], par_ari=best['par_ari'],
                             parent_recovery=best['parent_recovery'],
                             n_leaves=int(best['n_leaves'])))
    sel = pd.DataFrame(sel_rows)
    sel.to_csv(os.path.join(args.out, 'selection.csv'), index=False)

    # ---- mechanism: S_total vs S_path vs S_resid as a function of tree complexity --
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), dpi=180)
    for ax, col, lab in zip(axes, ['S_path', 'S_resid', 'S_total'],
                            ['path entropy $H$', 'residual rate $\\sum p_k R_k$',
                             'total $S_z$']):
        ax.scatter(df['n_leaves'], df[col], s=28, c='#1f77b4')
        ax.set_xlabel('number of leaves')
        ax.set_ylabel(lab)
        ax.set_title(lab)
        ax.grid(alpha=0.3)
        if col == 'S_total':
            ax.axvline(info['n_fine'], color='k', ls=':', lw=1,
                       label='true #leaves = {}'.format(info['n_fine']))
            ax.legend(fontsize=8)
    fig.suptitle('paper 2 / round 1: recursive zentropy decomposition vs tree complexity',
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, 'fig_criteria.png'))
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 4.5), dpi=180)
    ax.scatter(df['S_total'], df['leaf_ari'], s=40, c='#d62728', label='leaf ARI')
    ax.scatter(df['S_total'], df['par_ari'], s=40, c='#2ca02c', marker='^',
               label='coarse ARI')
    ax.set_xlabel('recursive zentropy $S_z$ (lower = better)')
    ax.set_ylabel('clustering quality (ARI)')
    ax.set_title('does a smaller $S_z$ mean a better hierarchy?')
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, 'fig_quality.png'))
    plt.close(fig)

    with open(os.path.join(args.out, 'meta.json'), 'w') as f:
        json.dump(dict(args=vars(args), truth_criteria=truth_crit, truth_metrics=truth_met,
                       n_candidates=len(candidates)), f, indent=2, default=str)

    print('\n=== candidate trees (sorted by S_total) ===')
    print(df[['candidate', 'n_leaves', 'depth', 'S_path', 'S_resid', 'S_total', 'bic',
              'leaf_ari', 'par_ari', 'parent_recovery']].to_string(index=False,
                                                                    float_format=lambda v: f'{v:.4f}'))
    print('\n=== selection ===')
    print(sel.to_string(index=False, float_format=lambda v: f'{v:.4f}'))
    print('\n=== true tree (oracle reference) ===')
    print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v)
                      for k, v in {**truth_crit, **truth_met}.items()}, indent=2, default=str))
    print('\nwrote results to', args.out)


if __name__ == '__main__':
    main()
