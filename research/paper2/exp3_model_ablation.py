"""Paper 2, round 3 -- model-level ablation: is it the *coding rate* or just *a recursion*?

Round 2 changed only the **selection criterion** (which candidate tree is picked).  That
leaves a hole the protocol explicitly forbids: the component under test must be removed
from the *model*, not just from the metric.  This round therefore keeps one and the same
greedy top-down tree-induction procedure and changes only the **leaf functional** that the
recursion minimises:

    S(v) = H(p_children(v)) + sum_c p_c(v) S(c),      S(leaf) = leaf_fn(Z_leaf)

    leaf_fn = 'rate' : R(Z_leaf, eps)          -- the coding rate (MCR^2 convention)
    leaf_fn = 'nll'  : 0.5 * logdet(2*pi*e*Sigma)  -- Gaussian description length
    leaf_fn = 'zero' : 0                      -- entropy-only control (degenerate)

`rate` and `nll` are the *same* recursion with different leaf functionals, so the
comparison isolates the coding rate.  They are also closely related: for large scatter
`R(Z) -> 0.5 logdet(Sigma) + const`, i.e. the coding rate is a **regularised**
log-volume while the Gaussian NLL is unregularised.  Whether the regularisation is what
buys the robustness is exactly the question.

Also fixed relative to round 2: the flat baseline no longer gets the true number of leaves
for free -- it must select K by the same criteria.

Outputs under `research/paper2/results/round03/`.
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
                              leaf_labels, leaves_of, n_leaves, parent_labels)
from common.metrics import cluster_report, match_accuracy         # noqa: E402
from common.rate import coding_rate, entropy                      # noqa: E402
from exp1_hierarchy_recovery import (evaluate_tree, flat_tree_from_labels,  # noqa: E402
                                     true_tree, tree_criteria)

HERE = os.path.dirname(os.path.abspath(__file__))


# --------------------------------------------------------------------------------------
# leaf functionals
# --------------------------------------------------------------------------------------
def leaf_rate(Z, eps):
    return coding_rate(Z, eps=eps)


def leaf_nll(Z, eps=None, reg=1e-3):
    """Gaussian description length per sample: 0.5 logdet(2 pi e Sigma)."""
    Z = np.asarray(Z, dtype=np.float64)
    if Z.shape[0] < 2:
        return 0.0
    C = np.cov(Z.T)
    C = 0.5 * (C + C.T) + reg * np.trace(C) / max(C.shape[0], 1) * np.eye(C.shape[0])
    sign, logdet = np.linalg.slogdet(C)
    if sign <= 0:
        logdet = np.sum(np.log(np.maximum(np.linalg.eigvalsh(C), 1e-12)))
    d = C.shape[0]
    return float(0.5 * (logdet + d * np.log(2 * np.pi * np.e)))


def leaf_zero(Z, eps=None):
    return 0.0


LEAF_FNS = {'rate': leaf_rate, 'nll': leaf_nll, 'zero': leaf_zero}


# --------------------------------------------------------------------------------------
# greedy top-down tree induction
# --------------------------------------------------------------------------------------
def induce_tree(X, idx, level, max_depth, max_children, leaf_fn, eps, seed,
                reg_covar=1e-6, cache=None):
    """Greedily split `idx` into the number of children that minimises the recursion.

    At every node we try k in {1, ..., max_children}; k = 1 means "stop and make this a
    leaf".  The value of a split is ``H(p) + sum_c p_c S(c)`` where the children are
    induced recursively.  The tree that minimises S at the root is returned.
    """
    idx = np.asarray(idx)
    Z = X[idx]
    best_S = leaf_fn(Z, eps) if callable(leaf_fn) else leaf_fn(Z, eps)
    best = {'indices': idx, 'leaf': True}
    if level >= max_depth or len(idx) < 2 * max_children:
        return best, best_S
    for k in range(2, max_children + 1):
        if len(idx) < 2 * k:
            break
        g = GaussianMixture(n_components=k, covariance_type='full', reg_covar=reg_covar,
                            random_state=seed, max_iter=200, n_init=1)
        g.fit(Z)
        lab = g.predict(Z)
        counts = np.array([max((lab == c).sum(), 1) for c in range(k)], dtype=float)
        p = counts / counts.sum()
        children, S, ok = [], 0.0, True
        for c in range(k):
            sub = idx[lab == c]
            if len(sub) < 2:
                ok = False
                break
            child, S_child = induce_tree(X, sub, level + 1, max_depth, max_children,
                                         leaf_fn, eps, seed, reg_covar)
            children.append(child)
            S += p[c] * S_child
        if not ok:
            continue
        S += entropy(p)
        if S < best_S - 1e-9:
            best_S = S
            best = {'children': children}
    return best, best_S


def flat_gmm_selected(X, k_grid, seed, eps, criterion, reg_covar=1e-6):
    """Flat GMM whose number of components is selected by `criterion` (no oracle K)."""
    best = None
    for k in k_grid:
        g = GaussianMixture(n_components=k, covariance_type='full', reg_covar=reg_covar,
                            random_state=seed, max_iter=200).fit(X)
        tree = flat_tree_from_labels(X, g.predict(X))
        crit = tree_criteria(tree, X, eps=eps)
        if best is None or crit[criterion] < best[0]:
            best = (crit[criterion], tree, k)
    return best[1], best[2]


# --------------------------------------------------------------------------------------
def run_condition(overlap, noise, dim, n_samples, seed, eps, max_depth, max_children,
                  k_grid, normalize=False, equal_rank=None, coarse=(2, 2, 2),
                  reg_covar=1e-6):
    X, y_fine, y_coarse, info = hierarchical_subspaces(
        n_samples=n_samples, dim=dim, noise=noise, overlap=overlap, seed=seed,
        equal_rank=equal_rank, coarse=tuple(coarse))
    if normalize:
        # L2-normalize the rows, as the MCR^2 networks do.  Without this the coding rate
        # also reads the norm of a configuration, which the generator varies (leaf ranks
        # 2-6), so the comparison against a normalized feature space would mix two
        # conventions.  See paper2/LOG.md round 5.
        X = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-8)
    rows = []
    # model-level ablation: same induction, different leaf functional
    for name, fn in LEAF_FNS.items():
        tree, S = induce_tree(X, np.arange(len(X)), 0, max_depth, max_children, fn, eps,
                              seed, reg_covar=reg_covar)
        met = evaluate_tree(tree, X, y_fine, y_coarse, info, eps=eps)
        crit = tree_criteria(tree, X, eps=eps)
        rows.append(dict(method='induce_{}'.format(name), S_induced=S,
                         S_total=crit['S_total'], n_leaves=n_leaves(tree), **met))
    # flat baselines with K selected (no oracle K)
    for criterion in ['S_total', 'bic']:
        tree, k = flat_gmm_selected(X, k_grid, seed, eps, criterion, reg_covar=reg_covar)
        met = evaluate_tree(tree, X, y_fine, y_coarse, info, eps=eps)
        crit = tree_criteria(tree, X, eps=eps)
        rows.append(dict(method='flat_select_{}'.format(criterion),
                         S_induced=crit['S_total'], S_total=crit['S_total'], n_leaves=k,
                         **{k2: v for k2, v in met.items() if k2 != 'n_leaves'}))
    # oracle reference: the true tree
    truth = true_tree(info, y_fine)
    tc = tree_criteria(truth, X, eps=eps)
    tm = evaluate_tree(truth, X, y_fine, y_coarse, info, eps=eps)
    return pd.DataFrame(rows), dict(S_total=tc['S_total'], **tm), info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--eps', type=float, default=0.5)
    ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2, 3, 4])
    ap.add_argument('--overlaps', type=float, nargs='+', default=[0.0, 0.5, 0.9])
    ap.add_argument('--noise', type=float, default=0.1)
    ap.add_argument('--dim', type=int, default=32)
    ap.add_argument('--n_samples', type=int, default=2000)
    ap.add_argument('--max_depth', type=int, default=2)
    ap.add_argument('--max_children', type=int, default=4)
    ap.add_argument('--k_grid', type=int, nargs='+', default=list(range(2, 11)),
                    help='component counts the flat baselines may select from.  Extend it to '
                         'match the recursion capacity, otherwise the comparison is partly one '
                         'of capacity caps (see paper2/LOG.md round 15).')
    ap.add_argument('--reg_covar', type=float, default=1e-6,
                    help='GMM diagonal regularisation.  MUST be scale-relative: it is added '
                         'directly to the diagonal, so a fixed value is not comparable across '
                         'normalized (per-coord variance ~1/d) and raw feature spaces. '
                         'See paper2/LOG.md round 13.')
    ap.add_argument('--coarse', type=int, nargs='+', default=[2, 2, 2],
                    help='number of fine groups per coarse group (defines the true tree)')
    ap.add_argument('--equal_rank', type=int, default=None,
                    help='give every leaf the same intrinsic dimension (matched norms)')
    ap.add_argument('--normalize', action='store_true',
                    help='L2-normalize the features first (MCR^2 convention)')
    ap.add_argument('--out', default=os.path.join(HERE, 'results', 'round03'))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    k_grid = list(args.k_grid)
    rows, truth_rows = [], []
    for overlap in args.overlaps:
        for seed in args.seeds:
            df, truth, info = run_condition(overlap, args.noise, args.dim, args.n_samples,
                                            seed, args.eps, args.max_depth,
                                            args.max_children, k_grid,
                                            normalize=args.normalize,
                                            equal_rank=args.equal_rank,
                                            coarse=args.coarse,
                                            reg_covar=args.reg_covar)
            df['overlap'] = overlap
            df['seed'] = seed
            df['normalize'] = bool(args.normalize)
            df['equal_rank'] = ('var' if args.equal_rank is None else str(args.equal_rank))
            df['coarse'] = 'x'.join(map(str, args.coarse))
            df['reg_covar'] = args.reg_covar
            rows.append(df)
            truth_rows.append(dict(overlap=overlap, seed=seed,
                                   normalize=bool(args.normalize),
                                   equal_rank=('var' if args.equal_rank is None
                                               else str(args.equal_rank)), **truth))
            print('overlap {:.1f} seed {} | {}'.format(
                overlap, seed,
                {r['method']: (round(r['leaf_ari'], 3), round(r['par_ari'], 3),
                               int(r['n_leaves'])) for _, r in df.iterrows()}), flush=True)
    allr = pd.concat(rows, ignore_index=True)
    allr.to_csv(os.path.join(args.out, 'sweep.csv'), index=False)
    truthdf = pd.DataFrame(truth_rows)
    truthdf.to_csv(os.path.join(args.out, 'truth.csv'), index=False)

    keys = [c for c in ['coarse', 'equal_rank', 'normalize', 'reg_covar', 'overlap',
                        'method']
            if c in allr.columns]
    agg = (allr.groupby(keys)
              .agg(leaf_ari=('leaf_ari', 'mean'), leaf_ari_std=('leaf_ari', 'std'),
                   par_ari=('par_ari', 'mean'), par_ari_matched=('par_ari_matched', 'mean'),
                   par_acc_matched=('par_acc_matched', 'mean'),
                   parent_recovery=('parent_recovery', 'mean'),
                   n_leaves=('n_leaves', 'mean'), n_parents=('n_parents', 'mean'),
                   S_total=('S_total', 'mean'), S_induced=('S_induced', 'mean'))
              .reset_index())
    agg.to_csv(os.path.join(args.out, 'sweep_mean.csv'), index=False)

    # ---- figures -------------------------------------------------------------------
    methods = ['induce_rate', 'induce_nll', 'induce_zero', 'flat_select_S_total',
               'flat_select_bic']
    colors = {'induce_rate': '#d62728', 'induce_nll': '#1f77b4', 'induce_zero': '#7f7f7f',
              'flat_select_S_total': '#2ca02c', 'flat_select_bic': '#ff7f0e'}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), dpi=180)
    for ax, metric, lab in zip(axes, ['leaf_ari', 'par_ari'],
                               ['leaf ARI', 'coarse ARI']):
        x = np.arange(len(args.overlaps))
        w = 0.16
        for i, m in enumerate(methods):
            sub = agg[agg.method == m].set_index('overlap').reindex(args.overlaps)
            ax.bar(x + (i - 2) * w, sub[metric].values, width=w, color=colors[m],
                   label=m, yerr=sub['{}_std'.format(metric)].values
                   if '{}_std'.format(metric) in sub else None, capsize=2)
        ax.set_xticks(x)
        ax.set_xticklabels(['{:.1f}'.format(o) for o in args.overlaps])
        ax.set_xlabel('overlap (fraction of a child\'s directions shared with its parent)')
        ax.set_ylabel(lab)
        ax.set_title(lab + ' by leaf functional / baseline')
        ax.grid(alpha=0.3, axis='y')
        ax.legend(fontsize=7)
    fig.suptitle('paper 2 / round 3: model-level ablation -- same recursion, different '
                 'leaf functional', fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, 'fig_ablation.png'))
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.8, 4.6), dpi=180)
    for m in methods:
        sub = agg[agg.method == m]
        ax.scatter(sub['S_total'], sub['leaf_ari'], s=45, color=colors[m], label=m)
    ax.set_xlabel('recursive zentropy $S_z$ of the induced tree (nats)')
    ax.set_ylabel('leaf ARI')
    ax.set_title('is a smaller $S_z$ a better tree?')
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, 'fig_S_vs_quality.png'))
    plt.close(fig)

    with open(os.path.join(args.out, 'meta.json'), 'w') as f:
        json.dump(dict(args=vars(args), k_grid=k_grid), f, indent=2)

    print('\n=== mean over seeds ===')
    print(agg.to_string(index=False, float_format=lambda v: f'{v:.4f}'))
    print('\n=== oracle reference (true tree) ===')
    print(truthdf.groupby('overlap').mean(numeric_only=True).to_string(
        float_format=lambda v: f'{v:.4f}'))
    print('\nwrote results to', args.out)


if __name__ == '__main__':
    main()
