"""Paper 2, round 11 -- can an explicit complexity penalty stop the recursion over-splitting?

Round 10 showed that minimising the recursive coding rate ``S(root)`` is **not
self-regularising**: given the capacity, the greedy induction runs to 34-36 leaves against
8 true ones, and the over-split tree scores *lower* on ``S(root)`` than the flat baseline.
There is no term in the recursion that penalises a spurious split -- only the entropy cost of
the path, which the residual-rate gain always outruns.

This round adds the missing term in the standard minimum-description-length form.  ``S`` is a
*per-sample* description length, so the model cost of a leaf must also be per-sample:

    S(leaf) = R(Z_leaf, eps)  +  lambda * k * log(m_leaf) / m_leaf

where ``m_leaf`` is the number of samples reaching the leaf and ``k`` is the number of free
parameters needed to describe it.  Two choices of ``k`` are compared, and they are *different
model versions*:

    ``'dim'``  -- k = d, the ambient dimension (the cost of a full-covariance Gaussian)
    ``'rank'`` -- k = the participation ratio of the leaf's scatter spectrum, i.e. its
                  effective dimension (the cost of the subspace it actually occupies)

``lambda`` is swept; ``lambda = 0`` recovers round 10 exactly and is the control.

Outputs under `research/paper2/results/round11/`.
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

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common.data import hierarchical_subspaces                     # noqa: E402
from common.rate import coding_rate                                # noqa: E402
from exp1_hierarchy_recovery import evaluate_tree, flat_tree_from_labels  # noqa: E402
from exp3_model_ablation import (flat_gmm_selected, induce_tree, leaf_nll,  # noqa: E402
                                 leaf_rate, leaf_zero)

HERE = os.path.dirname(os.path.abspath(__file__))


def participation_rank(Z):
    """Effective dimension of a leaf: participation ratio of its scatter spectrum."""
    Z = np.asarray(Z, dtype=np.float64)
    if Z.shape[0] < 2:
        return 0.0
    ev = np.maximum(np.linalg.eigvalsh(Z.T @ Z), 0.0)
    s = ev.sum()
    if s <= 0:
        return 0.0
    p = ev / s
    return float(1.0 / np.sum(p ** 2))


def make_leaf_mdl(lam, k_kind):
    """Return a leaf functional with an explicit per-sample model-cost penalty."""
    def fn(Z, eps):
        m = np.asarray(Z).shape[0]
        if m < 2:
            return 0.0
        k = float(np.asarray(Z).shape[1]) if k_kind == 'dim' else participation_rank(Z)
        return leaf_rate(Z, eps) + lam * k * np.log(max(m, 2)) / m
    return fn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--eps', type=float, default=0.5)
    ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2, 3, 4])
    ap.add_argument('--overlaps', type=float, nargs='+', default=[0.0, 0.4])
    ap.add_argument('--noise', type=float, default=0.15)
    ap.add_argument('--dim', type=int, default=48)
    ap.add_argument('--n_samples', type=int, default=3000)
    ap.add_argument('--equal_rank', type=int, default=4)
    ap.add_argument('--coarse', type=int, nargs='+', default=[3, 3, 2])
    ap.add_argument('--max_depth', type=int, default=3)
    ap.add_argument('--max_children', type=int, default=4)
    ap.add_argument('--lams', type=float, nargs='+',
                    default=[0.0, 1e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0])
    ap.add_argument('--k_kinds', nargs='+', default=['dim', 'rank'])
    ap.add_argument('--k_grid', type=int, nargs='+', default=list(range(2, 11)))
    ap.add_argument('--out', default=os.path.join(HERE, 'results', 'round11'))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    rows = []
    for overlap in args.overlaps:
        for seed in args.seeds:
            X, y_fine, y_coarse, info = hierarchical_subspaces(
                n_samples=args.n_samples, dim=args.dim, noise=args.noise,
                overlap=overlap, seed=seed, equal_rank=args.equal_rank,
                coarse=tuple(args.coarse))
            X = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-8)
            n_true = info['n_fine']

            def record(method, tree, **extra):
                met = evaluate_tree(tree, X, y_fine, y_coarse, info, eps=args.eps)
                rows.append(dict(overlap=overlap, seed=seed, method=method,
                                 leaf_ari=met['leaf_ari'], par_ari=met['par_ari'],
                                 par_ari_matched=met['par_ari_matched'],
                                 n_leaves=n_leaves_(tree), n_parents=met['n_parents'],
                                 parent_recovery=met['parent_recovery'],
                                 n_true=n_true, **extra))

            for k_kind in args.k_kinds:
                for lam in args.lams:
                    fn = make_leaf_mdl(lam, k_kind) if lam > 0 else leaf_rate
                    tree, _ = induce_tree(X, np.arange(len(X)), 0, args.max_depth,
                                          args.max_children, fn, args.eps, seed)
                    record('mdl_{}_lam{}'.format(k_kind, lam), tree,
                           k_kind=k_kind, lam=lam)
            # controls: the unregularised recursion and the flat baselines
            tree, _ = induce_tree(X, np.arange(len(X)), 0, args.max_depth,
                                  args.max_children, leaf_nll, args.eps, seed)
            record('induce_nll', tree, k_kind=None, lam=np.nan)
            tree, _ = induce_tree(X, np.arange(len(X)), 0, args.max_depth,
                                  args.max_children, leaf_zero, args.eps, seed)
            record('induce_zero', tree, k_kind=None, lam=np.nan)
            for crit in ['S_total', 'bic']:
                tree, k = flat_gmm_selected(X, args.k_grid, seed, args.eps, crit)
                record('flat_select_{}'.format(crit), tree, k_kind=None, lam=np.nan)
            print('overlap {:.1f} seed {} | {}'.format(
                overlap, seed,
                {r['method']: (round(r['leaf_ari'], 3), int(r['n_leaves']))
                 for r in rows if r['overlap'] == overlap and r['seed'] == seed}),
                flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(args.out, 'sweep.csv'), index=False)
    agg = (df.groupby(['overlap', 'k_kind', 'lam', 'method'])
             .agg(leaf_ari=('leaf_ari', 'mean'), leaf_std=('leaf_ari', 'std'),
                  par_ari_matched=('par_ari_matched', 'mean'),
                  n_leaves=('n_leaves', 'mean'), n_parents=('n_parents', 'mean'),
                  parent_recovery=('parent_recovery', 'mean'))
             .reset_index())
    agg.to_csv(os.path.join(args.out, 'sweep_mean.csv'), index=False)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), dpi=180)
    for j, overlap in enumerate(args.overlaps):
        ax = axes[0]
        for k_kind in args.k_kinds:
            s = agg[(agg['overlap'] == overlap) & (agg['k_kind'] == k_kind)].sort_values('lam')
            if len(s) == 0:
                continue
            ax.errorbar(s['lam'], s['leaf_ari'], yerr=s['leaf_std'], marker='o', ms=5,
                        capsize=3, label='overlap {} / k={}'.format(overlap, k_kind))
        ax.set_xscale('symlog', linthresh=1e-3)
        ax.set_xlabel(r'MDL penalty weight $\lambda$')
        ax.set_ylabel('leaf ARI')
        ax.set_title('leaf ARI vs complexity penalty')
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
        ax = axes[1]
        for k_kind in args.k_kinds:
            s = agg[(agg['overlap'] == overlap) & (agg['k_kind'] == k_kind)].sort_values('lam')
            if len(s) == 0:
                continue
            ax.errorbar(s['lam'], s['n_leaves'], marker='o', ms=5,
                        label='overlap {} / k={}'.format(overlap, k_kind))
        ax.set_xscale('symlog', linthresh=1e-3)
        ax.set_yscale('log')
        ax.set_xlabel(r'MDL penalty weight $\lambda$')
        ax.set_ylabel('number of induced leaves')
        ax.axhline(8, color='k', ls=':', lw=1, label='true #leaves = 8')
        ax.set_title('induced leaves vs complexity penalty')
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    fig.suptitle('paper 2 / round 11: an explicit MDL penalty on the recursive coding rate',
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, 'fig_mdl.png'))
    plt.close(fig)

    with open(os.path.join(args.out, 'meta.json'), 'w') as f:
        json.dump(dict(args=vars(args)), f, indent=2)
    print('\n=== mean over seeds ===')
    print(agg.to_string(index=False, float_format=lambda v: f'{v:.4f}'))
    print('\nwrote results to', args.out)


def n_leaves_(tree):
    from common.hierarchy import n_leaves
    return n_leaves(tree)


if __name__ == '__main__':
    main()
