"""Paper 2, round 17 -- is `eps` the same knob as the MDL penalty?

Rounds 10-11 and the round-3 leaf-functional ablation together suggest one mechanism rather
than three separate facts:

* the recursion with an **unregularised** Gaussian log-volume leaf over-splits to 64 leaves
  (`induce_nll`, leaf ARI ~0.20);
* the recursion with the **coding rate** leaf stops at ~4 leaves (leaf ARI ~0.42);
* adding an explicit MDL penalty `lambda * k * log(m)/m` to the coding-rate leaf shrinks the
  tree monotonically as `lambda` grows (round 11).

The coding rate is `R(Z, eps) = 0.5 * logdet(I + p/(m*eps) * Z Z^T)`.  The `I + .` term *is* a
regulariser, and `eps` controls its strength: as `eps -> 0` the scatter term dominates and
`R -> 0.5 logdet(ZZ^T) + const`, i.e. the coding rate degenerates into the unregularised
log-volume that over-splits; as `eps -> inf` the rate collapses toward 0 for every leaf and no
split is ever justified.  If that reading is right, sweeping `eps` should trace the *same*
curve as sweeping the MDL `lambda`, and the two are parameterisations of one regularisation.

This round tests that directly.  `eps` is swept over four decades on the round-14/15
configuration, with the MDL `lambda` held at 0, and the induced tree size and leaf ARI are
recorded at every value.  The `induce_nll` control is included as the `eps -> 0` limit.

Outputs under `research/paper2/results/round17/`.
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
from common.hierarchy import n_leaves                              # noqa: E402
from common.rate import coding_rate                                # noqa: E402
from exp1_hierarchy_recovery import evaluate_tree                  # noqa: E402
from exp3_model_ablation import (flat_gmm_selected, induce_tree,   # noqa: E402
                                 leaf_nll, leaf_rate)

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    ap.add_argument('--overlaps', type=float, nargs='+', default=[0.0, 0.5])
    ap.add_argument('--noise', type=float, default=0.1)
    ap.add_argument('--dim', type=int, default=32)
    ap.add_argument('--n_samples', type=int, default=3000)
    ap.add_argument('--equal_rank', type=int, default=3)
    ap.add_argument('--coarse', type=int, nargs='+', default=[3, 3, 2])
    ap.add_argument('--max_depth', type=int, default=2)
    ap.add_argument('--max_children', type=int, default=4)
    ap.add_argument('--reg_covar', type=float, default=1e-3)
    ap.add_argument('--epss', type=float, nargs='+',
                    default=[1e-4, 1e-3, 1e-2, 1e-1, 0.5, 1.0, 5.0, 20.0, 100.0])
    ap.add_argument('--k_grid', type=int, nargs='+', default=list(range(2, 11)))
    ap.add_argument('--out', default=os.path.join(HERE, 'results', 'round17'))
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

            def record(method, tree, eps):
                met = evaluate_tree(tree, X, y_fine, y_coarse, info, eps=eps)
                rows.append(dict(overlap=overlap, seed=seed, method=method, eps=eps,
                                 leaf_ari=met['leaf_ari'], par_ari=met['par_ari'],
                                 par_ari_matched=met['par_ari_matched'],
                                 n_leaves=n_leaves(tree),
                                 n_parents=met['n_parents'],
                                 parent_recovery=met['parent_recovery'], n_true=n_true))

            for eps in args.epss:
                tree, _ = induce_tree(X, np.arange(len(X)), 0, args.max_depth,
                                      args.max_children, leaf_rate, eps, seed,
                                      reg_covar=args.reg_covar)
                record('induce_rate', tree, eps)
            # the eps -> 0 limit: unregularised Gaussian log-volume
            tree, _ = induce_tree(X, np.arange(len(X)), 0, args.max_depth,
                                  args.max_children, leaf_nll, 0.5, seed,
                                  reg_covar=args.reg_covar)
            record('induce_nll_limit', tree, np.nan)
            # flat baselines at the paper's eps, for reference
            for crit in ['S_total', 'bic']:
                tree, _ = flat_gmm_selected(X, args.k_grid, seed, 0.5, crit,
                                            reg_covar=args.reg_covar)
                record('flat_select_{}'.format(crit), tree, 0.5)
            print('overlap {:.1f} seed {} | {}'.format(
                overlap, seed,
                {r['method'] + ('' if r['eps'] != r['eps'] else '/{}'.format(r['eps'])):
                 (round(r['leaf_ari'], 3), int(r['n_leaves']))
                 for r in rows if r['overlap'] == overlap and r['seed'] == seed}),
                flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(args.out, 'sweep.csv'), index=False)
    agg = (df.groupby(['overlap', 'method', 'eps'], dropna=False)
             .agg(leaf_ari=('leaf_ari', 'mean'), leaf_std=('leaf_ari', 'std'),
                  par_ari_matched=('par_ari_matched', 'mean'),
                  n_leaves=('n_leaves', 'mean'), parent_recovery=('parent_recovery', 'mean'))
             .reset_index())
    agg.to_csv(os.path.join(args.out, 'sweep_mean.csv'), index=False)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), dpi=180)
    for j, overlap in enumerate(args.overlaps):
        sub = agg[(agg['overlap'] == overlap) & (agg['method'] == 'induce_rate')]
        sub = sub[sub['eps'] == sub['eps']].sort_values('eps')
        axes[0].errorbar(sub['eps'], sub['leaf_ari'], yerr=sub['leaf_std'], marker='o',
                         ms=5, capsize=3, label='overlap {}'.format(overlap))
        axes[1].plot(sub['eps'], sub['n_leaves'], marker='o', ms=5,
                     label='overlap {}'.format(overlap))
        lim = agg[(agg['overlap'] == overlap) & (agg['method'] == 'induce_nll_limit')]
        if len(lim):
            axes[0].axhline(lim['leaf_ari'].mean(), color='k', ls=':', lw=1,
                            label='nll limit (eps->0)' if j == 0 else None)
            axes[1].axhline(lim['n_leaves'].mean(), color='k', ls=':', lw=1)
    axes[0].set_xscale('log')
    axes[0].set_xlabel(r'$\epsilon$  (the $\epsilon^2$ of MCR$^2$)')
    axes[0].set_ylabel('leaf ARI of the induced tree')
    axes[0].set_title('leaf ARI vs the coding-rate regularisation')
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    axes[1].set_xscale('log')
    axes[1].set_yscale('log')
    axes[1].set_xlabel(r'$\epsilon$')
    axes[1].set_ylabel('induced leaves')
    axes[1].axhline(8, color='r', ls='--', lw=1, label='true #leaves = 8')
    axes[1].set_title('induced leaves vs the coding-rate regularisation')
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=8)
    fig.suptitle('paper 2 / round 17: is $\\epsilon$ the same knob as the MDL penalty?',
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, 'fig_epsilon.png'))
    plt.close(fig)

    with open(os.path.join(args.out, 'meta.json'), 'w') as f:
        json.dump(dict(args=vars(args)), f, indent=2)
    print('\n=== mean over seeds ===')
    print(agg.to_string(index=False, float_format=lambda v: f'{v:.4f}'))
    print('\nwrote results to', args.out)


if __name__ == '__main__':
    main()
