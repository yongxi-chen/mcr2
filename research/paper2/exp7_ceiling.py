"""Paper 2, round 13 -- is the low ceiling a conditioning artefact, and which generator
configurations are actually identifiable?

Round 12 found that on the held-out configuration
(`coarse=(3,3,2)`, `equal_rank=4`, `dim=48`, `noise=0.15`) a full-covariance GMM with the
true K *and* the true leaf centres reaches only leaf ARI 0.327.  Two questions follow, and
neither may be answered by tuning on the configuration used for a claim:

1. **Is 0.33 a conditioning artefact?**  A 48-dimensional full covariance fitted from ~375
   samples per leaf with `reg_covar=1e-6` is nearly singular.  If a larger `reg_covar`, a
   tied covariance, or a diagonal covariance raises the ceiling substantially, the ceiling
   was a fitting problem, not a separability limit.
2. **Which configurations have a high ceiling at all?**  A comparison of tree criteria is only
   meaningful on data whose leaf structure is identifiable.  This script measures the ceiling
   across a grid of generator settings so that a *new*, never-before-used configuration can be
   chosen for the independent confirmation on the basis of its ceiling alone.

The ceiling estimator is `gmm_oracle_init`: a GMM with the true number of components
initialised at the true leaf centres.  It is an upper bound on what EM-from-truth can achieve
and uses labels, so it is an **oracle diagnostic** and is never reported as a method result.

Outputs under `research/paper2/results/round13/`.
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

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common.data import hierarchical_subspaces                     # noqa: E402
from common.metrics import cluster_report                          # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))

# generator grid: (name, coarse, equal_rank, dim, noise)
GRID = [
    ('heldout-hard',   (3, 3, 2), 4, 48, 0.15),
    ('d32-n010-r3',    (3, 3, 2), 3, 32, 0.10),
    ('d32-n005-r3',    (3, 3, 2), 3, 32, 0.05),
    ('d24-n005-r3',    (3, 3, 2), 3, 24, 0.05),
    ('d24-n002-r2',    (3, 3, 2), 2, 24, 0.02),
    ('d16-n005-r2',    (3, 3, 2), 2, 16, 0.05),
    ('d32-n010-r3-6L', (2, 2, 2), 3, 32, 0.10),
]


def ceiling(X, y_fine, n_true, cov_type, reg_covar, seed):
    """Oracle ceiling: GMM with the true K, initialised at the true leaf centres."""
    cents = np.stack([X[y_fine == f].mean(0) for f in range(n_true)])
    g = GaussianMixture(n_components=n_true, covariance_type=cov_type,
                        reg_covar=reg_covar, means_init=cents,
                        random_state=seed, max_iter=300).fit(X)
    pred = g.predict(X)
    rep = cluster_report(y_fine, pred)
    return dict(leaf_ari=rep['ari'], leaf_acc=rep['acc'],
                converged=bool(g.converged_), n_iter=int(g.n_iter_))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    ap.add_argument('--n_samples', type=int, default=3000)
    ap.add_argument('--regs', type=float, nargs='+',
                    default=[1e-6, 1e-4, 1e-2, 1e-1])
    ap.add_argument('--cov_types', nargs='+', default=['full', 'tied', 'diag'])
    ap.add_argument('--out', default=os.path.join(HERE, 'results', 'round13'))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    rows = []
    for name, coarse, r, dim, noise in GRID:
        for seed in args.seeds:
            X, y_fine, y_coarse, info = hierarchical_subspaces(
                n_samples=args.n_samples, dim=dim, noise=noise, overlap=0.0, seed=seed,
                equal_rank=r, coarse=coarse)
            Xn = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-8)
            n_true = info['n_fine']
            for cov in args.cov_types:
                for reg in args.regs:
                    for space, XX in [('norm', Xn), ('raw', X)]:
                        try:
                            c = ceiling(XX, y_fine, n_true, cov, reg, seed)
                        except Exception as exc:            # singular fits, etc.
                            c = dict(leaf_ari=np.nan, leaf_acc=np.nan,
                                     converged=False, n_iter=-1)
                        rows.append(dict(config=name, coarse='x'.join(map(str, coarse)),
                                         equal_rank=r, dim=dim, noise=noise, seed=seed,
                                         cov_type=cov, reg_covar=reg, space=space,
                                         n_true_leaves=n_true, **c))
            best = max([r for r in rows if r['config'] == name and r['seed'] == seed],
                       key=lambda r: (r['leaf_ari'] if r['leaf_ari'] == r['leaf_ari'] else -1))
            print('{:16s} seed {} | best ceiling leaf ARI {:.3f} ({}, reg={}, {})'.format(
                name, seed, best['leaf_ari'], best['cov_type'], best['reg_covar'],
                best['space']), flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(args.out, 'ceiling_grid.csv'), index=False)

    agg = (df.groupby(['config', 'cov_type', 'reg_covar', 'space'])
             .agg(leaf_ari=('leaf_ari', 'mean'), leaf_std=('leaf_ari', 'std'),
                  converged=('converged', 'mean'))
             .reset_index())
    agg.to_csv(os.path.join(args.out, 'ceiling_mean.csv'), index=False)
    per_config = (df.groupby('config')
                    .agg(ceiling=('leaf_ari', 'max'), ceiling_mean=('leaf_ari', 'mean'),
                         dim=('dim', 'first'), noise=('noise', 'first'),
                         equal_rank=('equal_rank', 'first'),
                         n_true_leaves=('n_true_leaves', 'first'))
                    .reset_index())
    per_config.to_csv(os.path.join(args.out, 'ceiling_by_config.csv'), index=False)

    fig, ax = plt.subplots(figsize=(8.5, 4.6), dpi=180)
    for (cov, space), g in df.groupby(['cov_type', 'space']):
        s = g.groupby('config')['leaf_ari'].mean()
        ax.plot(range(len(s)), s.values, marker='o', ms=4,
                label='{} / {}'.format(cov, space))
    ax.set_xticks(range(len(s)))
    ax.set_xticklabels(s.index, rotation=30, ha='right', fontsize=7)
    ax.set_ylabel('oracle ceiling: leaf ARI')
    ax.set_title('paper 2 / round 13: is the low ceiling a conditioning artefact?')
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, 'fig_ceiling.png'))
    plt.close(fig)

    with open(os.path.join(args.out, 'meta.json'), 'w') as f:
        json.dump(dict(args=vars(args), grid=GRID), f, indent=2, default=str)
    print('\n=== ceiling by configuration (best over cov/reg/space) ===')
    print(per_config.to_string(index=False, float_format=lambda v: f'{v:.4f}'))
    print('\n=== hard configuration, all settings ===')
    hard = agg[agg.config == 'heldout-hard']
    print(hard.to_string(index=False, float_format=lambda v: f'{v:.4f}'))
    print('\nwrote results to', args.out)


if __name__ == '__main__':
    main()
