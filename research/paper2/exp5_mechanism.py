"""Paper 2, round 5 -- dose-response: does MCR^2 compression destroy the residual rate that
the recursive zentropy reads?

Round 4 found that a task-adapted MCR^2 makes the induced tree much worse, and that the
oracle-partition and low-lr controls rule out "the alternation" and "an instability".  The
proposed mechanism is a *tension between two objectives*:

    MCR^2 compression drives the within-class rate toward zero;
    the recursive zentropy uses exactly that within-leaf residual rate to decide where to
    stop splitting.

That is a causal claim, and round 4 did not test it.  This round does, in two ways.

1. **Dose-response.** Train with the TRUE leaf labels (oracle partition, so no clustering
   feedback) for a swept number of steps, and record, at every dose, both the induced
   tree's quality *and* the mean within-leaf coding rate.  If the mechanism is right,
   leaf ARI should degrade monotonically with the within-leaf rate.

2. **A smarter objective.** Train with a *hierarchical* MCR^2 loss -- rate reduction at
   every level of the tree simultaneously, built by summing the repository's own
   ``MaximalCodingRateReduction`` over levels so the convention is identical.  If the
   hierarchical objective avoids the collapse, round 4's result was an artefact of using a
   flat membership matrix; if it collapses too, the tension is structural.

Both are oracle-partition experiments: the partition is given, so any degradation is
attributable to the feature learning alone.

Outputs under `research/paper2/results/round05/`.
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
import torch
import torch.nn as nn

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from loss import MaximalCodingRateReduction                            # noqa: E402
from common.data import hierarchical_subspaces                         # noqa: E402
from common.hierarchy import leaf_labels, n_leaves                     # noqa: E402
from common.rate import coding_rate                                    # noqa: E402
from exp1_hierarchy_recovery import evaluate_tree                      # noqa: E402
from exp3_model_ablation import induce_tree, leaf_rate                 # noqa: E402
from exp4_mcr2_baseline import Encoder                                 # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


def l2norm(Z):
    """L2-normalize the rows of a feature matrix (what the MCR^2 networks output)."""
    Z = np.asarray(Z, dtype=np.float64)
    return Z / np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-8)


def mean_leaf_rate(Z, labels, eps):
    """Mean within-leaf coding rate -- the quantity the recursion reads."""
    return float(np.mean([coding_rate(Z[labels == k], eps=eps)
                          for k in np.unique(labels) if (labels == k).sum() >= 2]))


def train_oracle(X, level_labels, steps, lr, seed, eps, device, gam1=1.0, gam2=1.0,
                 objective='mcr2'):
    """Train the encoder with a chosen objective built from the repository's own
    ``MaximalCodingRateReduction`` (uncentered, eps = eps^2, gam1 = gam2 = 1).

    objective:
        ``'mcr2'``          -- -R(Z) + sum_levels sum_j p_j R(Z_j)   (rate reduction)
        ``'expand_only'``   -- -R(Z)                                  (no partition)
        ``'compress_only'`` -- sum_levels sum_j p_j R(Z_j)            (no expansion)
    """
    torch.manual_seed(seed)
    enc = Encoder(X.shape[1], d_out=32).to(device)
    opt = torch.optim.SGD(enc.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4)
    crit = MaximalCodingRateReduction(gam1=gam1, gam2=gam2, eps=eps, device=device)
    Xt = torch.tensor(X, dtype=torch.float32, device=device)
    Ys = [torch.tensor(y, dtype=torch.long, device=device) for y in level_labels]
    hist = []
    for step in range(steps):
        enc.train()
        opt.zero_grad()
        Z = enc(Xt)
        if objective == 'expand_only':
            loss = -crit.compute_discrimn_loss_empirical(Z.T)
        else:
            loss = 0.0
            if objective in ('mcr2', 'expand_only'):
                loss = loss - gam2 * crit.compute_discrimn_loss_empirical(Z.T)
            for Y in Ys:
                l, _, _ = crit(Z, Y, num_classes=int(Y.max()) + 1)
                # l = -gam2*R + Rc ; strip the expansion part if we only want compression
                R = crit.compute_discrimn_loss_empirical(Z.T)
                loss = loss + (l + gam2 * R)
        loss.backward()
        opt.step()
        if step % max(steps // 4, 1) == 0:
            hist.append(float(loss.item()))
    enc.eval()
    with torch.no_grad():
        Zf = enc(Xt).cpu().numpy()
    return Zf, hist


def effective_rank(Z, eps):
    """Number of eigenvalues of ZZ^T that carry a meaningful share of the log-det."""
    Z = np.asarray(Z, dtype=np.float64)
    if Z.shape[0] < 2:
        return 0.0
    scatter = Z.T @ Z
    ev = np.maximum(np.linalg.eigvalsh(scatter), 0.0)[::-1]
    contrib = 0.5 * np.log1p(Z.shape[1] / (Z.shape[0] * eps) * ev)
    total = contrib.sum()
    if total <= 0:
        return 0.0
    return float(np.exp(-np.sum((contrib / total) * np.log(np.maximum(contrib / total, 1e-12)))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--eps', type=float, default=0.5)
    ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1])
    ap.add_argument('--overlaps', type=float, nargs='+', default=[0.0, 0.5])
    ap.add_argument('--noise', type=float, default=0.1)
    ap.add_argument('--dim', type=int, default=32)
    ap.add_argument('--n_samples', type=int, default=2000)
    ap.add_argument('--step_grid', type=int, nargs='+',
                    default=[0, 5, 10, 20, 40, 80, 160])
    ap.add_argument('--lr', type=float, default=0.01)
    ap.add_argument('--objectives', nargs='+',
                    default=['mcr2', 'expand_only', 'compress_only'])
    ap.add_argument('--max_depth', type=int, default=2)
    ap.add_argument('--max_children', type=int, default=4)
    ap.add_argument('--out', default=os.path.join(HERE, 'results', 'round05'))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    device = 'cpu'
    torch.set_num_threads(2)

    rows = []
    for overlap in args.overlaps:
        for seed in args.seeds:
            X, y_fine, y_coarse, info = hierarchical_subspaces(
                n_samples=args.n_samples, dim=args.dim, noise=args.noise,
                overlap=overlap, seed=seed)
            for mode in ['flat', 'hier']:
                levels = [y_fine] if mode == 'flat' else [y_coarse, y_fine]
                for objective in args.objectives:
                    if objective == 'expand_only' and mode == 'hier':
                        continue      # expansion needs no partition: identical to 'flat'
                    for steps in args.step_grid:
                        if steps == 0:
                            # the encoder outputs L2-normalized features, so the
                            # zero-training baseline must be normalized too: comparing a
                            # normalized feature space against an unnormalized one would
                            # mix two coding-rate conventions.
                            Z = l2norm(X)
                            hist = []
                        else:
                            Z, hist = train_oracle(X, levels, steps, args.lr, seed,
                                                   args.eps, device,
                                                   objective=objective)
                        tree, S = induce_tree(Z, np.arange(len(Z)), 0, args.max_depth,
                                              args.max_children, leaf_rate, args.eps, seed)
                        met = evaluate_tree(tree, Z, y_fine, y_coarse, info, eps=args.eps)
                        lab = leaf_labels(tree, len(Z))
                        rows.append(dict(overlap=overlap, seed=seed, mode=mode,
                                         objective=objective, steps=steps,
                                         leaf_ari=met['leaf_ari'], par_ari=met['par_ari'],
                                         parent_recovery=met['parent_recovery'],
                                         n_leaves=n_leaves(tree),
                                         S_total=_S(tree, Z, args.eps),
                                         mean_leaf_rate=mean_leaf_rate(Z, lab, args.eps),
                                         expansion_rate=coding_rate(Z, eps=args.eps),
                                         eff_rank=effective_rank(Z, args.eps),
                                         loss=float(np.mean(hist)) if hist else np.nan))
                        print('overlap {:.1f} seed {} {:5s}/{:12s} steps {:4d} | '
                              'leaf {:.3f} coarse {:.3f} leaves {:2d} S {:6.3f} '
                              'meanLeafRate {:6.3f} expansion {:7.3f} effRank {:5.1f}'.format(
                                  overlap, seed, mode, objective, steps, met['leaf_ari'],
                                  met['par_ari'], n_leaves(tree), rows[-1]['S_total'],
                                  rows[-1]['mean_leaf_rate'], rows[-1]['expansion_rate'],
                                  rows[-1]['eff_rank']), flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(args.out, 'dose.csv'), index=False)
    agg = (df.groupby(['overlap', 'mode', 'objective', 'steps'])
             .agg(leaf_ari=('leaf_ari', 'mean'), leaf_ari_std=('leaf_ari', 'std'),
                  par_ari=('par_ari', 'mean'), n_leaves=('n_leaves', 'mean'),
                  S_total=('S_total', 'mean'), mean_leaf_rate=('mean_leaf_rate', 'mean'),
                  expansion_rate=('expansion_rate', 'mean'), eff_rank=('eff_rank', 'mean'))
             .reset_index())
    agg.to_csv(os.path.join(args.out, 'dose_mean.csv'), index=False)

    # ---- figures -------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.4), dpi=180)
    ocolors = {'mcr2': '#d62728', 'expand_only': '#2ca02c', 'compress_only': '#1f77b4'}
    ostyles = {'flat': '-', 'hier': '--'}
    for j, overlap in enumerate(args.overlaps):
        for i, (metric, lab) in enumerate([('leaf_ari', 'leaf ARI'),
                                           ('mean_leaf_rate', 'mean within-leaf rate')]):
            ax = axes[i][j]
            for mode in ['flat', 'hier']:
                for objective in args.objectives:
                    if objective == 'expand_only' and mode == 'hier':
                        continue
                    s = agg[(agg['overlap'] == overlap) & (agg['mode'] == mode)
                            & (agg['objective'] == objective)].sort_values('steps')
                    if len(s) == 0:
                        continue
                    ax.errorbar(s['steps'], s[metric],
                                yerr=s['{}_std'.format(metric)].values
                                if '{}_std'.format(metric) in s else None,
                                marker='o', ms=5, capsize=3,
                                color=ocolors.get(objective),
                                ls=ostyles[mode],
                                label='{} / {}'.format(objective, mode))
            ax.set_xscale('symlog', linthresh=5)
            ax.set_xlabel('training steps (oracle partition)')
            ax.set_ylabel(lab)
            ax.set_title('overlap = {} -- {}'.format(overlap, lab))
            ax.grid(alpha=0.3)
            ax.legend(fontsize=7)
    fig.suptitle('paper 2 / round 5: dose-response of the MCR$^2$ / recursive-zentropy '
                 'tension', fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, 'fig_dose.png'))
    plt.close(fig)

    # mechanism scatter: leaf ARI vs mean within-leaf rate, all cells
    fig, ax = plt.subplots(figsize=(6.8, 4.8), dpi=180)
    for objective in args.objectives:
        for mode in ['flat', 'hier']:
            s = df[(df['objective'] == objective) & (df['mode'] == mode)]
            if len(s) == 0:
                continue
            ax.scatter(s['mean_leaf_rate'], s['leaf_ari'], s=42,
                       color=ocolors.get(objective), marker='o' if mode == 'flat' else '^',
                       label='{} / {}'.format(objective, mode), alpha=0.85)
    ax.set_xlabel('mean within-leaf coding rate (nats)')
    ax.set_ylabel('leaf ARI of the induced tree')
    ax.set_title('does compressing the leaves destroy the tree?')
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, 'fig_mechanism.png'))
    plt.close(fig)

    with open(os.path.join(args.out, 'meta.json'), 'w') as f:
        json.dump(dict(args=vars(args)), f, indent=2)

    print('\n=== mean over seeds ===')
    print(agg.to_string(index=False, float_format=lambda v: f'{v:.4f}'))
    # correlation between the mechanism variable and the outcome
    for objective in args.objectives:
        for mode in ['flat', 'hier']:
            s = df[(df['objective'] == objective) & (df['mode'] == mode)]
            if len(s) > 3:
                r = np.corrcoef(s['mean_leaf_rate'], s['leaf_ari'])[0, 1]
                print('corr(mean within-leaf rate, leaf ARI) {} / {}: {:.3f}'.format(
                    objective, mode, r))
    print('\nwrote results to', args.out)


def _S(tree, X, eps):
    from exp1_hierarchy_recovery import tree_criteria
    return tree_criteria(tree, X, eps=eps)['S_total']


if __name__ == '__main__':
    main()
