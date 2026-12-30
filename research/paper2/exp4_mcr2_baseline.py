"""Paper 2, round 4 -- task-adapted MCR^2 baseline: does learning the features with rate
reduction make the hierarchical configuration tree better?

Round 3 established that the coding rate is load-bearing *inside* the recursion.  The
protocol also asks for a **task-adapted MCR^2** baseline, i.e. a method that learns the
feature space with maximal coding rate reduction and only then induces the tree.  This
round adds that baseline and two controls, so that any improvement can be attributed to the
rate-reduction objective rather than to "some feature learning happened".

Method (alternating, transductive):
    repeat:
        E-step: induce the tree on the current features with leaf_fn in {rate, nll}
        M-step: train the encoder with the MCR^2 rate-reduction loss, using the current
                leaf labels as the membership matrix Pi (the repository's own
                ``loss.MaximalCodingRateReduction``, so the coding-rate convention is
                identical to the rest of this repository: uncentered, eps = eps^2 = 0.5,
                gam1 = gam2 = 1).

Methods compared on the same data and the same evaluation:
    ``raw_rate``        induce on the raw features, leaf_fn = rate      (round 3 baseline)
    ``mcr2_rate``       alternate MCR^2 training with leaf_fn = rate
    ``mcr2_nll``        alternate MCR^2 training with leaf_fn = nll     (control: learning
                        without the coding rate inside the recursion)
    ``random_proj``     induce on a fixed random projection of the raw features
                        (control: any dimensionality change helps?)

Outputs under `research/paper2/results/round04/`.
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
from common.hierarchy import branching, depth, n_leaves               # noqa: E402
from exp1_hierarchy_recovery import evaluate_tree, true_tree           # noqa: E402
from exp3_model_ablation import induce_tree, leaf_nll, leaf_rate       # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


class Encoder(nn.Module):
    """Small MLP with an L2-normalized output, as in the MCR^2 networks."""

    def __init__(self, d_in, d_hid=64, d_out=32):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, d_hid), nn.ReLU(),
                                 nn.Linear(d_hid, d_out))

    def forward(self, x):
        z = self.net(x)
        return z / torch.clamp(z.norm(dim=1, keepdim=True), min=1e-8)


def train_encoder(X, labels, d_out, steps, lr, seed, eps, gam1, gam2, device):
    """Train the encoder with the repository's MCR^2 loss and the given partition."""
    torch.manual_seed(seed)
    enc = Encoder(X.shape[1], d_out=d_out).to(device)
    opt = torch.optim.SGD(enc.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4)
    crit = MaximalCodingRateReduction(gam1=gam1, gam2=gam2, eps=eps, device=device)
    Xt = torch.tensor(X, dtype=torch.float32, device=device)
    Yt = torch.tensor(labels, dtype=torch.long, device=device)
    k = int(labels.max()) + 1
    hist = []
    for step in range(steps):
        enc.train()
        opt.zero_grad()
        Z = enc(Xt)                       # (m, d_out)
        loss, _, _ = crit(Z, Yt, num_classes=k)
        loss.backward()
        opt.step()
        if step % max(steps // 5, 1) == 0:
            hist.append(float(loss.item()))
    enc.eval()
    with torch.no_grad():
        Zf = enc(Xt).cpu().numpy()
    return Zf, hist


def run_method(method, X, y_fine, y_coarse, info, seed, eps, rounds, steps, lr, d_out,
               max_depth, max_children, device):
    """Return the final tree, its metrics and the leaf labels per round."""
    rng = np.random.default_rng(seed)
    if method == 'raw_rate':
        tree, _ = induce_tree(X, np.arange(len(X)), 0, max_depth, max_children,
                              leaf_rate, eps, seed)
        met = evaluate_tree(tree, X, y_fine, y_coarse, info, eps=eps)
        met['S_total'] = _S(tree, X, eps)
        met['n_leaves'] = n_leaves(tree)
        return tree, met, []
    if method == 'random_proj':
        P = rng.normal(size=(X.shape[1], d_out))
        Z = X @ P
        Z = Z / np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-8)
        tree, _ = induce_tree(Z, np.arange(len(Z)), 0, max_depth, max_children,
                              leaf_rate, eps, seed)
        met = evaluate_tree(tree, Z, y_fine, y_coarse, info, eps=eps)
        met['S_total'] = _S(tree, Z, eps)
        met['n_leaves'] = n_leaves(tree)
        return tree, met, []
    if method in ('mcr2_oracle', 'mcr2_oracle_lowlr'):
        # oracle control: train with the TRUE leaf labels (perfect partition), then induce.
        # if this also destroys the tree, the problem is the encoder/objective, not the
        # alternation between clustering and training.
        lr2 = 0.001 if method == 'mcr2_oracle_lowlr' else lr
        Z, hist = train_encoder(X, y_fine, d_out, steps * rounds, lr2, seed, eps, 1.0, 1.0,
                                device)
        tree, S = induce_tree(Z, np.arange(len(Z)), 0, max_depth, max_children,
                              leaf_rate, eps, seed)
        met = evaluate_tree(tree, Z, y_fine, y_coarse, info, eps=eps)
        met['S_total'] = _S(tree, Z, eps)
        met['n_leaves'] = n_leaves(tree)
        return tree, met, []
    # alternating methods
    leaf_fn = leaf_rate if method == 'mcr2_rate' else leaf_nll
    Z = X.copy()
    tree, per_round = None, []
    for r in range(rounds):
        tree, S = induce_tree(Z, np.arange(len(Z)), 0, max_depth, max_children,
                              leaf_fn, eps, seed)
        labels = _leaf_labels(tree, len(Z))
        met = evaluate_tree(tree, Z, y_fine, y_coarse, info, eps=eps)
        met.update(round=r, n_leaves=n_leaves(tree), S_total=_S(tree, Z, eps),
                   loss=float(np.mean(labels)))
        per_round.append(met)
        Z, hist = train_encoder(Z, labels, d_out, steps, lr, seed + r, eps, 1.0, 1.0,
                                device)
    tree, S = induce_tree(Z, np.arange(len(Z)), 0, max_depth, max_children, leaf_fn,
                          eps, seed)
    met = evaluate_tree(tree, Z, y_fine, y_coarse, info, eps=eps)
    met['S_total'] = _S(tree, Z, eps)
    met['n_leaves'] = n_leaves(tree)
    return tree, met, per_round


def _leaf_labels(tree, n):
    from common.hierarchy import leaf_labels
    return leaf_labels(tree, n)


def _S(tree, X, eps):
    from exp1_hierarchy_recovery import tree_criteria
    return tree_criteria(tree, X, eps=eps)['S_total']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--eps', type=float, default=0.5)
    ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    ap.add_argument('--overlaps', type=float, nargs='+', default=[0.0, 0.5])
    ap.add_argument('--noise', type=float, default=0.1)
    ap.add_argument('--dim', type=int, default=32)
    ap.add_argument('--n_samples', type=int, default=2000)
    ap.add_argument('--rounds', type=int, default=3)
    ap.add_argument('--steps', type=int, default=60)
    ap.add_argument('--lr', type=float, default=0.01)
    ap.add_argument('--d_out', type=int, default=32)
    ap.add_argument('--max_depth', type=int, default=2)
    ap.add_argument('--max_children', type=int, default=4)
    ap.add_argument('--out', default=os.path.join(HERE, 'results', 'round04'))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    device = 'cpu'
    torch.set_num_threads(2)

    methods = ['raw_rate', 'mcr2_rate', 'mcr2_nll', 'random_proj', 'mcr2_oracle',
               'mcr2_oracle_lowlr']
    rows, round_rows = [], []
    for overlap in args.overlaps:
        for seed in args.seeds:
            X, y_fine, y_coarse, info = hierarchical_subspaces(
                n_samples=args.n_samples, dim=args.dim, noise=args.noise,
                overlap=overlap, seed=seed)
            for m in methods:
                tree, met, per_round = run_method(
                    m, X, y_fine, y_coarse, info, seed, args.eps, args.rounds,
                    args.steps, args.lr, args.d_out, args.max_depth, args.max_children,
                    device)
                rows.append(dict(overlap=overlap, seed=seed, method=m, **met))
                for pr in per_round:
                    round_rows.append(dict(overlap=overlap, seed=seed, method=m, **pr))
                print('overlap {:.1f} seed {} {:12s} | leaf {:.3f} coarse {:.3f} '
                      'parent {:.3f} leaves {}'.format(
                          overlap, seed, m, met['leaf_ari'], met['par_ari'],
                          met['parent_recovery'], met['n_leaves']), flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(args.out, 'sweep.csv'), index=False)
    pd.DataFrame(round_rows).to_csv(os.path.join(args.out, 'rounds.csv'), index=False)
    agg = (df.groupby(['overlap', 'method'])
             .agg(leaf_ari=('leaf_ari', 'mean'), leaf_ari_std=('leaf_ari', 'std'),
                  par_ari=('par_ari', 'mean'), parent_recovery=('parent_recovery', 'mean'),
                  n_leaves=('n_leaves', 'mean'), S_total=('S_total', 'mean'))
             .reset_index())
    agg.to_csv(os.path.join(args.out, 'sweep_mean.csv'), index=False)

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=180)
    colors = {'raw_rate': '#d62728', 'mcr2_rate': '#1f77b4', 'mcr2_nll': '#7f7f7f',
              'random_proj': '#2ca02c', 'mcr2_oracle': '#9467bd',
              'mcr2_oracle_lowlr': '#8c564b'}
    x = np.arange(len(args.overlaps)); w = 0.13
    for ax, metric, lab in zip(axes, ['leaf_ari', 'par_ari'],
                               ['leaf ARI', 'coarse ARI']):
        for i, m in enumerate(methods):
            sub = agg[agg.method == m].set_index('overlap').reindex(args.overlaps)
            ax.bar(x + (i - (len(methods) - 1) / 2) * w, sub[metric].values, width=w,
                   color=colors[m],
                   label=m, yerr=sub['{}_std'.format(metric)].values
                   if '{}_std'.format(metric) in sub else None, capsize=2)
        ax.set_xticks(x); ax.set_xticklabels(['{:.1f}'.format(o) for o in args.overlaps])
        ax.set_xlabel('overlap')
        ax.set_ylabel(lab)
        ax.set_title(lab + ' by method')
        ax.grid(alpha=0.3, axis='y')
        ax.legend(fontsize=7)
    fig.suptitle('paper 2 / round 4: task-adapted MCR$^2$ vs raw features vs controls',
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, 'fig_mcr2.png'))
    plt.close(fig)

    with open(os.path.join(args.out, 'meta.json'), 'w') as f:
        json.dump(dict(args=vars(args), methods=methods), f, indent=2)
    print('\n=== mean over seeds ===')
    print(agg.to_string(index=False, float_format=lambda v: f'{v:.4f}'))
    print('\nwrote results to', args.out)


if __name__ == '__main__':
    main()
