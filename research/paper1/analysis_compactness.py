"""Paper 1, round 3 analysis -- accuracy vs representation dimension (compactness).

Round 3 showed that the full per-configuration spectrum dominates the coding rate in raw
accuracy.  The rate's remaining claim is therefore *compactness*: it summarises a
configuration with K numbers instead of K*d, at a fixed accuracy cost.  This script makes
that trade-off explicit from the round-3 sweep (no new model runs).

Outputs `research/paper1/results/round03/fig_compactness.png` and
`compactness.csv` (accuracy and dimension per representation, per variant/segment length).
"""
from __future__ import annotations

import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'results', 'round03')


def main():
    agg = pd.read_csv(os.path.join(OUT, 'sweep_mean.csv'))
    agg.to_csv(os.path.join(OUT, 'compactness.csv'), index=False)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), dpi=180)
    for ax, variant in zip(axes, ['dim', 'orientation', 'scale']):
        sub = agg[agg.variant == variant]
        for rep, g in sub.groupby('representation'):
            ax.scatter(g['dim'], g['acc'], s=34, label=rep, alpha=0.85)
        ax.set_xscale('log')
        ax.set_xlabel('representation dimension')
        ax.set_ylabel('state accuracy (5-fold CV)')
        ax.set_title('variant: {}'.format(variant))
        ax.grid(alpha=0.3)
        ax.legend(fontsize=6, ncol=2, loc='lower right')
    fig.suptitle('paper 1 / round 3: accuracy vs representation size -- the rate buys '
                 'compactness, not accuracy', fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'fig_compactness.png'))
    plt.close(fig)

    # the compactness trade-off at the longest segment (best-estimated regime)
    piv = agg[agg.seg_len == 128].pivot_table(index='representation',
                                              columns='variant', values='acc')
    dims = agg.groupby('representation')['dim'].mean().rename('n_features')
    out = piv.join(dims).sort_values('n_features')
    out.to_csv(os.path.join(OUT, 'compactness_seg128.csv'))
    print(out.to_string(float_format=lambda v: f'{v:.3f}'))
    print('\nwrote', OUT)


if __name__ == '__main__':
    main()
