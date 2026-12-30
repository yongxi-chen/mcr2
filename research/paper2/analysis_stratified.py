"""Paper 2, round 14 next action (3) -- leaf ARI stratified by induced leaf count.

When methods induce different numbers of leaves, a raw leaf-ARI comparison is
confounded: on data whose leaf structure is only partly identifiable, ARI rewards the
*coarse* grouping, so a 3-cluster solution can outscore a correct 8-cluster one
(round 12).  This script re-reads an existing round's `sweep.csv` (no new model runs)
and reports leaf ARI within bins of the number of induced leaves, so that a coarse-level
solution cannot masquerade as a leaf-level one.

Usage:
    .venv/bin/python research/paper2/analysis_stratified.py \
        --rounds research/paper2/results/round15 research/paper2/results/round14
"""
from __future__ import annotations

import argparse
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

BINS = [(1, 1), (2, 3), (4, 6), (7, 10), (11, 20), (21, 10 ** 6)]


def bin_label(n):
    for lo, hi in BINS:
        if lo <= n <= hi:
            return '{}'.format(lo) if lo == hi else '{}-{}'.format(lo, min(hi, 99))
    return '>20'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--rounds', nargs='+', required=True)
    args = ap.parse_args()
    for rdir in args.rounds:
        path = os.path.join(rdir, 'sweep.csv')
        if not os.path.exists(path):
            print('skip (no sweep.csv):', rdir)
            continue
        df = pd.read_csv(path)
        df['leaf_bin'] = df['n_leaves'].apply(bin_label)
        keys = [c for c in ['reg_covar', 'overlap', 'method'] if c in df.columns]
        tab = (df.groupby(keys + ['leaf_bin'])
                 .agg(n=('leaf_ari', 'size'), leaf_ari=('leaf_ari', 'mean'),
                      par_ari_matched=('par_ari_matched', 'mean'),
                      n_leaves=('n_leaves', 'mean'))
                 .reset_index())
        out = os.path.join(rdir, 'stratified_by_leaf_count.csv')
        tab.to_csv(out, index=False)
        print('\n=====', rdir)
        print(tab.to_string(index=False, float_format=lambda v: f'{v:.4f}'))
        print('wrote', out)

        # figure: leaf ARI vs induced leaf count, one point per method
        fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=180)
        for m, g in df.groupby('method'):
            ax.scatter(g['n_leaves'], g['leaf_ari'], s=34, label=m, alpha=0.8)
        ax.set_xscale('log')
        ax.set_xlabel('induced leaves')
        ax.set_ylabel('leaf ARI')
        ax.set_title(os.path.basename(rdir) + ': leaf ARI vs induced leaf count')
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(os.path.join(rdir, 'fig_stratified.png'))
        plt.close(fig)


if __name__ == '__main__':
    main()
