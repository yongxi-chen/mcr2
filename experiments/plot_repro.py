"""Figures + markdown table for the reduced-scale reproduction.

Reads
  * `saved_models/sup_*<tag>/losses.csv`      (training curves, written by utils.save_state)
  * `results/summary.csv`                     (written by experiments/eval_repro.py)
  * `saved_models/sup_*<tag>/features/*.pt`   (cached features written by evaluate.py)

Writes the figures into `results/figures/` and the table into `results/table.md`.
"""
import argparse
import csv
import glob
import json
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COLORS = {('mcr2', 0.0): '#1f77b4', ('mcr2', 0.5): '#17becf',
          ('ce', 0.0): '#d62728', ('ce', 0.5): '#ff7f0e'}


def run_label(row):
    return '{}  lcr={}'.format(row['loss'].upper().replace('MCR2', 'MCR$^2$'), row['lcr'])


def model_dirs(tag):
    return sorted(glob.glob(os.path.join(ROOT, 'saved_models', 'sup_*{}'.format(tag))))


def plot_loss_curves(tag, out_dir):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), dpi=200)
    for md in model_dirs(tag):
        csv_path = os.path.join(md, 'losses.csv')
        if not os.path.exists(csv_path):
            continue
        with open(os.path.join(md, 'params.json')) as f:
            p = json.load(f)
        df = pd.read_csv(csv_path)
        loss = p.get('loss', 'mcr2')
        color = COLORS.get((loss, float(p['lcr'])), None)
        lab = run_label(dict(loss=loss, lcr=p['lcr']))
        if loss == 'mcr2':
            axes[0].plot(np.arange(len(df)), -df['loss'], color=color, lw=1.0, label=lab)
            axes[1].plot(np.arange(len(df)), df['discrimn_loss_e'], color=color, lw=1.0,
                         label=lab + ' $R$')
            axes[1].plot(np.arange(len(df)), df['compress_loss_e'], color=color, lw=1.0,
                         ls='--', alpha=0.7)
        else:
            axes[0].plot(np.arange(len(df)), df['loss'], color=color, lw=1.0, label=lab)
    axes[0].set_title('objective value per training step')
    axes[0].set_ylabel(r'MCR$^2$: $\Delta R$ (maximized) / CE: loss (minimized)')
    axes[1].set_title(r'MCR$^2$ runs: $R$ (solid) and $R^c$ (dashed)')
    axes[1].set_ylabel('coding rate (empirical)')
    for ax in axes:
        ax.set_xlabel('iteration')
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    path = os.path.join(out_dir, 'loss_curves.png')
    fig.savefig(path)
    plt.close(fig)
    print('wrote', path)


def load_summary():
    path = os.path.join(ROOT, 'results', 'summary.csv')
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return list(csv.DictReader(f))


def plot_accuracy(rows, out_dir):
    metrics = ['nearsub_svd', 'knn', 'svm', 'ce_head']
    titles = ['nearest subspace (SVD)', 'kNN (k=10, cosine)', 'linear SVM', 'CE linear head']
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), dpi=200)
    readouts = sorted(set(r['readout'] for r in rows))
    for ax, metric, title in zip(axes.ravel(), metrics, titles):
        width = 0.35
        xs = np.arange(len(readouts))
        for i, loss in enumerate(['mcr2', 'ce']):
            for j, lcr in enumerate([0.0, 0.5]):
                vals = []
                for ro in readouts:
                    v = [float(r[metric]) for r in rows
                         if r['loss'] == loss and float(r['lcr']) == lcr
                         and r['readout'] == ro and r.get(metric)]
                    vals.append(v[-1] if v else np.nan)
                ax.bar(xs + (i * 2 + j - 1.5) * width / 2, vals, width=width / 2,
                       color=COLORS.get((loss, lcr)), label='{} lcr={}'.format(loss.upper(), lcr),
                       edgecolor='k', linewidth=0.4)
        ax.set_title(title)
        ax.set_xticks(xs)
        ax.set_xticklabels(['noisy-label\nreadout' if r == 'noisy' else 'clean-label\nreadout'
                            for r in readouts])
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.3, axis='y')
        ax.legend(fontsize=8)
    fig.tight_layout()
    path = os.path.join(out_dir, 'accuracy_bars.png')
    fig.savefig(path)
    plt.close(fig)
    print('wrote', path)


def plot_dynamics(rows, out_dir):
    noisy = [r for r in rows if float(r['lcr']) == 0.5 and r['readout'] == 'noisy']
    clean = [r for r in rows if float(r['lcr']) == 0.5 and r['readout'] == 'clean']
    fig, ax = plt.subplots(figsize=(7, 4.6), dpi=200)
    for rows_, style, lab in ((noisy, '-', 'noisy-label readout'),
                              (clean, '--', 'clean-label readout')):
        for loss in ['mcr2', 'ce']:
            sel = sorted([r for r in rows_ if r['loss'] == loss], key=lambda r: int(float(r['epoch'])))
            if not sel:
                continue
            xs = [int(float(r['epoch'])) for r in sel]
            ys = [float(r['nearsub_svd']) for r in sel if r.get('nearsub_svd')]
            if not ys:
                continue
            ax.plot(xs, ys, style, marker='o', ms=3, color=COLORS.get((loss, 0.5)),
                    label='{} ({})'.format(loss.upper(), lab))
    ax.set_xlabel('checkpoint epoch (50% corrupted labels)')
    ax.set_ylabel('test accuracy (nearest subspace)')
    ax.set_title('training dynamics under 50% label noise')
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    path = os.path.join(out_dir, 'accuracy_dynamics.png')
    fig.savefig(path)
    plt.close(fig)
    print('wrote', path)


def plot_features(tag, out_dir):
    mds = model_dirs(tag)
    if not mds:
        return
    fig, axes = plt.subplots(1, len(mds), figsize=(4.4 * len(mds), 4.2), dpi=200)
    axes = np.atleast_1d(axes)
    for ax, md in zip(axes, mds):
        caches = sorted(glob.glob(os.path.join(md, 'features', '*_test.pt')))
        if not caches:
            continue
        feats, labels = torch.load(caches[-1])
        feats = feats.numpy()
        labels = np.asarray(labels)
        p = PCA(n_components=2).fit_transform(feats)
        with open(os.path.join(md, 'params.json')) as f:
            prm = json.load(f)
        for c in np.unique(labels):
            m = labels == c
            ax.scatter(p[m, 0], p[m, 1], s=3, alpha=0.5, label=str(int(c)))
        ax.set_title(run_label(dict(loss=prm.get('loss', 'mcr2'), lcr=prm['lcr'])),
                     fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
    handles, labs = axes[0].get_legend_handles_labels()
    fig.legend(handles, labs, loc='lower center', ncol=10, fontsize=7, frameon=False)
    fig.suptitle('PCA projection of the learned test features (colored by true class)',
                 fontsize=11)
    fig.tight_layout(rect=[0, 0.06, 1, 0.95])
    path = os.path.join(out_dir, 'features_pca.png')
    fig.savefig(path)
    plt.close(fig)
    print('wrote', path)


def write_table(rows, out_dir):
    lines = ['| loss | label noise | readout | epochs | nearest subspace (SVD) | nearest subspace (PCA) | kNN (k=10) | linear SVM | CE head |',
             '|---|---|---|---|---|---|---|---|---|']
    for r in sorted(rows, key=lambda r: (r['readout'], r['loss'], float(r['lcr']), int(float(r['epoch'])))):
        def fmt(k):
            v = r.get(k, '')
            return '{:.4f}'.format(float(v)) if v else '-'
        lines.append('| {} | {} | {} | {} | {} | {} | {} | {} | {} |'.format(
            r['loss'].upper(), r['lcr'], r['readout'], r['epoch'], fmt('nearsub_svd'),
            fmt('nearsub_pca'), fmt('knn'), fmt('svm'), fmt('ce_head')))
    path = os.path.join(out_dir, 'table.md')
    with open(path, 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print('wrote', path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', default='_repro')
    args = ap.parse_args()
    out_dir = os.path.join(ROOT, 'results', 'figures')
    os.makedirs(out_dir, exist_ok=True)
    rows = load_summary()
    if rows:
        plot_accuracy(rows, out_dir)
        plot_dynamics(rows, out_dir)
        write_table(rows, out_dir)
    plot_loss_curves(args.tag, out_dir)
    plot_features(args.tag, out_dir)


if __name__ == '__main__':
    main()
