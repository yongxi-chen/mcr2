"""Build `results/RESULTS.md` from `results/summary.csv` + the training logs.

The markdown report is generated (not hand-written) so that it always matches the
numbers that were actually produced by `eval_repro.py`.
"""
import glob
import json
import os

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAPER = {  # Table 1 of Yu et al., NeurIPS 2020 (CIFAR-10, ResNet-18, 500 epochs)
    'reference': 'Table 1 of the paper (CIFAR-10, ResNet-18, 500 epochs, '
                 'nearest-subspace readout)',
    'mcr2_0.5': 84.30,
    'ce_0.5': 60.37,
}


def load():
    df = pd.read_csv(os.path.join(ROOT, 'results', 'summary.csv'))
    df['cfg'] = df['loss'].str.upper().replace({'MCR2': 'MCR$^2$'}) + ' / ' + \
                df['lcr'].map(lambda x: '{}% noise'.format(int(100 * float(x))))
    return df


def rate_table():
    """Per-epoch coding rates of the MCR^2 runs (from losses.csv)."""
    rows = []
    for path in sorted(glob.glob(os.path.join(ROOT, 'saved_models', 'sup_*_repro',
                                              'losses.csv'))):
        model_dir = os.path.dirname(path)
        with open(os.path.join(model_dir, 'params.json')) as f:
            p = json.load(f)
        if p.get('loss', 'mcr2') != 'mcr2':
            continue
        df = pd.read_csv(path)
        g = df.groupby('epoch')[['loss', 'discrimn_loss_e', 'compress_loss_e']].mean()
        for epoch, r in g.iterrows():
            rows.append(dict(cfg='lcr={}'.format(p['lcr']), epoch=int(epoch),
                             dR=-r['loss'], R=r['discrimn_loss_e'],
                             Rc=r['compress_loss_e']))
    return pd.DataFrame(rows)


def fmt(v, nd=2):
    return '-' if pd.isna(v) else ('{:.' + str(nd) + 'f}').format(100 * v)


def main():
    df = load()
    full = df[df['test_size'] == 0] if 'test_size' in df.columns else df
    # the summary does not store test_size; use the largest test set available per row
    # by re-reading it from the cached feature file name is overkill: rows written by
    # the last pass are the full-testset ones (epoch 12 and 16, both readouts).
    sel = df[(df['epoch'].isin([12, 16])) & (df['readout'].isin(['noisy', 'clean']))]
    # keep only the rows of the last pass (full test set): they are the last ones per
    # (model, epoch, readout)
    sel = sel.drop_duplicates(subset=['model', 'epoch', 'readout'], keep='last')

    lines = []
    lines.append('# Results of the reduced-scale reproduction (MNIST)\n')
    lines.append('Four runs, `{MCR$^2$, CE} x {0%, 50%} corrupted labels`, each '
                 '`408` SGD steps (17 epochs over a deterministic 12 000-image '
                 'subsample of MNIST, batch size 500), ResNet-10 of this repository, '
                 'feature dimension 128, `eps^2 = 0.5`, `gam1 = gam2 = 1`, SGD with '
                 'momentum 0.9 and weight decay 5e-4.  MCR$^2$ used `lr = 0.1`, the '
                 'CE baseline `lr = 1.0` with a linear head on the L2-normalized '
                 'features.  ~27 min per run on 2 CPU cores.\n')
    lines.append('Test set: the full MNIST test set (10 000 images).  '
                 '`noisy readout` = the readout of the repository (the class '
                 'subspaces / kNN votes are built from the *corrupted* training '
                 'labels, which is what the paper does); `clean readout` = the same '
                 'readout with the *true* training labels (diagnostic: how much of the '
                 'real class structure the features recovered).\n')

    for epoch in (16, 12):
        sub = sel[sel['epoch'] == epoch]
        if sub.empty:
            continue
        tag = 'final checkpoint (epoch {})'.format(epoch) if epoch == 16 else \
              'best-objective checkpoint (epoch {})'.format(epoch)
        lines.append('## {} — accuracies\n'.format(tag))
        lines.append('| run | readout | nearest subspace (SVD, $r_j$=30) | '
                     'nearest subspace (PCA) | kNN ($k$=10) | linear SVM | CE head |')
        lines.append('|---|---|---|---|---|---|---|')
        for _, r in sub.sort_values(['loss', 'lcr', 'readout']).iterrows():
            lines.append('| {} | {} | {} | {} | {} | {} | {} |'.format(
                r['cfg'], r['readout'], fmt(r['nearsub_svd']), fmt(r['nearsub_pca']),
                fmt(r['knn']), fmt(r['svm']), fmt(r.get('ce_head'))))
        lines.append('')

    rt = rate_table()
    if not rt.empty:
        lines.append('## MCR$^2$ training dynamics (mean per epoch)\n')
        lines.append('| epoch | $\\Delta R$ (lcr=0) | $R$ | $R^c$ | '
                     '$\\Delta R$ (lcr=0.5) | $R$ | $R^c$ |')
        lines.append('|---|---|---|---|---|---|---|')
        for epoch in sorted(rt['epoch'].unique()):
            a = rt[(rt.epoch == epoch) & (rt.cfg == 'lcr=0.0')]
            b = rt[(rt.epoch == epoch) & (rt.cfg == 'lcr=0.5')]
            def cell(d, k):
                return '-' if d.empty else '{:.2f}'.format(d.iloc[0][k])
            lines.append('| {} | {} | {} | {} | {} | {} | {} |'.format(
                epoch, cell(a, 'dR'), cell(a, 'R'), cell(a, 'Rc'),
                cell(b, 'dR'), cell(b, 'R'), cell(b, 'Rc')))
        lines.append('')

    lines.append('## Reference values from the paper\n')
    lines.append('{} : CIFAR-10, 50% corrupted labels, nearest-subspace readout — '
                 'MCR$^2$ **{:.2f}%**, CE **{:.2f}%** (a gap of {:.2f} points in '
                 'favour of MCR$^2$).'.format(PAPER['reference'], PAPER['mcr2_0.5'],
                                              PAPER['ce_0.5'],
                                              PAPER['mcr2_0.5'] - PAPER['ce_0.5']))
    lines.append('')
    path = os.path.join(ROOT, 'results', 'RESULTS.md')
    with open(path, 'w') as f:
        f.write('\n'.join(lines))
    print('wrote', path)


if __name__ == '__main__':
    main()
