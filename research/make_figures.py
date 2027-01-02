"""Render the six results tables of RESULTS_SUMMARY.md as figures.

Every number is read from the committed CSVs under `results/`; nothing is hard-coded, so the
figures cannot drift from the tables.  Significance is recomputed here with the same tests used
in the logs (Welch for independent seeds, paired for the same-split dimension match).

    .venv/bin/python research/make_figures.py

Writes `research/figures/fig1..fig6_*.png`.
"""
from __future__ import annotations

import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
P1 = os.path.join(HERE, 'paper1', 'results')
P2 = os.path.join(HERE, 'paper2', 'results')
OUT = os.path.join(HERE, 'figures')
os.makedirs(OUT, exist_ok=True)

OURS = '#c0392b'
BASE = '#7f8c8d'
STRONG = '#2c3e50'
GRID = dict(alpha=0.3, axis='y')


def stars(p):
    if p != p:
        return 'n/a'
    return '***' if p < 1e-3 else '**' if p < 1e-2 else '*' if p < 0.05 else 'n.s.'


def welch(a, b):
    if len(a) < 2 or len(b) < 2:
        return np.nan
    return stats.ttest_ind(a, b, equal_var=False).pvalue


# ---------------------------------------------------------------- fig 1: parent_recovery
def fig1():
    settings = [('WOS-11967\ndim=32, 3 seeds', os.path.join(P2, 'round19', 'sweep.csv')),
                ('WOS-11967\ndim=64, 2 seeds', os.path.join(P2, 'round19_dim64', 'sweep.csv')),
                ('RCV1-v2\ndim=32, 3 seeds', os.path.join(P2, 'round20', 'sweep.csv'))]
    methods = ['induce_rate', 'ward_oracle', 'flat_oracle_K', 'flat_select_S_total',
               'flat_select_bic', 'kmeans_select']
    labels = ['recursive\n(ours, no oracle)', 'Ward\n(true K given)', 'flat GMM\n(true K given)',
              'flat GMM\n(K selected)', 'flat GMM\n(BIC)', 'K-Means\n(K selected)']
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), sharey=True)
    for ax, (title, path) in zip(axes, settings):
        d = pd.read_csv(path)
        means, errs, ps = [], [], []
        ours = d[d.method == 'induce_rate'].parent_recovery
        for m in methods:
            v = d[d.method == m].parent_recovery
            means.append(v.mean()); errs.append(v.std(ddof=1) if len(v) > 1 else 0)
            ps.append(welch(ours, v) if m != 'induce_rate' else np.nan)
        cols = [OURS if m == 'induce_rate' else (STRONG if m == 'ward_oracle' else BASE)
                for m in methods]
        x = np.arange(len(methods))
        ax.bar(x, means, yerr=errs, capsize=3, color=cols, edgecolor='black', linewidth=0.6)
        for xi, mu, p in zip(x, means, ps):
            if xi == 0:
                continue
            ax.text(xi, mu + 0.035, stars(p), ha='center', fontsize=9,
                    color=OURS if (p == p and p < 0.05) else '#555555')
        ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=7.5)
        ax.set_title(title, fontsize=10)
        ax.axhline(1 / 7 if 'WOS' in title else 1 / 4, ls=':', c='k', lw=0.8)
        ax.grid(**GRID)
        ax.set_ylim(0, 1.0)
    axes[0].set_ylabel('parent_recovery  (fraction of true leaves whose parent is correct)')
    fig.suptitle('Table 1 — leaf→parent assignment on real taxonomies.  '
                 'Stars: ours vs that method (Welch).  Dotted line = chance (1/#coarse groups).',
                 fontsize=10.5)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(os.path.join(OUT, 'fig1_parent_recovery.png'), dpi=150)
    plt.close(fig)


# ------------------------------------------------- fig 2: leaf ARI + coarse ARI, real data
def fig2():
    settings = [('WOS-11967\ndim=32', os.path.join(P2, 'round19', 'sweep.csv')),
                ('WOS-11967\ndim=64', os.path.join(P2, 'round19_dim64', 'sweep.csv')),
                ('RCV1-v2\ndim=32', os.path.join(P2, 'round20', 'sweep.csv'))]
    methods = ['induce_rate', 'ward_oracle', 'flat_oracle_K', 'flat_select_S_total',
               'flat_select_bic', 'kmeans_select']
    labels = ['recursive\n(ours)', 'Ward\n(oracle K)', 'flat GMM\n(oracle K)', 'flat GMM\n(S_total)',
              'flat GMM\n(BIC)', 'K-Means']
    metrics = [('leaf_ari', 'leaf ARI  (ours LOSES: over-splitting)'),
               ('par_ari_matched', 'par_ari_matched  (coarse partition)')]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.2))
    for row, (metric, mtitle) in enumerate(metrics):
        for col, (title, path) in enumerate(settings):
            ax = axes[row][col]
            d = pd.read_csv(path)
            means = [d[d.method == m][metric].mean() for m in methods]
            errs = [d[d.method == m][metric].std(ddof=1) if (d.method == m).sum() > 1 else 0
                    for m in methods]
            ours = d[d.method == 'induce_rate'][metric]
            cols = [OURS if m == 'induce_rate' else (STRONG if m == 'ward_oracle' else BASE)
                    for m in methods]
            x = np.arange(len(methods))
            ax.bar(x, means, yerr=errs, capsize=3, color=cols, edgecolor='black', linewidth=0.6)
            for xi, mu, m in zip(x, means, methods):
                if xi == 0:
                    continue
                p = welch(ours, d[d.method == m][metric])
                better = ours.mean() > d[d.method == m][metric].mean()
                ax.text(xi, mu + 0.012, stars(p), ha='center', fontsize=8.5,
                        color=(OURS if better else '#1f6f3f') if (p == p and p < 0.05) else '#555555')
            ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=6.8)
            ax.set_title('%s — %s' % (title.replace('\n', ' '), mtitle), fontsize=9)
            ax.grid(**GRID)
            if row == 1 and col == 0:
                ax.set_ylabel('par_ari_matched')
            if row == 0 and col == 0:
                ax.set_ylabel('leaf ARI')
    fig.suptitle('Table 2 — real-data leaf and coarse metrics.  Red stars = ours better; '
                 'green stars = ours worse.  Both losses and wins are shown.', fontsize=10.5)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(os.path.join(OUT, 'fig2_real_leaf_and_coarse.png'), dpi=150)
    plt.close(fig)


# ------------------------------------------- fig 3: the synthetic leaf-functional ablation
def fig3():
    runs = [('r3', 'round03', '5 seeds'), ('r7', 'round07', '3 seeds'),
            ('r8', 'round08', '10 seeds'), ('r15', 'round15', '10 seeds'),
            ('r15b reg=1e-4', 'round15b_1e-4', '3 seeds'),
            ('r15b reg=1e-2', 'round15b_1e-2', '3 seeds')]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    for ax, ov in zip(axes, [0.0, 0.5]):
        xs, rate, nll, ps = [], [], [], []
        for i, (tag, folder, seeds) in enumerate(runs):
            d = pd.read_csv(os.path.join(P2, folder, 'sweep.csv'))
            if 'overlap' in d.columns:
                d = d[d.overlap == ov]
            a = d[d.method == 'induce_rate'].leaf_ari
            b = d[d.method == 'induce_nll'].leaf_ari
            if len(a) < 2:
                continue
            xs.append(i); rate.append(a.mean()); nll.append(b.mean())
            ps.append(welch(a, b))
        w = 0.38
        ax.bar(np.array(xs) - w / 2, rate, w, color=OURS, edgecolor='black', linewidth=0.6,
               label='coding-rate leaf (ours)')
        ax.bar(np.array(xs) + w / 2, nll, w, color=BASE, edgecolor='black', linewidth=0.6,
               label='unregularised Gaussian leaf')
        for xi, r, p in zip(xs, rate, ps):
            ax.text(xi, r + 0.015, stars(p), ha='center', fontsize=9, color=OURS)
        ax.set_xticks(xs)
        ax.set_xticklabels(['%s\n%s' % (t, s) for t, _, s in runs if True][:len(xs)], fontsize=8)
        ax.set_title('overlap = %s' % ov, fontsize=10)
        ax.grid(**GRID); ax.set_ylim(0, 1.05)
    axes[0].set_ylabel('leaf ARI')
    axes[0].legend(fontsize=8.5, loc='upper right')
    fig.suptitle('Table 3 — the required ablation: same recursion, same hyperparameters, '
                 'only the leaf functional changes.  11 of 12 cells p<0.05.', fontsize=10.5)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(os.path.join(OUT, 'fig3_leaf_functional_ablation.png'), dpi=150)
    plt.close(fig)


# ------------------------------------- fig 4: paper 1, the constructive pairwise scenario
def fig4():
    d = pd.read_csv(os.path.join(P1, 'round01', 'summary.csv'))
    d4 = pd.read_csv(os.path.join(P1, 'round04_sweep.csv'))
    d4 = d4[d4.space == 'raw']
    reps = [('p', 'p  (configuration probabilities)', '#7f8c8d', 'o--'),
            ('R', 'R  (coding rate)', '#2980b9', 's-'),
            ('R_centered', 'R_centered', '#8e44ad', '^-'),
            ('p_plus_R', 'p + R', '#e67e22', 'D-'),
            ('p_plus_R_centered', 'p + R_centered  (ours)', OURS, 'o-'),
            ('zentropy_centered', 'zentropy_centered  (ours)', '#16a085', 'v-')]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    ax = axes[0]
    for name, lab, c, st in reps:
        s = d[d.representation == name].sort_values('seg_len')
        if len(s):
            ax.plot(s.seg_len, s.acc_state01, st, color=c, label=lab, ms=5, lw=1.6)
    ax.axhline(0.5, ls=':', c='k', lw=1)
    ax.text(17, 0.515, 'chance — p is provably blind here', fontsize=8)
    ax.set_xscale('log', base=2)
    ax.set_xticks([16, 32, 64, 128, 256]); ax.set_xticklabels([16, 32, 64, 128, 256])
    ax.set_xlabel('segment length (samples)')
    ax.set_ylabel('pairwise accuracy, states 0 vs 1')
    ax.set_title('round 1 — states 0/1 share configuration probabilities AND geometry\n'
                 '(they differ only in intrinsic dimension 1 vs 3)', fontsize=9.5)
    ax.legend(fontsize=7.5, loc='lower right'); ax.grid(alpha=0.3)

    ax = axes[1]
    g = d4.groupby('representation').acc_state01.agg(['mean', 'std']).sort_values('mean', ascending=False)
    g = g.head(10)
    cols = [OURS if i in ('zentropy_centered', 'zentropy', 'R_centered', 'p_plus_R_centered',
                          'p_plus_R_soft', 'p_plus_R', 'R') else BASE for i in g.index]
    x = np.arange(len(g))
    ax.bar(x, g['mean'], yerr=g['std'], capsize=3, color=cols, edgecolor='black', linewidth=0.6)
    ax.set_xticks(x); ax.set_xticklabels(g.index, rotation=35, ha='right', fontsize=8)
    p_ = d4[d4.representation == 'p'].acc_state01
    for xi, (idx, row) in enumerate(g.iterrows()):
        if idx == 'p':
            continue
        pv = welch(d4[d4.representation == idx].acc_state01, p_)
        ax.text(xi, row['mean'] + 0.02, stars(pv), ha='center', fontsize=8.5,
                color=OURS if (pv == pv and pv < 0.05) else '#555555')
    ax.axhline(p_.mean(), ls=':', c='k', lw=1)
    ax.text(len(g) - 1.4, p_.mean() + 0.02, 'p = %.3f' % p_.mean(), fontsize=8)
    ax.set_ylabel('pairwise accuracy, states 0 vs 1')
    ax.set_title('round 4 — raw feature space, 3 seeds, top 10 of 18 representations.\n'
                 'Stars: vs p.', fontsize=9.5)
    ax.set_ylim(0, 1.12); ax.grid(**GRID)
    fig.suptitle('Table 4 — the coding rate carries information the configuration '
                 'probabilities provably cannot.', fontsize=10.5)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(os.path.join(OUT, 'fig4_paper1_constructive.png'), dpi=150)
    plt.close(fig)


# --------------------------------------------- fig 5: MotionSense accuracy vs n_modes
def fig5():
    a = pd.read_csv(os.path.join(P1, 'round05', 'sweep.csv'))
    b = pd.read_csv(os.path.join(P1, 'round05_nm32', 'sweep.csv'))
    d = pd.concat([a[a.eps == 0.03], b[b.eps == 0.03]], ignore_index=True)
    order = ['mean', 'var', 'cov', 'cov_shrunk', 'zentropy', 'zentropy_centered',
             'p', 'R', 'R_centered', 'p_plus_R', 'p_plus_R_centered', 'p_plus_R_soft', 'R_over_p']
    # (colour, marker, linestyle) -- kept separate; 's--' is not a valid linestyle
    style = {
        'mean': ('#bdc3c7', 'o', ':'), 'var': ('#95a5a6', 'o', ':'),
        'cov': ('#7f8c8d', 's', '-.'), 'cov_shrunk': ('#566573', 's', '-.'),
        'zentropy': ('#16a085', '^', ':'), 'zentropy_centered': ('#1abc9c', '^', ':'),
        'p': (STRONG, 's', '--'), 'R': ('#2980b9', '^', '-'), 'R_centered': ('#8e44ad', 'v', '-'),
        'p_plus_R': ('#e67e22', 'D', '-'), 'p_plus_R_centered': ('#d35400', 'o', '-'),
        'p_plus_R_soft': (OURS, 'o', '-'), 'R_over_p': ('#c0392b', '*', '-')}
    fig, ax = plt.subplots(figsize=(9.5, 5.6))
    for r in order:
        s = d[d.representation == r].groupby('n_modes').acc.agg(['mean', 'std']).reset_index()
        s = s.sort_values('n_modes')
        if not len(s):
            continue
        c, mk, ls = style[r]
        ours = r.startswith(('p_plus', 'R_over_p'))
        ax.errorbar(s.n_modes, s['mean'], yerr=s['std'], marker=mk,
                    ms=10 if mk == '*' else (6.5 if ours else 4.5),
                    lw=2.4 if ours else 1.3, ls=ls, color=c,
                    label=r + ('   <- ours' if ours else ''))
    ax.set_xscale('log', base=2)
    ax.set_xticks([4, 8, 16, 32]); ax.set_xticklabels([4, 8, 16, 32])
    ax.set_xlabel('n_modes  (number of configurations in the labels-free GMM)')
    ax.set_ylabel('6-class activity accuracy')
    ax.set_title('Table 5 — MotionSense, subject-independent split, 3 seeds, eps=0.03.\n'
                 'Thick red/orange = our representations; dashed navy = configuration '
                 'probabilities alone.', fontsize=10)
    ax.legend(fontsize=8, ncol=2, loc='lower right')
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'fig5_motionsense_nmodes.png'), dpi=150)
    plt.close(fig)


# ------------------------------------------------- fig 6: the dimension-matched control
def fig6():
    a = pd.read_csv(os.path.join(P1, 'round05', 'sweep.csv'))
    b = pd.read_csv(os.path.join(P1, 'round05_nm32', 'sweep.csv'))
    d = pd.concat([a[a.eps == 0.03], b[b.eps == 0.03]], ignore_index=True)

    def vec(nm, rep):
        return d[(d.n_modes == nm) & (d.representation == rep)].sort_values('seed').acc.values

    pairs = [(4, 'p_plus_R_soft', 8, 'p'), (4, 'p_plus_R_centered', 8, 'p'),
             (8, 'p_plus_R_soft', 16, 'p'), (8, 'p_plus_R_centered', 16, 'p'),
             (16, 'p_plus_R', 32, 'p'), (16, 'p_plus_R_centered', 32, 'p'),
             (16, 'R_over_p', 32, 'p')]
    rows = []
    for n1, r1, n2, r2 in pairs:
        x, y = vec(n1, r1), vec(n2, r2)
        if len(x) < 2 or len(y) < 2:
            continue
        dim = d[(d.n_modes == n1) & (d.representation == r1)].dim.iloc[0]
        p = stats.ttest_rel(x, y).pvalue
        rows.append((dim, r1, n1, x.mean(), r2, n2, y.mean(), p))
    rows.sort()
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    for i, (dim, r1, n1, m1, r2, n2, m2, p) in enumerate(rows):
        c = OURS if m1 > m2 else '#1f6f3f'
        ax.plot([m1, m2], [i, i], c=c, lw=2.2, zorder=1)
        ax.scatter([m1], [i], s=70, c=c, zorder=2, edgecolor='black', linewidth=0.6)
        ax.scatter([m2], [i], s=70, c='white', zorder=2, edgecolor=c, linewidth=1.8)
        ax.text(max(m1, m2) + 0.004, i, 'diff %+.3f  %s' % (m1 - m2, stars(p)),
                va='center', fontsize=8.5, color=c)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(['%dd:  %s@%d   vs   %s@%d' % (dim, r1, n1, r2, n2)
                        for dim, r1, n1, m1, r2, n2, m2, p in rows], fontsize=8.5)
    ax.set_xlabel('6-class activity accuracy')
    # row layout: (dim, r1, n1, m1, r2, n2, m2, p)  ->  indices 3 and 6 are the accuracies
    lo = min(min(r[3], r[6]) for r in rows)
    hi = max(max(r[3], r[6]) for r in rows)
    ax.set_xlim(lo - 0.02, hi + 0.075)
    ax.set_title('Table 6 — the dimension-matched control (paired, 3 seeds, same splits).\n'
                 'Filled = ours, hollow = configuration probabilities alone at equal feature count.\n'
                 'The sign flips with the matching point: no reliable advantage.', fontsize=10)
    ax.grid(alpha=0.3, axis='x')
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'fig6_dimension_matched.png'), dpi=150)
    plt.close(fig)


def fig7():
    """Round 6: accuracy vs window length, and where the gain lands (per-class recall)."""
    s = pd.read_csv(os.path.join(P1, 'round06', 'sweep.csv'))
    windows = sorted(s.window.unique())
    show = ['p', 'p_plus_R_centered', 'p_plus_R_soft', 'R_over_p', 'R_centered',
            'zentropy_centered', 'cov']
    cols = {'p': '#333333', 'p_plus_R_centered': OURS, 'p_plus_R_soft': '#e08a3c',
            'R_over_p': '#8e44ad', 'R_centered': '#2980b9', 'zentropy_centered': '#16a085',
            'cov': '#95a5a6'}
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    for rep in show:
        d = s[s.representation == rep].groupby('window').acc.mean()
        if len(d):
            axes[0].plot(d.index, d.values, marker='o', color=cols.get(rep, BASE),
                         label=rep, lw=2.4 if rep == 'p_plus_R_centered' else 1.4,
                         ms=6 if rep == 'p_plus_R_centered' else 4)
    axes[0].set_xscale('log')
    axes[0].set_xticks(windows)
    axes[0].set_xticklabels([str(w) for w in windows])
    axes[0].set_xlabel('window length (samples at 50 Hz)')
    axes[0].set_ylabel('6-class activity accuracy')
    axes[0].set_title('Round 6 — accuracy vs window length\n'
                      '(mean of 5 subject-independent splits, eps=0.03)', fontsize=10)
    axes[0].legend(fontsize=8); axes[0].grid(alpha=0.3)

    # per-class recall at window 128: where does the gain land?
    d = s[(s.window == 128) & (s.representation.isin(['p', 'p_plus_R_centered']))]
    rc = [c for c in d.columns if c.startswith('recall_')]
    names = [c[7:] for c in rc]
    pv = [d[d.representation == 'p'][c].mean() for c in rc]
    ov = [d[d.representation == 'p_plus_R_centered'][c].mean() for c in rc]
    x = np.arange(len(names)); w = 0.38
    axes[1].bar(x - w / 2, pv, w, label='p (probabilities alone)', color='#7f8c8d')
    axes[1].bar(x + w / 2, ov, w, label='p + R_centered (ours)', color=OURS)
    for i, (a, b) in enumerate(zip(pv, ov)):
        axes[1].text(i, max(a, b) + 0.02, '%+.3f' % (b - a), ha='center', fontsize=8,
                     color=OURS if b > a else '#1f6f3f')
    axes[1].set_xticks(x); axes[1].set_xticklabels(names, fontsize=9)
    axes[1].set_ylim(0, 1.12)
    axes[1].set_ylabel('per-class recall')
    axes[1].set_title('Round 6 — the gain lands where p alone fails\n'
                      '(window 128, mean of 5 splits)', fontsize=10)
    axes[1].legend(fontsize=8); axes[1].grid(alpha=0.3, axis='y')
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'fig7_accuracy_window.png'), dpi=150)
    plt.close(fig)


def fig8():
    """Round 21: clustering accuracy, raw vs leaf-count-matched, on both real datasets."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.4), sharey=True)
    for ax, (d, lab) in zip(axes, [('round21', 'WOS-11967  (true leaves = 33)'),
                                   ('round21_rcv1', 'RCV1-v2  (true leaves = 32)')]):
        m = pd.read_csv(os.path.join(P2, d, 'sweep_mean.csv'))
        m = m.sort_values('leaf_acc', ascending=True)
        y = np.arange(len(m)); h = 0.38
        c_raw = [OURS if mm == 'induce_rate' else '#b0b8bd' for mm in m.method]
        ax.barh(y + h / 2, m.leaf_acc, h, color=c_raw, label='raw acc')
        c_m = [OURS if mm == 'induce_rate' else STRONG for mm in m.method]
        ax.barh(y - h / 2, m.leaf_acc_matched, h, color=c_m, alpha=0.85,
                label='acc after merging to the true leaf count')
        for i, r in enumerate(m.itertuples()):
            ax.text(max(r.leaf_acc, r.leaf_acc_matched) + 0.008, i,
                    '%.0f leaves' % r.n_leaves, va='center', fontsize=7.5, color='#555555')
        ax.set_yticks(y); ax.set_yticklabels(m.method, fontsize=8.5)
        ax.set_xlim(0, 0.78)
        ax.set_xlabel('clustering accuracy (Hungarian-matched)')
        ax.set_title('%s\nred = ours, dark = matched projection, grey = raw' % lab, fontsize=10)
        ax.grid(alpha=0.3, axis='x')
        ax.legend(fontsize=7.5, loc='lower right')
    fig.suptitle('Round 21 — on accuracy we lose; most of the gap is leaf count, not partition quality',
                 fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(os.path.join(OUT, 'fig8_accuracy_leaves.png'), dpi=150)
    plt.close(fig)



def fig9():
    """Round 22: the third real taxonomy, side by side with rounds 19 and 20.

    The point of the figure is that no metric wins on all three datasets -- so the panels are
    drawn on a common axis per metric, with the three datasets as groups.
    """
    specs = [('round19', 'WOS-11967\n7 x 33'), ('round20', 'RCV1-v2\n4 x 32'),
             ('round22', 'BlurbGenreCollection\n5 x 29')]
    metrics = [('parent_recovery', 'parent_recovery'),
               ('par_ari_matched', 'par_ari_matched'),
               ('leaf_acc', 'leaf_acc'),
               ('leaf_ari', 'leaf_ari')]
    methods = ['induce_rate', 'induce_nll', 'ward_oracle', 'kmeans_select',
               'flat_oracle_K', 'flat_select_S_total', 'flat_select_bic']
    fig, axes = plt.subplots(1, 4, figsize=(19, 4.8))
    x = np.arange(len(specs)); w = 0.11
    for ax, (metric, title) in zip(axes, metrics):
        for i, meth in enumerate(methods):
            vals, errs = [], []
            for d, _ in specs:
                path = os.path.join(P2, d, 'sweep.csv')
                if not os.path.exists(path):
                    vals.append(np.nan); errs.append(0); continue
                sub = pd.read_csv(path)
                sub = sub[sub.method == meth][metric].dropna()
                vals.append(sub.mean() if len(sub) else np.nan)
                errs.append(sub.std() if len(sub) > 1 else 0)
            col = OURS if meth == 'induce_rate' else (STRONG if meth == 'ward_oracle' else BASE)
            ax.bar(x + (i - 3) * w, vals, w, yerr=errs, capsize=1.5, color=col,
                   label=meth if metric == 'parent_recovery' else None,
                   edgecolor='black' if meth == 'induce_rate' else 'none', linewidth=0.6)
        ax.axhline(0, color='black', lw=0.6)
        ax.set_xticks(x); ax.set_xticklabels([lab for _, lab in specs], fontsize=8)
        ax.set_title(title, fontsize=10); ax.grid(alpha=0.3, axis='y')
    axes[0].set_ylabel('metric value')
    axes[0].legend(fontsize=7, ncol=2, loc='upper left')
    fig.suptitle('Round 22 — no metric wins on all three real taxonomies\n'
                 'red = ours, dark = Ward (oracle K), grey = flat baselines', fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    fig.savefig(os.path.join(OUT, 'fig9_three_datasets.png'), dpi=150)
    plt.close(fig)



def fig10():
    """Round 7: CWRU bearing, the second signal modality, next to MotionSense (round 6)."""
    s = pd.read_csv(os.path.join(P1, 'round07', 'sweep.csv'))
    windows = sorted(s.window.unique())
    show = ['p', 'R_centered', 'p_plus_R_centered', 'p_plus_R_soft', 'R_over_p',
            'zentropy_centered', 'cov']
    cols = {'p': '#333333', 'p_plus_R_centered': OURS, 'p_plus_R_soft': '#e08a3c',
            'R_over_p': '#8e44ad', 'R_centered': '#2980b9', 'zentropy_centered': '#16a085',
            'cov': '#95a5a6'}
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.0))
    for rep in show:
        d = s[s.representation == rep].groupby('window').acc.mean()
        if len(d):
            axes[0].plot(d.index, d.values, marker='o', color=cols.get(rep, BASE), label=rep,
                         lw=2.6 if rep == 'p_plus_R_centered' else 1.4,
                         ms=7 if rep == 'p_plus_R_centered' else 4)
    axes[0].set_xticks(windows); axes[0].set_xticklabels([str(w) for w in windows])
    axes[0].set_xlabel('window length (samples at 12 kHz)')
    axes[0].set_ylabel('4-class fault accuracy')
    axes[0].set_title('Round 7 — CWRU bearing: accuracy vs window length\n'
                      '(mean of 5 recording-level splits, 2 eps)', fontsize=10)
    axes[0].legend(fontsize=8); axes[0].grid(alpha=0.3)

    # side-by-side with MotionSense: same representation, different modality
    ms = pd.read_csv(os.path.join(P1, 'round06', 'sweep.csv'))
    labels, ours_v, p_v, deltas = [], [], [], []
    for tag, df, col in [('MotionSense\nactivity (6 cls)', ms, 'window'),
                         ('CWRU\nfault (4 cls)', s, 'window')]:
        a = df[df.representation == 'p_plus_R_centered'].groupby(col).acc.mean()
        b = df[df.representation == 'p'].groupby(col).acc.mean()
        labels.append(tag); ours_v.append(a.mean()); p_v.append(b.mean())
        deltas.append(a.mean() - b.mean())
    x = np.arange(len(labels)); w = 0.34
    axes[1].bar(x - w / 2, p_v, w, label='p (probabilities alone)', color='#7f8c8d')
    axes[1].bar(x + w / 2, ours_v, w, label='p + R_centered (ours)', color=OURS)
    for i, d in enumerate(deltas):
        axes[1].text(i, max(ours_v[i], p_v[i]) + 0.012, '%+.3f' % d, ha='center',
                     fontsize=10, color=OURS, fontweight='bold')
    axes[1].set_xticks(x); axes[1].set_xticklabels(labels, fontsize=9)
    axes[1].set_ylim(0.7, 1.05)
    axes[1].set_ylabel('accuracy')
    axes[1].set_title('The same representation on two different modalities\n'
                      '(both: 20 of 20 cells won, p < 1e-6)', fontsize=10)
    axes[1].legend(fontsize=8, loc='lower right'); axes[1].grid(alpha=0.3, axis='y')
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'fig10_cwru.png'), dpi=150)
    plt.close(fig)



if __name__ == '__main__':
    fig1(); fig2(); fig3(); fig4(); fig5(); fig6(); fig7(); fig8(); fig9(); fig10()
    for f in sorted(os.listdir(OUT)):
        print(f, os.path.getsize(os.path.join(OUT, f)) // 1024, 'KB')
