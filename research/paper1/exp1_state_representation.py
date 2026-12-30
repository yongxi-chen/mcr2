"""Paper 1, round 1 -- does the within-configuration coding rate add information
beyond the configuration probabilities for describing continuous system states?

Research question
-----------------
A continuous system state is described by (i) the probability of each configuration
``p_k`` and (ii) the internal structure of each configuration, which in the continuous
setting is quantified by its coding rate ``R(Z_k, eps)`` (MCR^2 convention).  The
continuous zentropy is ``S_z = H(p) + sum_k p_k R_k`` (see `research/common/rate.py`).

This round asks a deliberately sharp question: on data where two states have *identical*
configuration probabilities but *different* internal structure, can a representation that
includes the coding rates separate them while a probability-only representation cannot?

Design
------
* data: `common.data.switching_system` -- 4 regimes (states) over 5 configurations;
  states 0 and 1 share the configuration probabilities and the mode geometry and differ
  only in the intrinsic dimension of the modes (1 vs 4), so ``p`` alone is uninformative
  between them while ``R`` is not.  States 2 and 3 differ in ``p``.
* configurations are estimated *without* state labels by a GMM fitted on a training pool
  of segments (inductive: the GMM is fixed before the evaluation segments are seen).
* representations of a segment (all built from the same estimated configurations):
  mean, variance, covariance, shrinkage covariance, ``p``, ``R``, ``p+R`` (the zentropy
  decomposition), the total zentropy scalar ``S_z``, and ``p+R`` with centered rates
  (a different model version, kept separate).
* downstream probe: multinomial logistic regression, 5-fold stratified CV,
  accuracy + macro F1.  A pairwise diagnostic isolates states 0 vs 1.

Outputs (all under `research/paper1/results/round01/`):
    summary.csv        representation x segment length -> acc / macro-F1 / dim
    pairwise.csv       state 0 vs state 1 only
    finitesample.csv   zentropy estimate vs segment length (bias / spread)
    fig_acc.png        accuracy vs segment length per representation
    fig_finitesample.png  zentropy estimate convergence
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
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.data import switching_system                     # noqa: E402
from common.rate import coding_rate, entropy, zentropy       # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


def _upper(iu, d):
    """Upper-triangular index array for a d x d covariance."""
    return np.triu_indices(d)


def _block_cov(C, iu):
    return C[iu]


def rate_vector(Xi, hard, K, eps, centered=False):
    """Per-configuration coding rates of one segment (0 when a configuration is empty)."""
    R = np.zeros(K)
    for k in range(K):
        idx = hard == k
        if idx.sum() >= 2:
            R[k] = coding_rate(Xi[idx], eps=eps, centered=centered)
    return R


def segment_representations(X, gmm, dim, eps=0.5):
    """Build every candidate representation for a batch of segments.

    Parameters:
        X (array (n_seg, seg_len, dim)): segments.
        gmm (GaussianMixture): configuration model fitted without state labels.
        eps (float): ``eps^2`` of the MCR^2 coding rate.

    Returns:
        dict of arrays, one per representation name.  ``oracle_*`` entries use the true
        configuration labels and are *diagnostics*, not model variants.
    """
    n_seg, seg_len, d = X.shape
    flat = X.reshape(-1, d)
    post = gmm.predict_proba(flat).reshape(n_seg, seg_len, -1)   # (n, T, K)
    hard = post.argmax(axis=2)                                   # (n, T)
    K = post.shape[2]
    iu = np.triu_indices(d)

    mean = X.mean(axis=1)
    var = X.var(axis=1)
    cov = np.zeros((n_seg, d * (d + 1) // 2))
    shrunk = np.zeros_like(cov)
    for i in range(n_seg):
        C = np.cov(X[i].T)
        cov[i] = C[iu]
        Cs = 0.5 * (C + C.T) + 1e-3 * np.trace(C) / d * np.eye(d)   # shrinkage
        shrunk[i] = Cs[iu]

    p = post.mean(axis=1)                                          # (n, K)
    R = np.zeros((n_seg, K))
    Rc = np.zeros((n_seg, K))
    Rc_soft = np.zeros((n_seg, K))
    for i in range(n_seg):
        for k in range(K):
            idx = hard[i] == k
            if idx.sum() >= 2:
                R[i, k] = coding_rate(X[i][idx], eps=eps)
                Rc[i, k] = coding_rate(X[i][idx], eps=eps, centered=True)
                # responsibility-weighted rate (centered, uncentered): soft version of R
                w = post[i, :, k]
                if w.sum() > 1e-6:
                    mu = (w[:, None] * X[i]).sum(0) / w.sum()
                    Xc = X[i] - mu
                    scatter = (Xc * w[:, None]).T @ Xc
                    ev = np.maximum(np.linalg.eigvalsh(scatter), 0.0)
                    Rc_soft[i, k] = 0.5 * np.sum(
                        np.log1p(d / (eps * max(w.sum(), 1e-9)) * ev))

    def zent(pp, rr):
        return np.array([zentropy(pp[i], rr[i]) for i in range(n_seg)]).reshape(-1, 1)

    # soft mixture entropy (the "p + rates" model with responsibility-weighted statistics)
    H_cond = np.array([-np.mean(np.sum(post[i] * np.log(np.clip(post[i], 1e-12, 1)),
                                       axis=1)) for i in range(n_seg)]).reshape(-1, 1)
    out = dict(
        mean=mean, var=var, cov=cov, cov_shrunk=shrunk,
        p=p, p_soft=p,
        R=R, R_centered=Rc,
        p_plus_R=np.concatenate([p, R], axis=1),
        p_plus_R_centered=np.concatenate([p, Rc], axis=1),
        p_plus_R_soft=np.concatenate([p, Rc_soft], axis=1),
        R_over_p=np.concatenate([R, p, R / np.maximum(p, 1e-3)], axis=1),
        zentropy=zent(p, R), zentropy_centered=zent(p, Rc),
        zentropy_plus_H=np.concatenate([zent(p, R), H_cond], axis=1),
    )
    return out, post, hard


def oracle_representations(X, y_mode, eps=0.5):
    """Diagnostics that use the true configuration labels (never used for the claims)."""
    n_seg, seg_len, d = X.shape
    K = int(y_mode.max()) + 1
    p = np.zeros((n_seg, K)); R = np.zeros((n_seg, K)); Rc = np.zeros((n_seg, K))
    for i in range(n_seg):
        for k in range(K):
            idx = y_mode[i] == k
            if idx.sum() >= 2:
                p[i, k] = idx.mean()
                R[i, k] = coding_rate(X[i][idx], eps=eps)
                Rc[i, k] = coding_rate(X[i][idx], eps=eps, centered=True)
    return dict(oracle_p=p, oracle_R=R, oracle_p_plus_R=np.concatenate([p, R], axis=1),
                oracle_p_plus_R_centered=np.concatenate([p, Rc], axis=1),
                oracle_zentropy=np.array([zentropy(p[i], R[i]) for i in range(n_seg)]).reshape(-1, 1))


def probe(reprs, y, seed=0):
    """5-fold CV accuracy / macro F1 of a linear probe for each representation."""
    out = {}
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    for name, X in reprs.items():
        clf = make_pipeline(StandardScaler(),
                            LogisticRegression(max_iter=5000, multi_class='multinomial',
                                               C=1.0, random_state=seed))
        pred = cross_val_predict(clf, X, y, cv=cv)
        out[name] = dict(acc=float(np.mean(pred == y)),
                         f1=float(f1_score(y, pred, average='macro')),
                         dim=int(X.shape[1]))
    return out


def pairwise_01(reprs, y, seed=0):
    """Binary state-0 vs state-1 probe (the states with identical configuration probs)."""
    sel = np.isin(y, [0, 1])
    yb = (y[sel] == 1).astype(int)
    out = {}
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    for name, X in reprs.items():
        clf = make_pipeline(StandardScaler(),
                            LogisticRegression(max_iter=5000, random_state=seed))
        pred = cross_val_predict(clf, X[sel], yb, cv=cv)
        out[name] = float(np.mean(pred == yb))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n_segments', type=int, default=320)
    ap.add_argument('--seg_lens', type=int, nargs='+',
                    default=[16, 32, 64, 128, 256])
    ap.add_argument('--n_modes', type=int, default=5)
    ap.add_argument('--dim', type=int, default=6)
    ap.add_argument('--eps', type=float, default=0.5)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', default=os.path.join(HERE, 'results', 'round01'))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    # ---- data: a training pool (for the configuration model) and held-out segments ---
    X_pool, y_pool, _, meta = switching_system(n_segments=args.n_segments // 2,
                                               seg_len=256, dim=args.dim,
                                               n_modes=args.n_modes, seed=args.seed)
    pool = X_pool.reshape(-1, args.dim)
    gmm = GaussianMixture(n_components=args.n_modes, covariance_type='full',
                          reg_covar=1e-4, random_state=args.seed, max_iter=300)
    gmm.fit(pool)
    print('GMM fitted on {} observations (weights {})'.format(
        len(pool), np.round(gmm.weights_, 3)))

    rows, pair_rows, fs_rows = [], [], []
    curves = {}
    for seg_len in args.seg_lens:
        X, y, y_mode, _ = switching_system(n_segments=args.n_segments, seg_len=seg_len,
                                           dim=args.dim, n_modes=args.n_modes,
                                           seed=args.seed + 1000 + seg_len)
        reprs, post, hard = segment_representations(X, gmm, args.dim, eps=args.eps)
        reprs.update(oracle_representations(X, y_mode, eps=args.eps))
        res = probe(reprs, y, seed=args.seed)
        pair = pairwise_01(reprs, y, seed=args.seed)
        curves[seg_len] = {k: v['acc'] for k, v in res.items()}
        for name, r in res.items():
            rows.append(dict(seg_len=seg_len, representation=name, **r,
                             acc_state01=pair[name]))
        # finite-sample behaviour of the zentropy estimate, per state
        for s in range(4):
            sel = y == s
            z = reprs['zentropy'][sel].ravel()
            zc = reprs['zentropy_centered'][sel].ravel()
            fs_rows.append(dict(seg_len=seg_len, state=s, zentropy_mean=float(z.mean()),
                                zentropy_std=float(z.std()),
                                zentropy_c_mean=float(zc.mean()),
                                zentropy_c_std=float(zc.std())))
        print('seg_len {:4d}  acc: {}'.format(
            seg_len, {k: round(v['acc'], 3) for k, v in res.items()}))

    summary = pd.DataFrame(rows)
    summary.to_csv(os.path.join(args.out, 'summary.csv'), index=False)
    pd.DataFrame(pair_rows).to_csv(os.path.join(args.out, 'pairwise.csv'), index=False) \
        if pair_rows else None
    fs = pd.DataFrame(fs_rows)
    fs.to_csv(os.path.join(args.out, 'finitesample.csv'), index=False)
    with open(os.path.join(args.out, 'meta.json'), 'w') as f:
        json.dump(dict(args=vars(args), gmm_weights=list(map(float, gmm.weights_)),
                       intrinsic_dims=list(map(int, meta['intrinsic_dims'])),
                       mode_probs=meta['mode_probs'].tolist()), f, indent=2)

    # ---- figures -------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(7.5, 4.8), dpi=180)
    order = ['mean', 'var', 'cov', 'cov_shrunk', 'p', 'R', 'R_centered',
             'p_plus_R', 'p_plus_R_centered', 'p_plus_R_soft', 'zentropy']
    styles = {'mean': '--', 'var': '--', 'cov': '--', 'cov_shrunk': '--',
              'p': '-', 'R': '-', 'R_centered': ':', 'p_plus_R': '-',
              'p_plus_R_centered': ':', 'p_plus_R_soft': '-.', 'zentropy': '-.'}
    for name in order:
        xs = sorted(curves)
        ys = [curves[s][name] for s in xs]
        ax.plot(xs, ys, marker='o', ms=4, ls=styles.get(name, '-'), label=name)
    ax.set_xscale('log', base=2)
    ax.set_xlabel('segment length (observations)')
    ax.set_ylabel('state-classification accuracy (5-fold CV)')
    ax.set_title('paper 1 / round 1: incremental value of the within-configuration rate')
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, 'fig_acc.png'))
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), dpi=180)
    for s in range(4):
        sub = fs[fs.state == s]
        axes[0].plot(sub.seg_len, sub.zentropy_mean, marker='o', ms=4,
                     label='state {}'.format(s))
        axes[0].fill_between(sub.seg_len, sub.zentropy_mean - sub.zentropy_std,
                             sub.zentropy_mean + sub.zentropy_std, alpha=0.15)
    axes[0].set_xscale('log', base=2)
    axes[0].set_xlabel('segment length')
    axes[0].set_ylabel(r'$S_z = H(p) + \sum_k p_k R_k$')
    axes[0].set_title('zentropy estimate (uncentered rates)')
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    for s in range(4):
        sub = fs[fs.state == s]
        axes[1].plot(sub.seg_len, sub.zentropy_c_mean, marker='o', ms=4,
                     label='state {}'.format(s))
        axes[1].fill_between(sub.seg_len, sub.zentropy_c_mean - sub.zentropy_c_std,
                             sub.zentropy_c_mean + sub.zentropy_c_std, alpha=0.15)
    axes[1].set_xscale('log', base=2)
    axes[1].set_xlabel('segment length')
    axes[1].set_title('zentropy estimate (centered rates, different model version)')
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, 'fig_finitesample.png'))
    plt.close(fig)
    print('wrote results to', args.out)


if __name__ == '__main__':
    main()
