"""Paper 2, round 21 -- clustering accuracy, and the leaf-count confound.

Rounds 19 and 20 reported `leaf_ari` as the flat clustering quality.  This round asks the
*accuracy* question directly and then tests the one alternative explanation that could overturn
it.

Matched clustering ACC (`leaf_acc`, Hungarian) is bounded by `min(n_true, n_pred)`.  Our
recursion induces 46-58 leaves against 32-33 true, so it is matched on at most 33 of its
clusters and the rest are pure noise in the numerator.  Two readings of a low `leaf_acc` are
therefore possible and they have opposite consequences:

  (a) the induced partition is *wrong* -- the recursion is finding the wrong groups;
  (b) the induced partition is *right but over-split* -- the same groups are there, just cut
      into more pieces than exist in the ground truth.

`leaf_ari` cannot separate these (it is also penalised by extra clusters).  So this round
applies the repo's existing label-free merge (`merge_to_n_groups`, the same operation that
produces `par_ari_matched`) to the LEAF level: collapse every method's leaves to the true leaf
count and re-measure.  If our accuracy recovers to the baselines' level under the same leaf
budget, reading (b) holds and the flat clustering itself is fine.  If it stays behind, reading
(a) holds and the representation is at fault.

This is a diagnostic, not a new model: no hyperparameter is chosen on the test split and the
merge uses no ground-truth label beyond the *count*.

Outputs under `research/paper2/results/round21/`.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from common.hierarchy import n_leaves                              # noqa: E402
from common.wos import load_wos, wos_features, wos_split           # noqa: E402
from common.rcv1 import load_rcv1, rcv1_features, rcv1_split       # noqa: E402
from common.metrics import cluster_report                          # noqa: E402
from exp1_hierarchy_recovery import (evaluate_tree, flat_tree_from_labels,  # noqa: E402
                                     leaf_labels, merge_to_n_groups,
                                     tree_criteria)
from exp3_model_ablation import induce_tree, LEAF_FNS              # noqa: E402
from exp10_wos import flat_select, flat_oracle_k, ward_two_level   # noqa: E402

K_GRID = [2, 3, 4, 5, 7, 10, 14, 20, 28, 35]  # identical to rounds 19/20


def run_condition(dataset, dim, seed, eps, max_depth, max_children, reg_rel, test_size):
    if dataset == 'wos':
        docs, y_leaf, y_coarse, parent_of_fine = load_wos()
        tr, te = wos_split(y_leaf, test_size=test_size, seed=seed)
        X, evr = wos_features(docs, dim=dim, seed=seed, train_idx=tr)
    else:
        docs, y_leaf, y_coarse, parent_of_fine, _, _ = load_rcv1()
        tr, te = rcv1_split(y_leaf, test_size=test_size, seed=seed)
        X, evr = rcv1_features(docs, dim=dim, seed=seed, train_idx=tr)
    Xte = X[te]
    yf, yc = y_leaf[te], y_coarse[te]
    n_true_leaves = int(yf.max()) + 1
    n_true_coarse = int(yc.max()) + 1
    info = dict(n_coarse=n_true_coarse, n_fine=n_true_leaves, parent_of_fine=parent_of_fine)
    reg_covar = reg_rel * float(Xte.var())

    trees = {}
    for name in ['rate', 'nll']:
        t, _ = induce_tree(Xte, np.arange(len(Xte)), 0, max_depth, max_children,
                           LEAF_FNS[name], eps, seed, reg_covar=reg_covar)
        trees['induce_' + name] = t
    trees['flat_select_S_total'], _ = flat_select(Xte, K_GRID, seed, eps, 'S_total', reg_covar, 'gmm')
    trees['flat_select_bic'], _ = flat_select(Xte, K_GRID, seed, eps, 'bic', reg_covar, 'gmm')
    trees['flat_oracle_K'], _ = flat_oracle_k(Xte, n_true_leaves, seed, eps, reg_covar)
    trees['kmeans_select'], _ = flat_select(Xte, K_GRID, seed, eps, 'S_total', reg_covar, 'kmeans')
    trees['ward_oracle'] = ward_two_level(Xte, n_true_coarse, n_true_leaves, seed)

    rows = []
    for meth, tree in trees.items():
        met = evaluate_tree(tree, Xte, yf, yc, info, eps=eps)
        y_pred = leaf_labels(tree, len(Xte))
        # leaf-count-matched projection: same label-free merge used for par_ari_matched
        y_m = merge_to_n_groups(Xte, y_pred, n_true_leaves)
        m = cluster_report(yf, y_m)
        rows.append(dict(method=meth, seed=seed, dataset=dataset, dim=dim, eps=eps,
                         n_leaves=n_leaves(tree), n_true_leaves=n_true_leaves,
                         leaf_acc=met['leaf_acc'], leaf_ari=met['leaf_ari'],
                         leaf_nmi=met['leaf_nmi'],
                         leaf_acc_matched=m['acc'], leaf_ari_matched=m['ari'],
                         leaf_nmi_matched=m['nmi'],
                         par_ari_matched=met['par_ari_matched'],
                         parent_recovery=met['parent_recovery']))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', choices=['wos', 'rcv1'], default='wos')
    ap.add_argument('--dim', type=int, default=32)
    ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    ap.add_argument('--eps', type=float, default=0.5)
    ap.add_argument('--max_depth', type=int, default=2)
    ap.add_argument('--max_children', type=int, default=7)
    ap.add_argument('--reg_rel', type=float, default=0.02)  # rounds 19/20
    ap.add_argument('--test_size', type=float, default=0.3)
    ap.add_argument('--out', default=os.path.join(HERE, 'results', 'round21'))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    rows = []
    for s in args.seeds:
        df = run_condition(args.dataset, args.dim, s, args.eps, args.max_depth,
                           args.max_children, args.reg_rel, args.test_size)
        rows.append(df)
        print('seed {} done: '.format(s) + '  '.join(
            '{}: acc={:.3f} acc_m={:.3f} leaves={:.0f}'.format(
                r.method, r.leaf_acc, r.leaf_acc_matched, r.n_leaves)
            for r in df.itertuples()), flush=True)

    sweep = pd.concat(rows, ignore_index=True)
    sweep.to_csv(os.path.join(args.out, 'sweep.csv'), index=False)
    mean = sweep.groupby('method').agg(
        n_leaves=('n_leaves', 'mean'),
        leaf_acc=('leaf_acc', 'mean'), leaf_acc_std=('leaf_acc', 'std'),
        leaf_ari=('leaf_ari', 'mean'), leaf_nmi=('leaf_nmi', 'mean'),
        leaf_acc_matched=('leaf_acc_matched', 'mean'),
        leaf_ari_matched=('leaf_ari_matched', 'mean'),
        leaf_nmi_matched=('leaf_nmi_matched', 'mean'),
        par_ari_matched=('par_ari_matched', 'mean'),
        parent_recovery=('parent_recovery', 'mean')).reset_index()
    mean = mean.sort_values('leaf_acc', ascending=False)
    mean.to_csv(os.path.join(args.out, 'sweep_mean.csv'), index=False)
    with open(os.path.join(args.out, 'meta.json'), 'w') as f:
        json.dump(vars(args), f, indent=2)

    print('\n=== {} dim={} : accuracy, raw vs leaf-count-matched ==='.format(
        args.dataset, args.dim))
    print('%-20s %8s %9s %9s %9s %9s %9s' % (
        'method', 'leaves', 'acc', 'acc_matched', 'ari', 'ari_matched', 'nmi_matched'))
    for r in mean.itertuples():
        print('%-20s %8.1f %9.4f %9.4f %9.4f %9.4f %9.4f' % (
            r.method, r.n_leaves, r.leaf_acc, r.leaf_acc_matched, r.leaf_ari,
            r.leaf_ari_matched, r.leaf_nmi_matched))
    print('\nwrote', args.out)


if __name__ == '__main__':
    main()
