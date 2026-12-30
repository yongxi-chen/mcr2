"""RCV1-v2: a second real two-level taxonomy, deliberately unlike WOS (paper 2, round 20).

Source: the Reuters Corpus Volume 1, as reformatted by
<https://github.com/wanxueyao/RCV1-Dataset> (`csv_files/1996MMDD.csv`, `catagories/*.json`),
kept out of git under `data/rcv1/` (see .gitignore).  Ten days of 1996-08-20 .. 1996-08-29 are
used.

RCV1 is **multi-label**: the `Topics` field is a pipe-separated list of `PARENT>CHILD` paths, so a
document can carry several topics at once and its "true leaf" is not defined.  Two restrictions
make it usable for the same single-label evaluation as WOS, and both are recorded here because
they shape the dataset:

1. **single-topic documents only.**  A document is kept iff its `Topics` field has exactly one
   entry.  That is 88% of the corpus in the ten days used.
2. **at most 8 leaves per coarse group.**  RCV1's leaf counts per group are very unbalanced
   (9 to 32), and a depth-2 tree with `max_children=K` costs about `K^3` greedy fits, so the full
   82-leaf tree is not representable at any feasible `K`.  Keeping the 8 most frequent leaves per
   group retains 88% of the single-topic documents and makes the truth representable, so the
   recursion is limited by its criterion rather than by its capacity.  The cost is that the
   subsampled tree is balanced (4 groups x 8 leaves), which the original is not.

Result: 4 coarse groups (CORPORATE/INDUSTRIAL, MARKETS, ECONOMICS, GOVERNMENT/SOCIAL) and 32 leaf
topics.  This is the contrast case to WOS-11967 (7 groups, 33 leaves, balanced, scientific
abstracts): a different domain, a different number of levels' sizes, and news text.
"""
from __future__ import annotations

import csv
import glob
import os
from collections import Counter

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import Normalizer

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))), "data")
RCV1_DIR = os.path.join(DATA_DIR, "rcv1")

DAYS = ["19960820", "19960821", "19960822", "19960823", "19960824",
        "19960825", "19960826", "19960827", "19960828", "19960829"]


def load_rcv1(days=None, max_leaves_per_group=8, root=None):
    """Returns (docs, y_leaf, y_coarse, parent_of_fine, leaf_names, coarse_names)."""
    root = root or RCV1_DIR
    days = days or DAYS
    rows = []
    for d in days:
        path = os.path.join(root, "%s.csv" % d)
        if not os.path.exists(path):
            continue
        with open(path, encoding="utf-8", errors="replace") as fh:
            for row in csv.DictReader(fh):
                topics = [t for t in (row.get("Topics") or "").split("|") if t]
                if len(topics) != 1 or ">" not in topics[0]:
                    continue
                coarse, leaf = topics[0].split(">", 1)
                text = ((row.get("Title") or "") + " " + (row.get("Body") or "")).strip()
                if len(text) < 40:
                    continue
                rows.append((coarse, leaf, text))
    if not rows:
        raise RuntimeError("no documents found under " + root)

    # keep the most frequent `max_leaves_per_group` leaves inside each coarse group
    by_group = {}
    for coarse, leaf, _ in rows:
        by_group.setdefault(coarse, Counter())[leaf] += 1
    keep = {g: {l for l, _ in c.most_common(max_leaves_per_group)}
            for g, c in by_group.items()}
    rows = [r for r in rows if r[1] in keep[r[0]]]

    coarse_names = sorted(by_group)
    cidx = {g: i for i, g in enumerate(coarse_names)}
    leaf_names = sorted({r[1] for r in rows})
    lidx = {l: i for i, l in enumerate(leaf_names)}
    docs = [r[2] for r in rows]
    y_coarse = np.array([cidx[r[0]] for r in rows])
    y_leaf = np.array([lidx[r[1]] for r in rows])
    parent_of_fine = np.zeros(len(leaf_names), dtype=int)
    for coarse, leaf, _ in rows:
        parent_of_fine[lidx[leaf]] = cidx[coarse]
    return docs, y_leaf, y_coarse, parent_of_fine, leaf_names, coarse_names


def rcv1_features(docs, dim=32, max_features=20000, seed=0, train_idx=None):
    """TF-IDF -> TruncatedSVD(`dim`) -> L2 normalize, fitted on `train_idx` only."""
    vec = TfidfVectorizer(max_features=max_features, sublinear_tf=True, min_df=3,
                          stop_words="english", dtype=np.float64)
    fit_idx = np.arange(len(docs)) if train_idx is None else np.asarray(train_idx)
    vec.fit([docs[i] for i in fit_idx])
    Z = vec.transform(docs)
    svd = TruncatedSVD(n_components=dim, random_state=seed)
    svd.fit(Z[fit_idx])
    X = svd.transform(Z)
    X = Normalizer().fit_transform(X)
    return X, float(svd.explained_variance_ratio_.sum())


def rcv1_split(y_leaf, test_size=0.3, seed=0):
    idx = np.arange(len(y_leaf))
    tr, te = train_test_split(idx, test_size=test_size, random_state=seed, stratify=y_leaf)
    return tr, te
