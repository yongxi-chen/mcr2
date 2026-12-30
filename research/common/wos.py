"""WOS-11967: a real two-level document taxonomy (paper 2, round 19).

Source: the WOS-11967 split of the Web-of-Science dataset distributed with Kowsari et al.,
"HDLTex: Hierarchical Deep Learning for Text Classification" (2017), as mirrored by
https://github.com/wuchengyuan88/document-classification (files `X.txt`, `Y.txt`, `YL1.txt`).
The original data is from https://data.mendeley.com/datasets/9rw3vkcfy4/2.

Files (kept out of git under `data/`, see .gitignore):
    X.txt    11967 document abstracts, one per line
    Y.txt    leaf label, 33 classes (0-32)
    YL1.txt  coarse label, 7 classes (0-6) -- verified to be a function of Y
    YL2.txt  5 classes; NOT a coarsening of Y or YL1, so it is not used

Verified hierarchy: each of the 33 leaves maps to exactly one of the 7 coarse groups, with
3-5 leaves per group (5,3,5,5,5,5,5).  That is the property round 18's synthetic generator was
built to have, here on real data.

Features: TF-IDF fitted on the training split only, then TruncatedSVD to `dim` and L2
normalization (the MCR^2 convention).  SVD is required because the coding rate
`0.5 logdet(I + p/(m eps) Z Z^T)` is a `p x p` log-determinant and `p` is the vocabulary size.
"""
from __future__ import annotations

import os

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import Normalizer

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))), "data")


def _read_labels(path):
    """The label files use old-Mac `\\r` line endings, so split on any of the three."""
    raw = open(path, "rb").read().decode("utf-8", "replace")
    for sep in ["\r\n", "\r", "\n"]:
        parts = [p for p in raw.split(sep) if p.strip() != ""]
        if len(parts) > 1000:
            return np.array([int(p) for p in parts])
    raise ValueError("could not parse " + path)


def load_wos(data_dir=None):
    """Returns (docs, y_leaf, y_coarse, parent_of_fine)."""
    d = data_dir or DATA_DIR
    with open(os.path.join(d, "X.txt"), encoding="utf-8", errors="replace") as f:
        docs = [ln for ln in f.read().split("\n") if ln.strip()]
    y_leaf = _read_labels(os.path.join(d, "Y.txt"))
    y_coarse = _read_labels(os.path.join(d, "YL1.txt"))
    n = min(len(docs), len(y_leaf), len(y_coarse))
    docs, y_leaf, y_coarse = docs[:n], y_leaf[:n], y_coarse[:n]
    # coarse label of each leaf (verified to be a function of the leaf label)
    parent_of_fine = np.zeros(int(y_leaf.max()) + 1, dtype=int)
    for k in range(len(parent_of_fine)):
        vals = np.unique(y_coarse[y_leaf == k])
        assert len(vals) == 1, "leaf %d maps to coarse labels %s" % (k, vals)
        parent_of_fine[k] = vals[0]
    return docs, y_leaf, y_coarse, parent_of_fine


def wos_features(docs, dim=64, max_features=20000, seed=0, train_idx=None):
    """TF-IDF -> TruncatedSVD(`dim`) -> L2 normalize.

    If `train_idx` is given, the vectorizer and the SVD are fitted on those rows only and the
    whole matrix is transformed; this is the train/val discipline the protocol requires.
    Returns (X, fitted_on_train_flag).
    """
    vec = TfidfVectorizer(max_features=max_features, sublinear_tf=True, min_df=3,
                          stop_words="english", dtype=np.float64)
    fit_idx = np.arange(len(docs)) if train_idx is None else np.asarray(train_idx)
    vec.fit([docs[i] for i in fit_idx])
    Z = vec.transform(docs)
    svd = TruncatedSVD(n_components=dim, random_state=seed)
    svd.fit(Z[fit_idx])
    X = svd.fit_transform(Z) if train_idx is None else svd.transform(Z)
    X = Normalizer(copy=False).fit_transform(X) if train_idx is None else Normalizer().fit_transform(X)
    return X, svd.explained_variance_ratio_.sum()


def wos_split(y_leaf, test_size=0.3, seed=0):
    """Stratified train/test split by leaf label."""
    idx = np.arange(len(y_leaf))
    tr, te = train_test_split(idx, test_size=test_size, random_state=seed, stratify=y_leaf)
    return tr, te
