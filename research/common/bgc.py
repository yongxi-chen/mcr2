"""BlurbGenreCollection-EN: a third real two-level taxonomy, deeper and more unbalanced (paper 2, round 22).

Source: <https://github.com/wanxueyao/BlurbGenreCollection-Dataset>, a reformatted version of the
BlurbGenreCollection-EN dataset from the Language Technology Group at Universitaet Hamburg
(<https://www.inf.uni-hamburg.de/en/inst/ab/lt/resources/data/blurb-genre-collection.html>).
Kept out of git under `data/bgc/` (see .gitignore).  Only `bgc_train.csv` is used.

The corpus is 58,715 book blurbs labelled with genre paths.  Three properties shape how it is used
here, and all three are recorded because they are restrictions, not conveniences:

1. **Multi-label, and the separator is a comma, not a pipe.**  A `Topics` field is a
   comma-separated list of `A>B>C` paths, and 25,157 of the 58,715 documents carry more than one.
   As with RCV1, a document's "true leaf" is then undefined, so only the **first** path is used.
   One genre name contains a comma itself -- `Crafts, Home & Garden` -- so it is replaced by a
   placeholder before splitting and restored afterwards; without that, 859 documents would be
   mislabelled as a spurious top-level group `Crafts`.

2. **Paths of unequal depth.**  Depths run 1 to 4, and 11,499 label instances are depth-1 (a
   top-level genre with no child).  Documents whose first path has depth < 2 are dropped, which
   leaves 49,464.  The two levels used here are therefore **level 1 (coarse) and level 2 (leaf)**,
   not "the deepest label": using the deepest label would put leaves at different levels of
   abstraction in the same comparison.

3. **At most `max_leaves_per_group` leaves per coarse group.**  The leaf counts per group are very
   unbalanced (Nonfiction 18, Fiction 13, Children's Books 2, Teen & Young Adult 9, Classics 3),
   and a depth-2 tree with `max_children=K` costs about `K^3` greedy fits, so the full 45-leaf tree
   is not representable at any feasible `K`.  Keeping the `max_leaves_per_group` most frequent
   leaves per group retains 88% of the documents at the default cap of 8 and makes the truth
   representable, so the recursion is limited by its criterion rather than by its capacity.  The
   cost is that the subsampled tree is more balanced than the original.

Result at the default cap: 5 coarse groups and 29 leaf genres over 43,647 documents.  This is the
contrast case to WOS-11967 (7 groups, 33 leaves, scientific abstracts) and RCV1-v2 (4 groups,
32 leaves, news): a different domain (book marketing copy), a deeper original hierarchy (up to 4
levels, 152 genres in the full corpus), and a much more unbalanced group structure.

Note: the repository's `hiearchy.json` is **incomplete** -- it lists 126 paths while the training
data uses more (the README claims 152 genres).  The hierarchy used here is therefore derived from
the label strings in the data itself, not read from that file.
"""
from __future__ import annotations

import csv
import os
from collections import Counter

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import Normalizer

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))), "data")
BGC_DIR = os.path.join(DATA_DIR, "bgc")

# a genre name that contains the label separator; see the module docstring, restriction 1
_COMMA_GENRE = "Crafts, Home & Garden"
_PH = "@@CRAFTS_HOME_GARDEN@@"


def _parse_topics(raw):
    """Split a `Topics` field into label paths, each a tuple of genre names.

    Returns an empty list for a blank field.  The comma-containing genre is protected by a
    placeholder so that the comma separator between *paths* is not confused with the comma inside
    that one genre name.
    """
    if not raw or not raw.strip():
        return []
    protected = raw.strip().replace(_COMMA_GENRE, _PH)
    out = []
    for part in protected.split(","):
        part = part.strip().replace(_PH, _COMMA_GENRE)
        if not part:
            continue
        segs = tuple(s.strip() for s in part.split(">") if s.strip())
        if segs:
            out.append(segs)
    return out


def load_bgc(max_leaves_per_group=8, root=None):
    """Load BGC as a two-level taxonomy: level 1 = coarse, level 2 = leaf.

    Returns (docs, y_leaf, y_coarse, parent_of_fine, leaf_names, coarse_names), the same signature
    as `common.rcv1.load_rcv1`.
    """
    root = root or BGC_DIR
    path = os.path.join(root, "bgc_train.csv")
    if not os.path.exists(path):
        raise RuntimeError("no BGC training file under " + root)

    with open(path, encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))

    # first pass: keep the first path of depth >= 2 from each document
    records = []          # (text, coarse, leaf)
    for row in rows:
        paths = _parse_topics(row.get("Topics"))
        deep = [p for p in paths if len(p) >= 2]
        if not deep:
            continue
        text = ((row.get("Title") or "") + " " + (row.get("Body") or "")).strip()
        if len(text) < 40:
            continue
        records.append((text, deep[0][0], deep[0][1]))

    # second pass: cap the leaves per coarse group at the most frequent ones
    per_group = {}
    for _, coarse, leaf in records:
        per_group.setdefault(coarse, Counter())[leaf] += 1
    keep = set()
    for coarse, cnt in per_group.items():
        for leaf, _ in cnt.most_common(max_leaves_per_group):
            keep.add((coarse, leaf))

    docs, coarse_seq, leaf_seq = [], [], []
    for text, coarse, leaf in records:
        if (coarse, leaf) not in keep:
            continue
        docs.append(text)
        coarse_seq.append(coarse)
        leaf_seq.append(leaf)

    coarse_names = sorted(set(coarse_seq))
    leaf_names = sorted(set(leaf_seq))
    cidx = {c: i for i, c in enumerate(coarse_names)}
    lidx = {l: i for i, l in enumerate(leaf_names)}
    y_coarse = np.array([cidx[c] for c in coarse_seq], dtype=int)
    y_leaf = np.array([lidx[l] for l in leaf_seq], dtype=int)
    parent_of_fine = np.zeros(len(leaf_names), dtype=int)
    for coarse, leaf in zip(y_coarse, y_leaf):
        parent_of_fine[leaf] = coarse
    return docs, y_leaf, y_coarse, parent_of_fine, leaf_names, coarse_names


def bgc_features(docs, dim=32, max_features=20000, seed=0, train_idx=None):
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


def bgc_split(y_leaf, test_size=0.3, seed=0):
    idx = np.arange(len(y_leaf))
    tr, te = train_test_split(idx, test_size=test_size, random_state=seed, stratify=y_leaf)
    return tr, te
