"""Tree utilities: recursive zentropy, tree comparison and tree selection.

A tree is a nested dict::

    {'children': [node, ...]}                  # internal node
    {'indices': array-like, 'leaf': True}      # leaf (row indices into Z)

The recursive (stacked) entropy of a node is

    S(v) = kb * H(p_children(v)) + sum_c p_c(v) * S(c)

with ``S(leaf) = R(Z_leaf, eps)`` (MCR^2 coding rate) and ``p_c(v)`` the fraction of the
samples reaching ``v`` that go to child ``c``.  ``S(root)`` is therefore the total
description length of the data under the tree: path entropy at every internal node plus
residual coding rate inside the leaves.  See `common/rate.py::tree_zentropy` for the
same recursion expressed on a plain dict tree; this module adds the pieces needed to
*compare* and *select* trees.
"""
from __future__ import annotations

import numpy as np

from .rate import coding_rate, entropy


def leaf_indices(node):
    """Return the row indices of all leaves below `node`."""
    if node.get('children'):
        out = []
        for c in node['children']:
            out.extend(leaf_indices(c))
        return out
    return list(node['indices'])


def tree_sizes(node):
    """Sample count reaching every node, keyed by ``id(node)``."""
    sizes = {}

    def visit(n):
        if not n.get('children'):
            sizes[id(n)] = len(n['indices'])
            return sizes[id(n)]
        s = sum(visit(c) for c in n['children'])
        sizes[id(n)] = s
        return s

    visit(node)
    return sizes


def tree_entropy_decomposition(tree, eps=0.5, centered=False, normalize=False, kb=1.0):
    """Split ``S(root)`` into the path-entropy part and the residual-rate part.

    Returns:
        dict with ``path`` (sum of the weighted child entropies), ``residual``
        (sum of the weighted leaf rates) and ``total = path + residual``.
    """
    path = 0.0
    residual = 0.0
    sizes = tree_sizes(tree)
    Z = None  # rates are computed lazily from the leaves

    def visit(n, w):
        nonlocal path, residual
        if not n.get('children'):
            residual += w * coding_rate(np.asarray(n['Z']), eps=eps, centered=centered,
                                        normalize=normalize)
            return
        counts = np.array([sizes[id(c)] for c in n['children']], dtype=float)
        p = counts / counts.sum()
        path += w * kb * entropy(p)
        for c, ww in zip(n['children'], p):
            visit(c, w * ww)

    visit(tree, 1.0)
    return dict(path=float(path), residual=float(residual), total=float(path + residual))


def attach_features(tree, Z):
    """Attach the feature rows to every leaf (needed by `tree_entropy_decomposition`)."""
    def visit(n):
        if not n.get('children'):
            n['Z'] = Z[np.asarray(n['indices'])]
            return
        for c in n['children']:
            visit(c)
    visit(tree)
    return tree


def leaves_of(tree):
    """Flatten the leaves of a tree (left to right)."""
    out = []
    def visit(n):
        if not n.get('children'):
            out.append(n)
            return
        for c in n['children']:
            visit(c)
    visit(tree)
    return out


def leaf_labels(tree, n_samples):
    """Assign every sample the index of its leaf (a flat clustering)."""
    y = np.zeros(n_samples, dtype=int)
    for i, leaf in enumerate(leaves_of(tree)):
        y[np.asarray(leaf['indices'])] = i
    return y


def parent_labels(tree, n_samples):
    """Assign every sample the index of its leaf's parent (a flat clustering).

    Parent indices are assigned to the internal nodes *below* the root, in left-to-right
    order, so that the returned labels are comparable with a coarse grouping of the
    leaves.  A leaf that hangs directly off the root gets label ``-1``.
    """
    y = np.full(n_samples, -1, dtype=int)
    counter = [0]

    def visit(n, parent_id):
        if not n.get('children'):
            if parent_id is not None:
                y[np.asarray(n['indices'])] = parent_id
            return
        if parent_id is None:
            # root: its children are the parents
            for c in n['children']:
                pid = counter[0]
                counter[0] += 1
                visit(c, pid)
        else:
            for c in n['children']:
                visit(c, parent_id)

    visit(tree, None)
    return y


def n_leaves(tree):
    return len(leaves_of(tree))


def depth(tree):
    d = 0
    node = tree
    while node.get('children'):
        node = node['children'][0]
        d += 1
    return d


def branching(tree):
    """Sorted list of the branching factors of the internal nodes."""
    out = []
    def visit(n):
        if n.get('children'):
            out.append(len(n['children']))
            for c in n['children']:
                visit(c)
    visit(tree)
    return sorted(out)
