"""Coding rates, rate reduction and (continuous) zentropy.

Conventions
-----------
Two reference implementations define the two quantities that are glued together here;
they are *not* interchangeable and both conventions are kept explicit:

1. **MCR^2 coding rate** (this repository, `loss.py`): for features
   ``Z = [z_1, ..., z_m]`` with ``z_i in R^p`` (in this repository the network output
   is L2-normalized),

       R(Z, eps) = 1/2 * logdet( I_p + gam1 * p/(m*eps) * Z Z^T )          (uncentered)

   with ``eps`` being ``eps^2`` of the paper (default 0.5) and ``gam1`` a scale inside
   the log-det (default 1).  The rate is in *nats*.  The repository always uses the
   uncentered form; a centered variant is provided here because it is a different
   model version and must not be mixed silently with the uncentered one.

   The compression term of MCR^2 is

       R_c(Z | Pi) = sum_j (m_j / m) * R(Z_j, eps)          with m_j = |Z_j|,

   i.e. exactly the *mixture-average* of the per-configuration coding rates, and the
   objective maximises the **rate reduction**

       dR(Z, Pi) = R(Z) - R_c(Z | Pi) = R(Z) - sum_j p_j R(Z_j),   p_j = m_j / m.

2. **Zentropy / stacked entropy** (ZENN, `yongxi-chen/ZENN`, see
   `Fe3Pt/CZ_1D_Fe3pt.py` and `Image_Classification/CIFAR10/ViT-B:32/
   CZnew4_LT_image_ddp.py`): the total entropy of a system whose micro-states are
   grouped into configurations ``k`` with probability ``p_k`` and intrinsic
   (internal) entropy ``S_k`` is

       S_z = kb * H(p) + sum_k p_k S_k ,        H(p) = -sum_k p_k log p_k ,

   and the model output is the free energy ``F = U - T S_z`` with
   ``U = sum_k p_k E_k``.  Configurations are formed by a Boltzmann-like posterior
   ``p_k ~ exp(-(E_k - T S_k)/(kb (T + eps)) - (S_k/(100 kb))^2)``.

Continuous extension used in this project
----------------------------------------
The discrete internal entropy ``S_k`` of a configuration is replaced by the coding
rate of the continuous features that belong to it,

       S_k  ->  R(Z_k, eps) ,

so that the **continuous zentropy** of a configuration distribution is

       S_z(p, Z) = kb * H(p) + sum_k p_k R(Z_k, eps)          (kb = 1 by default).

Note the structural identity with MCR^2: ``sum_k p_k R(Z_k)`` *is* the MCR^2
compression term and ``R(Z) - sum_k p_k R(Z_k)`` *is* the rate reduction, i.e.

       R(Z) = S_z(p, Z) - kb*H(p) + dR(Z, Pi)   (when the p_j are the hard counts),

so maximising the rate reduction is the same as maximising the *between-configuration*
part of the continuous zentropy.  This module keeps the three objects separate so that
ablations can switch them on and off independently.

Hierarchical (recursive) zentropy
---------------------------------
For a tree ``T`` whose leaves carry feature sets, the recursion is

       S(v) = H(p_children(v)) + sum_c p_c(v) S(c),      S(leaf) = R(Z_leaf),

which is the (rate-distortion) description length of the data under the recursive
partition: first encode the path through the tree, then encode the residual inside the
leaf.  Over-splitting inflates the path-entropy terms, under-splitting inflates the
leaf rates, so minimising ``S(root)`` is a principled tree-selection criterion.
"""
from __future__ import annotations

import numpy as np

__all__ = [
    'coding_rate', 'rate_reduction', 'entropy', 'zentropy', 'tree_zentropy',
    'soft_entropy', 'mixture_entropy',
]


def _as_matrix(Z):
    Z = np.asarray(Z, dtype=np.float64)
    if Z.ndim != 2:
        raise ValueError('Z must be a (m, p) matrix, got shape {}'.format(Z.shape))
    return Z


def coding_rate(Z, eps=0.5, gam1=1.0, centered=False, normalize=False,
                return_components=False):
    """MCR^2 coding rate of a set of feature vectors.

    Parameters:
        Z (array (m, p)): one feature vector per row.
        eps (float): ``eps^2`` of the paper (default 0.5).
        gam1 (float): scale inside the log-det (default 1.0, the supervised setting).
        centered (bool): subtract the mean before forming ``Z Z^T`` (a *different*
            model version; the MCR^2 repository uses ``centered=False``).
        normalize (bool): L2-normalize the rows first (what the MCR^2 networks do).
        return_components (bool): also return the eigenvalues of the scatter matrix.

    Returns:
        rate (float): ``R(Z, eps)`` in nats.
    """
    Z = _as_matrix(Z)
    m, p = Z.shape
    if m < 2:
        return 0.0 if not return_components else (0.0, np.zeros(0))
    if normalize:
        norms = np.linalg.norm(Z, axis=1, keepdims=True)
        Z = Z / np.maximum(norms, 1e-12)
    if centered:
        Z = Z - Z.mean(axis=0, keepdims=True)
    # scatter matrix, p x p; use the smaller side for the eigen-decomposition
    scatter = Z.T @ Z                                  # p x p, trace = sum ||z||^2
    evals = np.linalg.eigvalsh(scatter)
    evals = np.maximum(evals, 0.0)
    rate = 0.5 * np.sum(np.log1p(gam1 * (p / (m * eps)) * evals))
    if return_components:
        return float(rate), evals
    return float(rate)


def entropy(p, kb=1.0):
    """Shannon entropy of a (discrete) distribution, ``H(p) = -sum p log p``."""
    p = np.asarray(p, dtype=np.float64).ravel()
    p = p[p > 0]
    return float(-kb * np.sum(p * np.log(p)))


def soft_entropy(logits_or_probs, kb=1.0):
    """Entropy of a *soft* assignment matrix (rows sum to 1).

    Used when the configuration probabilities come from a probabilistic model
    (GMM posterior / gating network) instead of hard counts.  The returned value is
    the mean per-sample entropy ``E_i H(p_{i,:})``, i.e. the conditional entropy of
    the configuration given the sample.
    """
    P = np.asarray(logits_or_probs, dtype=np.float64)
    if P.ndim == 1:
        return entropy(P, kb=kb)
    P = np.clip(P, 1e-12, 1.0)
    P = P / P.sum(axis=1, keepdims=True)
    return float(-kb * np.mean(np.sum(P * np.log(P), axis=1)))


def zentropy(p, rates, kb=1.0):
    """Continuous zentropy ``S_z = kb*H(p) + sum_k p_k R_k``.

    Parameters:
        p (array (k,)): configuration probabilities (hard counts / m or a posterior mean).
        rates (array (k,)): per-configuration coding rates ``R(Z_k, eps)``.
        kb (float): Boltzmann constant of ZENN (1.0 keeps the coding-rate units).
    """
    p = np.asarray(p, dtype=np.float64).ravel()
    rates = np.asarray(rates, dtype=np.float64).ravel()
    if p.shape != rates.shape:
        raise ValueError('p and rates must have the same length')
    return float(kb * entropy(p) + np.sum(p * rates))


def mixture_entropy(p_hard, p_soft=None, kb=1.0):
    """Total entropy of a mixture: ``kb*H(mean p) + sum_k mean(p_k) H_k``.

    ``p_hard`` are the empirical configuration frequencies, ``p_soft`` (optional) the
    per-sample posterior matrix, whose mean is used instead of the hard counts when
    given.
    """
    if p_soft is not None:
        p = np.asarray(p_soft, dtype=np.float64).mean(axis=0)
    else:
        p = np.asarray(p_hard, dtype=np.float64).ravel()
        p = p / p.sum()
    return float(kb * entropy(p))


def rate_reduction(Z, labels, eps=0.5, gam1=1.0, centered=False, normalize=False,
                   num_classes=None):
    """MCR^2 rate reduction ``dR = R(Z) - sum_j p_j R(Z_j)``.

    Parameters:
        Z (array (m, p)): features.
        labels (array (m,)): configuration membership (hard assignment).
        num_classes (int): number of configurations (default: max label + 1).

    Returns:
        dict with ``R`` (expansion), ``Rc`` (compression), ``dR`` (reduction) and
        ``H`` (entropy of the configuration frequencies).
    """
    Z = _as_matrix(Z)
    labels = np.asarray(labels).ravel().astype(int)
    if num_classes is None:
        num_classes = int(labels.max()) + 1
    kw = dict(eps=eps, gam1=gam1, centered=centered, normalize=normalize)
    R = coding_rate(Z, **kw)
    Rc, weights, rates = 0.0, [], []
    m = Z.shape[0]
    for j in range(num_classes):
        idx = labels == j
        if idx.sum() == 0:
            continue
        rj = coding_rate(Z[idx], **kw)
        rates.append(rj)
        weights.append(idx.sum() / m)
        Rc += (idx.sum() / m) * rj
    w = np.asarray(weights)
    return dict(R=R, Rc=Rc, dR=R - Rc, H=entropy(w),
                rates=np.asarray(rates), p=w,
                z=zentropy(w, np.asarray(rates)))


def tree_zentropy(tree, Z, eps=0.5, centered=False, normalize=False, kb=1.0):
    """Recursive (hierarchical) zentropy of a configuration tree.

    Parameters:
        tree (dict): nested description of the tree.  A node is a dict with keys
            ``'children'`` (list of nodes) and optionally ``'leaf'`` (bool).  The root
            node is given directly.  Probabilities of the children of a node are
            computed from the sample counts of the samples that reach it.
        Z (array (m, p)): all features (rows are addressed by the sample indices
            stored in the leaves).
        eps, centered, normalize, kb: see `coding_rate` / `zentropy`.

    The leaves must carry an ``'indices'`` key with the row indices of ``Z`` that
    belong to them.  Returns the total ``S(root)`` and a per-level breakdown.
    """
    kw = dict(eps=eps, centered=centered, normalize=normalize)

    def visit(node, weight):
        idx = node.get('indices')
        if idx is None or node.get('leaf', False) or not node.get('children'):
            r = coding_rate(Z[np.asarray(idx)], **kw) if idx is not None else 0.0
            return weight * r, {0: weight * r}, 1
        children = node['children']
        counts = np.array([len(np.asarray(c['indices'])) for c in children],
                          dtype=np.float64)
        p = counts / counts.sum()
        total, breakdown, depth = kb * weight * entropy(p), {0: kb * weight * entropy(p)}, 0
        for c, w in zip(children, p):
            sub, sub_break, sub_depth = visit(c, weight * w)
            total += sub
            for lvl, val in sub_break.items():
                breakdown[lvl + 1] = breakdown.get(lvl + 1, 0.0) + val
            depth = max(depth, sub_depth + 1)
        return total, breakdown, depth

    total, breakdown, depth = visit(tree, 1.0)
    return dict(total=float(total), breakdown=breakdown, depth=depth)
