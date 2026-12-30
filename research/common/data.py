"""Synthetic data generators used by the two research lines.

Both generators have *known ground truth* (states / configurations / hierarchy), which
is what makes the round-1 exploratory experiments interpretable.  They are deliberately
cheap (numpy only) so that the 2-CPU sandbox can sweep many conditions.

`switching_system`  -- paper 1 (continuous zentropy state representation)
`hierarchical_subspaces` -- paper 2 (hierarchical configuration learning)
"""
from __future__ import annotations

import numpy as np


# --------------------------------------------------------------------------------------
# paper 1: regime switching continuous system
# --------------------------------------------------------------------------------------
def _sticky_transition(p, stay=0.9):
    """Markov chain over the configurations with stationary distribution `p`.

    With probability `stay` the chain keeps the current configuration, otherwise it is
    re-drawn from `p`.  This keeps the support of `p` (configurations with p_k = 0 are
    never visited) and makes `p` the exact stationary distribution.
    """
    p = np.asarray(p, dtype=np.float64)
    k = len(p)
    return stay * np.eye(k) + (1.0 - stay) * np.tile(p, (k, 1))


def switching_system(n_segments=240, seg_len=64, dim=6, n_modes=5, seed=0,
                     intrinsic_dims=(1, 3, 1, 1), mode_probs=None,
                     shared_modes=True, noise=0.1):
    """Segments of a regime-switching continuous system.

    Every *state* (regime) is a Markov chain over a set of *configurations* (modes).
    A mode is a low-dimensional affine subspace of ``R^dim``; observations inside a
    mode are ``center_k + A_k u + noise`` with ``u ~ N(0, I_r)`` and ``r`` the
    intrinsic dimension of that mode.  The coding rate of a mode therefore grows with
    ``r`` while its probability is controlled independently -- this is what makes it
    possible to ask whether the within-configuration rate carries information that the
    configuration probabilities do not.

    States 0 and 1 share the mode probabilities *and* the mode geometry; they differ
    only in the intrinsic dimension of the modes, so a representation built from
    configuration probabilities alone cannot separate them.

    Parameters:
        n_segments (int): number of segments (= samples of the downstream task).
        seg_len (int): observations per segment.
        dim (int): observation dimension.
        n_modes (int): number of configurations per state.
        seed (int): random seed.
        intrinsic_dims (tuple): intrinsic dimension of the modes of each state.
        mode_probs (list or None): stationary configuration probabilities per state.
        shared_modes (bool): if True all states share the same mode centers/subspaces
            (only the intrinsic dimension differs), otherwise each state has its own.
        noise (float): isotropic observation noise.

    Returns:
        X (array (n_segments, seg_len, dim)): the segments.
        y_state (array (n_segments,)): regime (state) label.
        y_mode (array (n_segments, seg_len)): configuration label of each observation
            (oracle, used only for diagnostics).
        meta (dict): mode centers, bases and the stationary probabilities.
    """
    rng = np.random.default_rng(seed)
    n_states = len(intrinsic_dims)
    if mode_probs is None:
        # a fixed geometric profile, truncated/extended to `n_modes`
        base = np.array([0.34, 0.22, 0.16, 0.12, 0.10, 0.06, 0.04, 0.03, 0.02, 0.01])
        if n_modes <= len(base):
            prof = base[:n_modes]
        else:
            prof = np.concatenate([base, np.full(n_modes - len(base), 1e-3)])
        prof = prof / prof.sum()
        mode_probs = [
            prof.copy(),
            None,   # state 1: identical to state 0 (the probability-only blind spot)
            prof[::-1].copy(),
            np.full(n_modes, 1.0 / n_modes),
        ]
    mode_probs = list(mode_probs)
    if mode_probs[1] is None:
        mode_probs[1] = mode_probs[0].copy()
    for s in range(n_states):
        p = np.asarray(mode_probs[s], dtype=np.float64)[:n_modes]
        mode_probs[s] = p / p.sum()

    # shared mode geometry (centers + orthonormal bases of the maximal intrinsic dim)
    max_r = int(max(intrinsic_dims))
    centers = rng.normal(scale=5.0, size=(n_modes, dim))
    bases = []
    for k in range(n_modes):
        Q, _ = np.linalg.qr(rng.normal(size=(dim, max_r)))
        bases.append(Q[:, :max_r])
    bases = np.asarray(bases)

    X = np.zeros((n_segments, seg_len, dim))
    y_state = np.zeros(n_segments, dtype=int)
    y_mode = np.zeros((n_segments, seg_len), dtype=int)
    meta = dict(centers=centers, bases=bases, mode_probs=np.asarray(mode_probs),
                intrinsic_dims=np.asarray(intrinsic_dims))

    for i in range(n_segments):
        s = i % n_states
        y_state[i] = s
        p = mode_probs[s]
        r = int(intrinsic_dims[s])
        P = _sticky_transition(p, stay=0.9)
        k = rng.choice(n_modes, p=p)
        for t in range(seg_len):
            if t > 0:
                k = rng.choice(n_modes, p=P[k])
            y_mode[i, t] = k
            u = rng.normal(size=r)
            x = centers[k] + bases[k][:, :r] @ u
            X[i, t] = x + noise * rng.normal(size=dim)
    return X, y_state, y_mode, meta


# --------------------------------------------------------------------------------------
# paper 2: hierarchical low-rank subspace data
# --------------------------------------------------------------------------------------
def hierarchical_subspaces(n_samples=2000, dim=32, coarse=(2, 2, 2), ranks=(2, 3, 4, 6),
                           noise=0.1, seed=0, overlap=0.0, equal_rank=None):
    """Two-level hierarchy of low-rank subspaces (coarse groups -> fine groups).

    Every fine group (leaf) lives on its own ``r``-dimensional subspace of ``R^dim``
    with a random orientation; leaves that share a coarse parent are generated with a
    partially shared subspace, which makes the hierarchy recoverable but not trivial.

    Parameters:
        n_samples (int): total number of samples.
        dim (int): ambient dimension.
        coarse (tuple): number of fine groups per coarse group (defines the tree).
        ranks (tuple): intrinsic dimension of the leaves (cycled).
        noise (float): isotropic noise level.
        seed (int): random seed.
        overlap (float): fraction of the parent subspace shared by its children
            (0 = children are independent random subspaces of the parent).
        equal_rank (int or None): if given, every leaf uses this intrinsic dimension
            instead of cycling through `ranks`.  This makes all leaves have the *same*
            norm in distribution, so L2-normalization no longer removes a cue -- which is
            what paper2 round 6 showed the varying-rank generator was leaking.  With
            `equal_rank` the leaves differ only in orientation.

    Returns:
        X (array (n, dim)): samples.
        y_fine (array (n,)): leaf (fine) label.
        y_coarse (array (n,)): coarse label.
        info (dict): ground-truth tree, parent map and subspace bases.
    """
    rng = np.random.default_rng(seed)
    n_coarse = len(coarse)
    n_fine = int(np.sum(coarse))

    # one random subspace per coarse group; the children live *inside* it, sharing
    # `overlap` of their directions with the parent basis when overlap > 0.
    parent_basis, child_basis, child_rank = [], [], []
    if equal_rank is not None:
        ranks = tuple([int(equal_rank)] * (len(coarse) * max(coarse) + 1))
    r_parent = min(dim, int(max(ranks)) + 2)
    for c in range(n_coarse):
        Q, _ = np.linalg.qr(rng.normal(size=(dim, r_parent)))
        parent_basis.append(Q)
        for f in range(coarse[c]):
            r = int(min(ranks[(c * max(coarse) + f) % len(ranks)], r_parent))
            k_shared = int(round(overlap * r))
            k_extra = r - k_shared
            if k_extra > 0:
                W, _ = np.linalg.qr(rng.normal(size=(r_parent, k_extra)))
                extra = Q @ W
            else:
                extra = np.zeros((dim, 0))
            shared = Q[:, :k_shared]
            B = np.concatenate([shared, extra], axis=1)
            B, _ = np.linalg.qr(B)
            child_basis.append(B[:, :r])
            child_rank.append(r)

    y_fine = np.repeat(np.arange(n_fine), n_samples // n_fine)
    extra = n_samples - len(y_fine)
    if extra > 0:
        y_fine = np.concatenate([y_fine, rng.integers(0, n_fine, size=extra)])
    rng.shuffle(y_fine)
    y_coarse = np.zeros(n_samples, dtype=int)
    start = 0
    parent_of_fine = np.zeros(n_fine, dtype=int)
    for c, cnt in enumerate(coarse):
        parent_of_fine[start:start + cnt] = c
        start += cnt
    y_coarse = parent_of_fine[y_fine]

    X = np.zeros((n_samples, dim))
    for i in range(n_samples):
        f = y_fine[i]
        B = child_basis[f]
        u = rng.normal(size=child_rank[f])
        X[i] = B @ u + noise * rng.normal(size=dim)

    info = dict(parent_of_fine=parent_of_fine, coarse_sizes=tuple(coarse),
                child_rank=np.asarray(child_rank), n_coarse=n_coarse, n_fine=n_fine,
                dim=dim, noise=noise)
    return X, y_fine, y_coarse, info


def switching_system_variant(n_segments=240, seg_len=64, dim=6, n_modes=5, seed=0,
                             variant='dim', r_low=1, r_high=3, scale=3.0, noise=0.1):
    """Two-state switching system with a *controlled* difference between the states.

    States 0 and 1 always share the configuration probabilities, so a probability-only
    representation is blind between them.  The `variant` argument controls *how* the two
    states differ geometrically, which is what makes it possible to ask whether the coding
    rate helps for the right reason:

    * ``'dim'``         -- state 1 has a larger intrinsic dimension (r_high vs r_low);
                           the coding rate differs, the orientation is shared.
    * ``'orientation'`` -- state 1 uses a *different* random basis with the same intrinsic
                           dimension; the coding rate is (in distribution) the same and the
                           orientation differs.  Negative control: the rate should not help.
    * ``'scale'``       -- state 1's modes are scaled up by `scale`; the coding rate differs
                           strongly, the orientation is shared.

    Returns the same structure as `switching_system`.
    """
    rng = np.random.default_rng(seed)
    base = np.array([0.34, 0.22, 0.16, 0.12, 0.10, 0.06, 0.04, 0.03, 0.02, 0.01])
    prof = base[:n_modes] if n_modes <= len(base) else np.concatenate(
        [base, np.full(n_modes - len(base), 1e-3)])
    prof = prof / prof.sum()

    centers = rng.normal(scale=5.0, size=(n_modes, dim))
    r_max = max(r_low, r_high)
    basis0, basis1 = [], []
    for k in range(n_modes):
        Q0, _ = np.linalg.qr(rng.normal(size=(dim, r_max)))
        Q1, _ = np.linalg.qr(rng.normal(size=(dim, r_max)))
        basis0.append(Q0)
        basis1.append(Q1)

    n_states = 2
    X = np.zeros((n_segments, seg_len, dim))
    y_state = np.zeros(n_segments, dtype=int)
    y_mode = np.zeros((n_segments, seg_len), dtype=int)
    for i in range(n_segments):
        st = i % n_states
        y_state[i] = st
        P = _sticky_transition(prof, stay=0.9)
        k = rng.choice(n_modes, p=prof)
        for t in range(seg_len):
            if t > 0:
                k = rng.choice(n_modes, p=P[k])
            y_mode[i, t] = k
            if variant == 'dim':
                r = r_low if st == 0 else r_high
                B = basis0[k][:, :r]
                sc = 1.0
            elif variant == 'orientation':
                r = r_low
                B = (basis0[k] if st == 0 else basis1[k])[:, :r]
                sc = 1.0
            elif variant == 'scale':
                r = r_low
                B = basis0[k][:, :r]
                sc = 1.0 if st == 0 else scale
            else:
                raise ValueError(variant)
            u = rng.normal(size=r)
            X[i, t] = centers[k] + sc * (B @ u) + noise * rng.normal(size=dim)
    meta = dict(centers=centers, basis0=np.asarray(basis0), basis1=np.asarray(basis1),
                mode_probs=np.vstack([prof, prof]), variant=variant, r_low=r_low,
                r_high=r_high, scale=scale)
    return X, y_state, y_mode, meta


def taxonomy_subspaces(n_samples=2000, dim=32, coarse=(2, 3, 5), ranks=(3,), noise=0.1,
                       seed=0, parent_sep=4.0, leaf_shift=1.0, equal_rank=3, leaf_scale=1.0):
    """Two-level taxonomy: coarse groups separated in *location*, leaves in *orientation*.

    This is the generator paper2 round 18 was written for.  `hierarchical_subspaces` nests
    every leaf inside its parent's subspace, so the whole tree is one kind of object and a
    flat GMM with enough components can represent it directly -- which is why rounds 15/16
    found the recursion and the flat baseline tied.  A taxonomy is different: the coarse
    level and the leaf level are separated by *different kinds* of variation.

    * coarse group ``c`` has centre ``parent_sep * u_c`` for a random unit ``u_c``, so the
      coarse level is a location split and is easy to see marginally;
    * leaf ``(c, f)`` has centre ``parent_centre + leaf_shift * v_{c,f}`` and lives on its
      own random ``r``-dimensional subspace ``B_{c,f}``.

    With ``leaf_shift`` large the leaves are also location-separated and a flat model has no
    disadvantage.  With ``leaf_shift`` small the leaves of a parent nearly coincide in
    location and differ only in orientation, so the leaf structure is only visible *after*
    conditioning on the parent -- the regime where a top-down recursion should have something
    a flat mixture does not.

    The number of leaves per parent varies (``coarse``), which a flat model with a single
    ``K`` cannot match.

    Parameters:
        n_samples (int): total number of samples.
        dim (int): ambient dimension.
        coarse (tuple): number of leaves per coarse group (defines the tree).
        ranks (tuple): intrinsic dimension of the leaves (cycled) when `equal_rank` is None.
        noise (float): isotropic observation noise.
        seed (int): random seed.
        parent_sep (float): distance between coarse-group centres.
        leaf_shift (float): how far a leaf centre moves from its parent centre.  0 means the
            leaves differ only in orientation.
        equal_rank (int or None): if given, every leaf uses this intrinsic dimension.
        leaf_scale (float): extent of a leaf along each of its own directions.

    Returns:
        X (array (n, dim)): samples.
        y_fine (array (n,)): leaf label.
        y_coarse (array (n,)): coarse label.
        info (dict): ground-truth tree, parent map, centres and subspace bases.
    """
    rng = np.random.default_rng(seed)
    n_coarse = len(coarse)
    n_fine = int(np.sum(coarse))

    # coarse centres: random directions, well separated
    U = rng.normal(size=(n_coarse, dim))
    U /= np.linalg.norm(U, axis=1, keepdims=True)
    parent_center = parent_sep * U

    child_basis, child_center, parent_of_fine, child_rank = [], [], [], []
    for c in range(n_coarse):
        for f in range(coarse[c]):
            r = int(equal_rank if equal_rank is not None else ranks[f % len(ranks)])
            B, _ = np.linalg.qr(rng.normal(size=(dim, r)))
            v = rng.normal(size=dim)
            v /= np.linalg.norm(v)
            child_basis.append(B)
            child_center.append(parent_center[c] + leaf_shift * v)
            parent_of_fine.append(c)
            child_rank.append(r)

    y_fine = np.repeat(np.arange(n_fine), n_samples // n_fine)
    extra = n_samples - len(y_fine)
    if extra > 0:
        y_fine = np.concatenate([y_fine, rng.integers(0, n_fine, size=extra)])
    rng.shuffle(y_fine)
    y_coarse = np.asarray(parent_of_fine)[y_fine]

    X = np.zeros((n_samples, dim))
    for i in range(n_samples):
        k = int(y_fine[i])
        B = child_basis[k]
        z = rng.normal(size=B.shape[1])
        X[i] = child_center[k] + leaf_scale * (B @ z) + noise * rng.normal(size=dim)

    info = dict(n_coarse=n_coarse, coarse=tuple(coarse), n_fine=n_fine,
                parent_of_fine=np.asarray(parent_of_fine),
                parent_center=parent_center, child_center=np.asarray(child_center),
                child_basis=np.asarray(child_basis), child_rank=np.asarray(child_rank),
                leaf_shift=leaf_shift, parent_sep=parent_sep)
    return X, y_fine, y_coarse, info
