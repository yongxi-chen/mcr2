# Paper 2 — findings as they stand after round 17

Everything below is traceable to a committed CSV and the command in that round's `meta.json`.
Where a margin is not significant it is labelled as such.

## What the data supports

**A recursive configuration model whose leaf value is the MCR^2 coding rate recovers configuration
leaves far better than the same recursion with an unregularised Gaussian log-volume leaf.**

10 seeds, `d32-n010-r3` (8 true leaves), `equal_rank=3`, `dim=32`, `noise=0.1`, `n=3000`, normalized,
`reg_covar=1e-3`, `max_depth=2`, `max_children=4` (`round15/sweep.csv`):

| method | leaf ARI, overlap 0.0 | leaf ARI, overlap 0.5 |
|---|---|---|
| `induce_rate` (MCR^2 leaf) | **0.4163 +/- 0.0177** | **0.4128 +/- 0.0188** |
| `induce_nll` (log-volume leaf) | 0.2155 | 0.2470 |
| `induce_zero` (entropy only) | 0.000 | 0.000 |

Welch p = 2.7e-9 / 2.3e-6. The recursion never splits under the entropy-only leaf, and splits to the
capacity ceiling (16 leaves) under the unregularised log-volume leaf. This holds at `reg_covar` 1e-4,
1e-3 and 1e-2, both overlaps, and 3/5/10 seeds. It is the one claim here that survives all of them.

## What the data does not support

**That minimising the recursive coding rate learns a hierarchy better than a flat GMM whose `K` is
selected by the same criterion.**

| | `induce_rate` | `flat_select_S_total` | margin | p |
|---|---|---|---|---|
| overlap 0.0, 10 seeds | 0.4163 | 0.4097 | +0.0066 | 0.406 |
| overlap 0.5, 10 seeds | 0.4128 | 0.3930 | +0.0198 | 0.0135 |
| overlap 0.0, `reg_covar` 1e-4 | -- | -- | -- | 0.831 |
| overlap 0.0, `reg_covar` 1e-2 | 0.4213 | 0.4216 | -0.0003 | 0.911 |

The margin is significant in one cell of three regularisation values, absent in the other two, and
stratifying by induced leaf count localises it entirely to the 4-6-leaf bin. At 2-3 leaves the two
methods return the **identical tree** (ARI 0.4234 both, `overlap=0.5`). Extending the flat `K` grid to
`{2,3,4,5,6,8,10,14,20}` does not change the flat baseline (3.33 leaves, 0.4087 vs 0.4097), so the
capacity asymmetry is not the explanation.

## The mechanism

Sweeping `eps` in `R(Z,eps) = 0.5*logdet(I + p/(m*eps)*ZZ^T)` at fixed `reg_covar` traces three
regimes in the order the coding-rate reading predicts (`round17/sweep.csv`):

| `eps` | leaves | leaf ARI | regime |
|---|---|---|---|
| <= 1e-3 | 12.0 | 0.361 | over-splitting; the `eps->0` limit is 16 leaves / 0.2197 |
| 1e-2 - 1e-1 | 11.4 - 9.2 | 0.370 - 0.387 | transitioning |
| **0.5** | **3.8** | **0.4215** | usable |
| 1.0 | 3.0 | 0.4204 | usable |
| >= 5 | 1.0 | 0.0000 | collapse -- no split ever justified |

`eps` and the MDL penalty `lambda` from round 11 are two parameterisations of one regularisation: the
coding rate's `I + .` term already supplies the variance floor that `lambda*log(n)` was added to
approximate. The value of `eps` at which the recursion works (~0.5) is the value at which the flat
baseline works, and the two land on the same tree. That is the mechanism behind rounds 15/16.

## Boundaries

- **Synthetic data only.** 6-D Gaussian subspaces in `d=32` (rounds 2-7), 32-D subspaces in `d=64`
  (round 3). No real dataset has been run.
- **`induce_rate` is transductive**: it optimizes over the test batch jointly with the labels-free
  criterion, while K-Means/GMM are per-sample. Every comparison in this file is within the same
  inference mode, so the ablation is clean, but the matched-mode comparison against K-Means/GMM has
  only been run with `induce_predict_rate`.
- **The operating point is tuned.** `eps`, `reg_covar`, `equal_rank`, `max_depth`, `max_children` and
  the coarse partition were chosen on the same data the numbers are reported on. Every number here is
  therefore exploratory, and the final claim needs a split not used for any decision.
- **The hierarchy claim is untested on data that has a hierarchy.** Every dataset here is one flat
  level of leaves under a coarse group; the recursion has nothing to discover that the flat model does
  not also have.

## What would change the picture

A two-level taxonomy in which the coarse level is real but the leaf level is not recoverable from
marginals alone -- the regime where recursion should have something the flat model lacks. The current
synthetic line cannot produce that, which is why it is closed.
