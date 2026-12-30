# Paper 2 — findings as they stand after round 19

Everything below is traceable to a committed CSV and the command in that round's `meta.json`.
Where a margin is not significant it is labelled as such. Baseline numbers from the literature are
cited where they measure the same task; where they do not, that is stated.

## The finding

**On real data with a labelled hierarchy, a recursive configuration model learns the *hierarchy*
and not the *leaves*.** On WOS-11967 (7 coarse groups, 33 leaf topics) the recursion recovers the
coarse structure far better than any flat baseline, while on the leaf topics it is close to but
behind them. The coding-rate leaf functional is not what buys either result.

WOS-11967, `dim=32`, 3 seeds, test n=3591 (`round19/sweep.csv`):

| method | leaf ARI | leaves | `par_ari_matched` | `parent_recovery` |
|---|---|---|---|---|
| `kmeans_select` | **0.4783** | 35 | 0.1707 | 0.3030 |
| `flat_select_S_total` | 0.4723 | 35 | 0.3196 | 0.3333 |
| `flat_oracle_K` | 0.4700 | 33 | 0.2789 | 0.3333 |
| `induce_rate` | 0.4480 | 46.7 | **0.4971** | **0.7374** |
| `induce_nll` | 0.4440 | 49 | 0.4971 | 0.7374 |
| `ward_oracle` | 0.4284 | 33 | 0.4683 | 0.7576 |
| `flat_select_bic` | 0.1941 | 6.3 | 0.4991 | 0.7374 |

Leaf ARI: `induce_rate` is behind `kmeans_select` by −0.030 (p = 0.010), `flat_select_S_total` by
−0.024 (p = 0.042), `flat_oracle_K` by −0.022 (p = 0.034); ahead of `ward_oracle` by +0.020
(p = 0.21, not significant). `dim=64` (2 seeds) gives the same ordering with wider gaps
(−0.044 to −0.054 on leaves, p = 0.09-0.19).

Coarse level: `parent_recovery` +0.43 / +0.40 / +0.40 over the three flat baselines
(p = 0.010 / 0.012 / 0.006). The flat methods barely recover the 7 coarse groups (0.17-0.32 ARI);
the recursion recovers them at 0.50. `flat_select_bic` matches the recursion's coarse score only
by collapsing to 6.3 leaves — returning the coarse partition as its leaves, and scoring 0.194 on
leaves.

The mechanism is visible in the leaf counts: the recursion over-splits to 46-49 leaves against 33
true. Over-splitting costs leaf ARI and costs nothing at the coarse level, where the extra leaves
still sit under the right parent.

## What this corrects

**Round 15's "the coding rate is load-bearing" does not replicate on real data.** `induce_rate` vs
`induce_nll`: +0.004 leaf ARI (p = 0.60) at `dim=32`, and *identical* at `dim=64` (0.4271 both,
every metric equal). On synthetic subspaces the unregularised Gaussian leaf over-split
catastrophically — 16 leaves at the capacity ceiling, ARI 0.22 against the rate's 0.42 — which is
why the rate looked load-bearing. On WOS both functionals over-split to about the same degree, so
the rate's regularisation has nothing to protect against. **That claim is a property of the
synthetic generator, not of the method.**

## What the synthetic line established, and where it stops

On `hierarchical_subspaces` (leaves nested inside their parent's subspace) the recursion ties a
flat GMM whose `K` is selected by the same criterion: margin +0.007/+0.020, p = 0.406/0.0135 at 10
seeds, significant at one `reg_covar` of three, and confined to the 4-6-leaf bin. Extending the
flat `K` grid to 20 does not change it (`round15`, `round16`).

Round 17 explains the tie: `eps` in `R(Z,eps) = 0.5*logdet(I + p/(m*eps)*ZZ^T)` **is** the
regulariser. Sweeping it traces over-splitting (12 leaves / 0.361 at `eps <= 1e-3`), the usable
regime (3.8 leaves / 0.4215 at `eps=0.5`), and collapse (1 leaf / 0.0000 at `eps >= 5`). The
coding rate's `I + .` term supplies the variance floor that round 11's MDL `lambda*log(n)` was
added to approximate, so the flat baseline's tie is the same criterion at a different `eps`.

Round 18 built the generator the earlier rounds lacked — coarse groups separated in *location*,
leaves in *orientation* — and swept how far leaves move. The recursion beats the flat baselines
only where leaves differ purely in orientation, and even there only ties the flat model given the
*true* `K`: `leaf_shift=0` 0.861 vs 0.869 (p = 0.78), `leaf_shift=0.5` 0.892 vs 0.854 (p = 0.21).
From `leaf_shift >= 1.0` the flat model wins (p <= 0.04), and from `>= 2.0` decisively (p <= 0.002).
`induce_rate` and `induce_nll` are indistinguishable throughout.

## Boundaries

- **The leaf-level result is a loss, reported as one.** The recursion is significantly behind
  K-Means and the selected-`K` flat GMM at `dim=32`. It is ahead of Ward, not significantly.
- **The coarse-level advantage is not fully size-matched.** A method inducing more leaves gets more
  chances to place a true leaf's samples under the right parent, and the recursion induces 46-49
  leaves against the flat baselines' 33-35. `ward_oracle` induces exactly 33 and still scores
  0.468/0.758, so the advantage is not purely a leaf-count artefact — but it is not clean.
- **The features are weak.** TF-IDF + SVD(32) explains 9% of the variance and every method lands in
  a 0.43-0.48 band on leaves, so the leaf comparison may be dominated by feature quality rather
  than by the criterion.
- **`eps` has no headroom on WOS.** Exploratory sweep (test set, 1 seed): 0.4412 (`eps<=0.25`) →
  0.4552 (`eps=0.5`) → 0.2328 (`eps=1.0`) → 0.0000 (`eps>=2.0`). The operating point was fixed in
  rounds 14-18 before WOS was touched and sits at a narrow peak.
- **Data caveat.** The mirrored `Y.txt` has 33 leaf labels with per-group counts (5,3,5,5,5,5,5),
  whereas the HDLTex paper describes 7 x 5 = 35. `YL2.txt` (5 classes) is not a coarsening of `Y`
  or `YL1` and is unused.
- **Published WOS-11967 numbers are not comparable.** All of them are *supervised* classification
  accuracy — HDLTex 86.07%, DNN 80.02%, CNN 83.29%, SVM 80.65%, Bi-LSTM 92.81% — a different task
  and metric from the unsupervised ARI above. Cited as context only.
- **One real dataset.** WOS-11967 is the only real data run so far; the synthetic line is closed.

## What would change the picture

A stronger feature encoder, to separate "the criterion does not recover leaves" from "the features
do not contain them". And a second real taxonomy, to see whether the coarse-level advantage is a
property of WOS or of the method.
