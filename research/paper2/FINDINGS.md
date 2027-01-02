# Paper 2 — findings as they stand after round 19

Everything below is traceable to a committed CSV and the command in that round's `meta.json`.
Where a margin is not significant it is labelled as such. Baseline numbers from the literature are
cited where they measure the same task; where they do not, that is stated.

## The finding

**Across two real taxonomies, a recursive configuration model assigns true leaves to the correct
parent better than flat methods do — and does not recover leaves, nor produce a better parent
partition than Ward.** The coding-rate leaf functional is not what buys any of it.

WOS-11967 (7 coarse groups, 33 leaf topics), `dim=32`, 3 seeds, test n=3591
(`round19/sweep.csv`):

| method | leaf ARI | leaves | `par_ari_matched` | `parent_recovery` |
|---|---|---|---|---|
| `kmeans_select` | **0.4783** | 35 | 0.1707 | 0.3030 |
| `flat_select_S_total` | 0.4723 | 35 | 0.3196 | 0.3333 |
| `flat_oracle_K` | 0.4700 | 33 | 0.2789 | 0.3333 |
| `induce_rate` | 0.4480 | 46.7 | **0.4971** | 0.7374 |
| `induce_nll` | 0.4440 | 49 | 0.4971 | 0.7374 |
| `ward_oracle` | 0.4284 | 33 | 0.4683 | **0.7576** |
| `flat_select_bic` | 0.1941 | 6.3 | 0.4991 | 0.7374 |

RCV1-v2 (4 coarse groups, 32 leaf topics), `dim=32`, 3 seeds, test n=3575
(`round20/sweep.csv`):

| method | leaf ARI | leaves | `par_ari_matched` | `parent_recovery` |
|---|---|---|---|---|
| `flat_oracle_K` | **0.3570** | 32 | −0.0219 | 0.3125 |
| `kmeans_select` | 0.3557 | 35 | −0.0219 | 0.3750 |
| `ward_oracle` | 0.3532 | 32 | **0.3987** | 0.5938 |
| `flat_select_S_total` | 0.3368 | 35 | −0.0195 | 0.3229 |
| `flat_select_bic` | 0.3296 | 10 | 0.0779 | 0.5729 |
| `induce_rate` | 0.2654 | 58.3 | 0.1631 | **0.6354** |
| `induce_nll` | 0.2583 | 64 | 0.1631 | 0.6354 |

What replicates across both, and what does not:

| | WOS | RCV1 |
|---|---|---|
| leaf ARI, `induce_rate` | 0.448 | 0.265 |
| leaf ARI, best flat | 0.478 (K-Means) | 0.357 (oracle-K GMM) |
| leaf gap | −0.030 (p = 0.010) | −0.090 (p < 0.001) |
| `par_ari_matched`, `induce_rate` | **0.497** (best of all) | 0.163 (**loses to Ward's 0.399**) |
| `parent_recovery`, `induce_rate` | 0.737 (Ward 0.758) | **0.635** (best of all) |
| `induce_rate` vs `induce_nll` | +0.004 (p = 0.60) | +0.007 (p = 0.36) |

- **Leaves: the recursion loses on both, significantly, and by more on RCV1.** It over-splits to
  46.7 leaves against 33 true on WOS and 58.3 against 32 on RCV1 — the second at the
  `max_depth x max_children` ceiling. Over-splitting costs leaf ARI and costs nothing at the coarse
  level, where the extra leaves still sit under the right parent.
- **`parent_recovery`: the recursion is at or near the top on both** (p = 0.004-0.012 over the flat
  baselines). This is the one coarse result that replicates.
- **`par_ari_matched`: does not replicate.** The recursion wins it outright on WOS and loses to Ward
  on RCV1. The WOS coarse win was real but metric- and dataset-specific.
- **The coding-rate leaf contributes nothing on either** (+0.004 and +0.007, both n.s.).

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
- **The features are weak.** TF-IDF + SVD(32) explains 6.2% of the variance on WOS (9.0% at `dim=64`, 12.2% on RCV1) and every method lands in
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
