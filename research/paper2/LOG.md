# Paper 2 — hierarchical learning of continuous configurations

**Research question.** When the configuration partition *and* its hierarchy are unknown,
can probability models + coding rate + recursion learn a meaningful configuration tree —
and under what conditions does that work, become ambiguous, or fail?

**What is being tested, precisely.** The recursive zentropy

```
S(v) = H(p_children(v)) + Σ_c p_c(v) S(c),      S(leaf) = R(Z_leaf, ε)
```

is used as a **tree-selection criterion**: given a family of candidate trees built by
recursive GMM, does minimising `S(root)` recover the true tree better than (i) an
entropy-only criterion, (ii) a rate-only criterion, (iii) a likelihood/BIC criterion, and
(iv) flat clustering with the true number of leaves?

**Model versions kept separate.** `S_total` (full recursion), `S_path` (entropy only — the
coding-rate term ablated), `S_resid` (residual rate only — the recursion/path term
ablated), `bic` (likelihood baseline on the equivalent flat mixture), `flat_gmm_trueK`
(external strong baseline that knows the true number of leaves). All rates are the
uncentered MCR² convention with `ε = 0.5`.

**Inference mode.** *Transductive* for the candidate trees (each candidate is fitted
jointly on the whole evaluation set) and *transductive* for the criteria (they are
evaluated on the same data). This is stated explicitly: the baselines are given the same
access, so the comparison is fair, but none of these numbers are inductive claims.

**Oracle reference.** The true tree is evaluated with the same metrics and its `S(root)`
is reported as `true_S_total`; it is a reference, not a candidate for selection.

---

## Round 1 — does `S(root)` select the right tree?

**What was verified.** On data with a known two-level hierarchy, does minimising `S(root)`
over a family of recursive-GMM candidate trees recover the true tree?

**Data.** `common.data.hierarchical_subspaces` — 3 coarse groups × 2 fine groups = 6
leaves in `R^32`; each leaf is a low-rank subspace of its parent's subspace (ranks 2–6);
`noise = 0.1`, `overlap = 0.0` (children are independent random subspaces of the parent);
`n = 2000`.

**Candidate family.** Recursive GMM with branching factors `(2,), (3,), (4,), (5,), (6,),
(2,2), (2,3), (3,2), (2,4), (4,2), (2,2,2), (3,3), (2,3,2)`, plus flat KMeans(K=6) and
flat GMM(K=6).

**What changed.** First round of this line: nothing inherited.

**Metrics.** Leaf ARI / matched ACC / NMI, coarse (parent) ARI / matched ACC / NMI,
parent recovery (majority-vote predicted parent of each true leaf, then label-matched
accuracy), `n_leaves`, depth, branching.

**Run configuration.**
```
.venv/bin/python research/paper2/exp1_hierarchy_recovery.py \
    --n_samples 2000 --dim 32 --noise 0.1 --overlap 0.0 --seed 0 --eps 0.5
```
Results: `research/paper2/results/round01/{candidates.csv, selection.csv, meta.json,
fig_criteria.png, fig_quality.png}`.

**What actually happened.** Selection outcome:

| criterion | selected | leaves | leaf ARI | coarse ARI | parent recovery |
|---|---|---|---|---|---|
| `S_total` | `rgmm_2x3` | 6 | 0.963 | 0.440 | 0.667 |
| `S_path` | `rgmm_2` | 2 | 0.325 | 0.440 | 0.000 |
| `S_resid` | `rgmm_2x3x2` | 12 | 0.608 | 0.440 | 0.667 |
| `bic` | `rgmm_2x3` | 6 | 0.963 | 0.440 | 0.667 |

Oracle reference (true tree): `S_total` 15.669, leaf ARI 1.0, coarse ARI 1.0, parent
recovery 1.0. The selected `rgmm_2x3` has `S_total` 15.659 — *lower* than the true tree's
15.669, i.e. the criterion prefers a tree that is wrong at the coarse level.

Full candidate table (`candidates.csv`): flat `gmm_6` / `rgmm_6` reach the best leaf ARI
(0.968) at `S_total` 15.660; `rgmm_4x2` (8 leaves) reaches the best coarse ARI (0.843) at
`S_total` 15.820. `kmeans_6` is catastrophic (leaf ARI 0.065) — KMeans is the wrong
baseline for subspace-structured data, GMM with full covariance is the right one.

**Initial interpretation.** `S(root)` does identify the correct *number of leaves* (6) and
a good *flat* clustering, but it does **not** recover the coarse structure: the true tree
is not the minimiser, and the minimiser is tied with plain flat GMM. The two ablations
behave as the theory predicts — entropy-only collapses to the shallowest tree, rate-only
expands to the deepest — so both terms are necessary, but their balance is too flat to
discriminate a 15.659 tree from a 15.669 tree. BIC selects the same tree, so `S_total`
shows no advantage over a likelihood baseline here.

**Alternative explanations.** (i) With `overlap = 0` the children are *independent*
subspaces of the parent, so the coarse grouping is not identifiable from the leaf
structure at all — a flat clustering with the right K is the correct answer and there is
nothing for a hierarchy criterion to add. (ii) The candidate family may be too coarse: all
candidates are built by recursive GMM with a fixed branching grid, so the true
`(2,2,2,3)`-branching tree is not in the family. (iii) `S_total` is dominated by the
residual term (~13.9 of ~15.7), so the path term (~1.8) has little leverage.

**Next action.** Round 2: sweep the conditions that should make the hierarchy *identifiable
and necessary* — above all `overlap` (children sharing directions with their parent), plus
noise, ambient dimension and sample size — and check where `S_total` beats BIC and flat
GMM.

---

## Round 2 — hard-condition sweep

**What was verified.** Under which conditions does the recursive-zentropy criterion help,
and where does it become ambiguous or fail?

**What changed.** One condition at a time from a base of
`n_samples=2000, dim=32, noise=0.1, overlap=0.0`:
`noise ∈ {0.1, 0.3, 0.6}`, `dim ∈ {16, 32, 64}`, `overlap ∈ {0.0, 0.5, 0.9}`,
`n_samples ∈ {500, 2000, 8000}`. Two seeds per cell. Candidate family, criteria and
metrics identical to round 1.

**Baselines / versions compared.** `S_total`, `S_path`, `S_resid`, `bic`,
`flat_gmm_trueK`.

**Metrics.** Mean over seeds of leaf ARI, coarse ARI, parent recovery, and the margin
`S_total(selected) − S_total(true tree)`.

**Run configuration.**
```
.venv/bin/python research/paper2/exp2_conditions.py --seeds 0 1 --eps 0.5
```
Results: `research/paper2/results/round02/{sweep.csv, sweep_mean.csv, meta.json,
fig_leaf_ari.png, fig_par_ari.png}`.

**What actually happened.** Mean leaf ARI of the selected tree (2 seeds):

| condition | value | `S_total` | `S_path` | `S_resid` | `bic` | `flat_gmm_trueK` |
|---|---|---|---|---|---|---|
| noise | 0.1 | **0.906** | 0.318 | 0.731 | 0.750 | 0.842 |
| noise | 0.3 | 0.460 | 0.233 | 0.253 | 0.233 | **0.499** |
| noise | 0.6 | 0.025 | 0.049 | 0.025 | 0.049 | 0.019 |
| dim | 16 | **0.965** | 0.303 | 0.738 | 0.881 | 0.881 |
| dim | 32 | **0.906** | 0.318 | 0.731 | 0.750 | 0.842 |
| dim | 64 | 0.381 | 0.290 | 0.306 | 0.290 | **0.417** |
| overlap | 0.0 | **0.906** | 0.318 | 0.731 | 0.750 | 0.842 |
| overlap | 0.5 | **0.919** | 0.273 | 0.844 | 0.550 | 0.673 |
| overlap | 0.9 | 0.544 | 0.274 | 0.285 | 0.544 | 0.505 |
| n_samples | 500 | 0.346 | 0.318 | 0.346 | **0.365** | 0.209 |
| n_samples | 2000 | **0.906** | 0.318 | 0.731 | 0.750 | 0.842 |
| n_samples | 8000 | **0.980** | 0.296 | 0.676 | 0.951 | 0.980 |

Mean coarse ARI, selected tree:

| condition | value | `S_total` | `bic` | `flat_gmm_trueK` |
|---|---|---|---|---|
| overlap | 0.0 | 0.220 | 0.397 | **0.525** |
| overlap | 0.5 | **0.981** | 0.947 | 0.681 |
| overlap | 0.9 | 0.918 | 0.918 | 0.821 |
| dim | 64 | **0.900** | 0.489 | 0.578 |
| noise | 0.3 | **0.478** | 0.430 | 0.369 |

Parent recovery (same cells): `overlap=0.5` → `S_total` 1.000, `bic` 1.000,
`flat_gmm_trueK` 0.750; `dim=64` → 0.917 / 0.667 / 0.917; `overlap=0.0` →
0.500 / 0.500 / 0.500.

Criterion margin `S_total(selected) − S_total(true tree)` (mean over seeds): at
`overlap=0.5` the selected tree is essentially optimal (−0.001) while the BIC-selected
tree is 1.311 nats worse; at `overlap=0.0` the margin is 0.059 vs 1.525 for BIC. So
`S_total` does find near-optimal trees in the `S` sense — the question is whether that
tree is the *right* one, and at `overlap=0` it is not.

**Initial interpretation.** Three regimes, and they are interpretable:

* **Nested hierarchy (`overlap = 0.5`)** — children share half their directions with the
  parent, so the flat clustering is misspecified. Here `S_total` is clearly best
  (leaf ARI 0.919 vs 0.550 for BIC and 0.673 for flat GMM; coarse ARI 0.980 vs 0.550 and
  0.681) and it selects the true `rgmm_3x2` tree. This is the regime where the recursion
  and the coding rate are both necessary.
* **Non-nested hierarchy (`overlap = 0.0`)** — children are independent subspaces, the
  coarse grouping is not identifiable, and `S_total` only ties flat GMM (0.906 vs 0.842)
  while beating BIC (0.750). The advantage over flat GMM is small and within seed noise.
* **Failure regimes** — `noise = 0.6` (everything ≤ 0.05), `overlap = 0.9` (everything
  ≈ 0.5, the children are nearly indistinguishable from the parent), `dim = 64`
  (`S_total` 0.381 vs flat GMM 0.417), `n_samples = 500` (`S_total` 0.346 vs BIC 0.365).

The ablations confirm the decomposition: `S_path` alone always collapses to a shallow
tree (leaf ARI 0.27–0.32), `S_resid` alone either over-splits or collapses depending on
the regime (0.73 at `overlap=0`, 0.25–0.35 elsewhere). Neither term works on its own.

**Alternative explanations.** (i) `S_total` and `bic` are highly correlated on this family
(both are minimised by the same candidate in several cells), so part of the `overlap=0.5`
win could be "BIC is also misspecified here" rather than "the rate helps". (ii) The
candidate family is still a fixed branching grid, so the true `(2,2,2,3)` tree is never a
candidate; the reported leaf ARI is that of the *selected* tree, not of the true tree.
(iii) Two seeds per cell is few — the `dim=64` and `n_samples=500` cells in particular are
within seed noise of each other. (iv) All criteria are transductive; no inductive claim is
made.

**Next action.** (1) Add the true-branching tree to the candidate family and re-run
`overlap=0.5` with 5 seeds, to check that the win is not a grid artefact. (2) Add a
"recursive GMM without the coding-rate term" model that is *fitted* with an entropy-only
objective rather than merely *selected* with it — the current ablation only changes the
criterion, not the model. (3) Add a task-adapted MCR² baseline (learn features with rate
reduction, then cluster) so the comparison is not only against GMM variants. (4) Test
whether the `overlap=0.5` advantage survives when the number of leaves is *not* known to
the flat baseline.

---

## Round 3 — model-level ablation: is it the *coding rate*, or just *a recursion*?

**What was verified.** Round 2 changed only the **selection criterion**. The protocol
requires the component under test to be removed from the **model**, so this round keeps one
greedy top-down tree-induction procedure and changes only the **leaf functional** that the
recursion minimises:

```
S(v) = H(p_children(v)) + sum_c p_c(v) S(c),      S(leaf) = leaf_fn(Z_leaf)

leaf_fn = 'rate' : R(Z_leaf, eps)                  -- the coding rate (MCR^2 convention)
leaf_fn = 'nll'  : 0.5 * logdet(2 pi e Sigma)      -- Gaussian description length
leaf_fn = 'zero' : 0                               -- entropy-only control
```

`rate` and `nll` are the *same* recursion with different leaf functionals, so the comparison
isolates the coding rate. They are also closely related: for large scatter
`R(Z) → 0.5 logdet(Sigma) + const`, i.e. the coding rate is a **regularised** log-volume
while the Gaussian NLL is unregularised. Whether that regularisation is what buys the
robustness is the question.

**What changed.** (i) The tree is now *induced* by minimising `S` at every node (greedy,
`max_depth=2`, `max_children=4`) instead of being picked from a fixed branching grid.
(ii) The flat baselines no longer get the true number of leaves for free — they select
`K ∈ {2..10}` by `S_total` or by BIC. (iii) 5 seeds per cell, `overlap ∈ {0.0, 0.5, 0.9}`.

**Data.** `common.data.hierarchical_subspaces`, `n=2000`, `dim=32`, `noise=0.1`, true tree
3 coarse × 2 fine = 6 leaves, branching `[2,2,2,3]`.

**Metrics.** Leaf ARI, coarse ARI, parent recovery, number of induced leaves, `S_total` of
the induced tree. Oracle reference: the true tree (leaf ARI 1.0, `S_total` ≈ 15.66).

**Run configuration.**
```
.venv/bin/python research/paper2/exp3_model_ablation.py \
    --seeds 0 1 2 3 4 --overlaps 0.0 0.5 0.9 --eps 0.5
```
Results: `research/paper2/results/round03/{sweep.csv, sweep_mean.csv, truth.csv,
meta.json, fig_ablation.png, fig_S_vs_quality.png}`.

**What actually happened.** Mean over 5 seeds:

| overlap | method | leaf ARI | coarse ARI | parent rec. | #leaves |
|---|---|---|---|---|---|
| 0.0 | `induce_rate` | **0.945** | 0.519 | 0.667 | 6.4 |
| 0.0 | `induce_nll` | 0.628 | 0.623 | 0.700 | 15.6 |
| 0.0 | `induce_zero` | 0.000 | 0.000 | 0.333 | 1.0 |
| 0.0 | `flat_select_S_total` | 0.908 | 0.514 | 0.500 | 7.6 |
| 0.0 | `flat_select_bic` | 0.695 | 0.644 | 0.700 | 4.6 |
| 0.5 | `induce_rate` | **0.860** | 0.660 | 0.800 | 5.6 |
| 0.5 | `induce_nll` | 0.591 | 0.899 | 0.967 | 14.2 |
| 0.5 | `induce_zero` | 0.000 | 0.000 | 0.333 | 1.0 |
| 0.5 | `flat_select_S_total` | 0.772 | 0.571 | 0.600 | 7.4 |
| 0.5 | `flat_select_bic` | 0.523 | 0.829 | 0.933 | 3.4 |
| 0.9 | `induce_rate` | **0.583** | 0.614 | 0.700 | 4.2 |
| 0.9 | `induce_nll` | 0.235 | 0.885 | 0.933 | 16.0 |
| 0.9 | `induce_zero` | 0.000 | 0.000 | 0.333 | 1.0 |
| 0.9 | `flat_select_S_total` | 0.550 | 0.944 | 0.967 | 3.4 |
| 0.9 | `flat_select_bic` | 0.499 | 0.826 | 0.833 | 3.4 |

Four findings:

* **The entropy-only recursion never splits.** `induce_zero` always returns a single leaf
  (leaf ARI 0.000, parent recovery 0.333 = the constant-trivial value). The path-entropy
  term alone cannot justify a split, so the leaf functional is load-bearing.
* **The same recursion with an unregularised Gaussian log-volume over-splits badly.**
  `induce_nll` produces 14-16 leaves against a true 6, and its leaf ARI is 0.63 / 0.59 /
  0.24 against the rate's 0.94 / 0.86 / 0.58. The recursion is *not* what works — the
  **regularisation inside the coding rate** is. This is the model-level ablation the
  protocol asked for, and it is the strongest result of the line so far.
* **The coding-rate recursion beats both flat baselines on leaves in every regime**
  (0.945 vs 0.908 / 0.695 at `overlap=0`; 0.860 vs 0.772 / 0.523 at `overlap=0.5`;
  0.583 vs 0.550 / 0.499 at `overlap=0.9`), and it does so *without* being told the number
  of leaves.
* **Coarse-level recovery is a different story.** `induce_nll` and `flat_select_bic`
  dominate on coarse ARI and parent recovery (0.90-0.99 vs the rate's 0.52-0.66). The
  over-split trees happen to group leaves correctly at the parent level. So "the hierarchy
  is right" and "the leaves are right" are in tension, and no single method here wins both.

**Initial interpretation.** The coding rate earns its place in the *model*, not just in the
metric: replacing it with an equally principled but unregularised log-volume destroys the
leaf structure. The mechanism is that `R(Z,ε) = ½logdet(I + p/(mε)·ZZᵀ)` penalises the
*volume* of a leaf while the `I + ·` regularisation stops it from chasing tiny eigenvalues,
which is exactly the trade-off a recursive split needs. The remaining open problem is the
leaf/coarse tension: the rate-induced tree gets the leaves right and the coarse grouping
wrong, and the over-splitting baselines do the opposite.

**Alternative explanations.** (i) `induce_nll`'s over-splitting may be a tuning artefact of
`reg=1e-3` in `leaf_nll` rather than a property of unregularised log-volumes; the
regularisation strength was not swept. (ii) `max_depth=2`, `max_children=4` caps the induced
tree, so the comparison is at matched *capacity*, but a different cap could change the
ranking. (iii) Coarse ARI and parent recovery are computed on a tree whose leaves are
induced, so a tree with more leaves has more chances to place a parent correctly — the
coarse metrics are not size-matched across methods. (iv) All criteria remain transductive.

**Next action.** (1) Sweep the `leaf_nll` regularisation to confirm the over-splitting is
not a tuning artefact. (2) Add a size-matched coarse metric (compare parent groupings only
over matched leaf counts). (3) Add a task-adapted MCR² baseline: learn features with rate
reduction, then induce the tree in the learned space. (4) Only then move to a real dataset
where the hierarchy is known (e.g. a two-level image taxonomy).

---

## Round 4 — task-adapted MCR² baseline: does learning the features help the tree?

**What was verified.** The protocol asks for a **task-adapted MCR²** baseline: learn the
feature space with maximal coding rate reduction, then induce the tree there. This round
adds that baseline plus three controls, so any change can be attributed to the
rate-reduction objective rather than to "some feature learning happened".

**What changed.** (i) New alternating method: E-step induces the tree on the current
features with `leaf_fn ∈ {rate, nll}`; M-step trains an MLP encoder with the repository's
own `loss.MaximalCodingRateReduction` (uncentered, `eps = 0.5` = ε², `gam1 = gam2 = 1`), so
the coding-rate convention is identical to the rest of this repository. (ii) Three
controls: `random_proj` (a fixed random projection — any dimensionality change helps?),
`mcr2_oracle` (train with the **true** leaf labels, i.e. a perfect partition — is the
failure caused by the alternation or by the objective?), and `mcr2_oracle_lowlr`
(same with `lr = 0.001` instead of `0.01` — is it a training instability?). (iii) 2 seeds,
`overlap ∈ {0.0, 0.5}`.

**Data.** `common.data.hierarchical_subspaces`, `n=2000`, `dim=32`, `noise=0.1`, true tree
6 leaves.

**Metrics.** Leaf ARI, coarse ARI, parent recovery, number of induced leaves, `S_total` of
the induced tree. Round-by-round trajectory in `rounds.csv`.

**Run configuration.**
```
.venv/bin/python research/paper2/exp4_mcr2_baseline.py \
    --seeds 0 1 --overlaps 0.0 0.5 --rounds 3 --steps 60 --lr 0.01 --eps 0.5
```
Results: `research/paper2/results/round04/{sweep.csv, sweep_mean.csv, rounds.csv,
meta.json, fig_mcr2.png}`.

**What actually happened.** Mean over 2 seeds:

| overlap | method | leaf ARI | coarse ARI | parent rec. | #leaves | `S_total` |
|---|---|---|---|---|---|---|
| 0.0 | `raw_rate` | **0.960** | 0.420 | 0.667 | 6.0 | 15.68 |
| 0.0 | `random_proj` | 0.645 | 0.587 | 0.750 | 6.0 | 10.58 |
| 0.0 | `mcr2_rate` | 0.399 | 0.488 | 0.667 | 15.5 | 9.37 |
| 0.0 | `mcr2_nll` | 0.365 | 0.473 | 0.833 | 16.0 | 9.60 |
| 0.0 | `mcr2_oracle` | 0.459 | 0.425 | 0.667 | 15.0 | 9.39 |
| 0.0 | `mcr2_oracle_lowlr` | 0.339 | 0.418 | 0.750 | 16.0 | 11.74 |
| 0.5 | `raw_rate` | **0.919** | **0.981** | **1.000** | 6.0 | 15.67 |
| 0.5 | `random_proj` | 0.548 | 0.641 | 0.833 | 4.0 | 10.32 |
| 0.5 | `mcr2_rate` | 0.287 | 0.445 | 0.750 | 16.0 | 9.10 |
| 0.5 | `mcr2_nll` | 0.295 | 0.517 | 0.750 | 16.0 | 9.10 |
| 0.5 | `mcr2_oracle` | 0.391 | 0.813 | 0.917 | 16.0 | 9.20 |
| 0.5 | `mcr2_oracle_lowlr` | 0.292 | 0.702 | 1.000 | 16.0 | 11.16 |

Every feature-learning variant is **worse than doing nothing**, and the degradation is
large: leaf ARI 0.96 → 0.40 at `overlap=0` and 0.92 → 0.29 at `overlap=0.5`. The round-by-
round trajectory (`rounds.csv`) shows the collapse happens in the *first* round of
training: `S_total` falls from 15.68 to 10.42 and the induced tree jumps from 6 to 16
leaves, then stays there.

Two controls localise the cause:

* **It is not the alternation.** `mcr2_oracle` trains with the *true* leaf labels — a
  perfect partition, no clustering feedback — and still collapses (leaf ARI 0.46 / 0.39,
  `S_total` 9.39 / 9.20).
* **It is not a learning-rate instability.** `mcr2_oracle_lowlr` (`lr = 0.001`) is no
  better (0.34 / 0.29, `S_total` 11.74 / 11.16).

And a third control shows the raw space is already the right one: `random_proj` — a fixed
random linear map to the same output dimension, no training at all — already costs
0.96 → 0.65 and 0.92 → 0.55.

**Initial interpretation.** This is a *mechanism* result, not just a failed baseline. The
MCR² compression term drives the within-class rate toward zero — that is its objective —
while the recursive zentropy uses exactly that within-leaf residual rate to decide **where
to stop splitting**. A task-adapted MCR² trained with the same partition therefore removes
the quantity the tree criterion reads: `S_total` collapses from ~15.7 to ~9.2, the leaves
become cheap to encode, the recursion over-splits to the capacity limit (16 leaves), and
the leaf structure is destroyed. The rate-reduction objective and the recursive-zentropy
tree objective are in direct tension, and on this data the raw observation space already
contains a readable hierarchy that any linear mixing degrades.

**Alternative explanations.** (i) The encoder is small (32→64→32) and trained for only
60 steps per round with a fixed lr schedule; a wider encoder, more steps, or the
repository's own augmentation pipeline might behave differently — the collapse is
demonstrated, but "MCR² cannot work here" is not. (ii) `random_proj` being worse than raw
suggests the synthetic leaves are aligned with the coordinate axes in a way that a real
dataset would not be; the "raw space is already right" conclusion is specific to this
generator. (iii) The oracle control uses the true *flat* leaf labels, not a hierarchical
membership matrix; a hierarchical MCR² (rate reduction at every level of the tree) is a
different and unexplored objective. (iv) Two seeds per cell.

**Next action.** (1) Sweep encoder width / steps / lr to separate "objective tension" from
"under-trained encoder". (2) Try the *hierarchical* MCR² objective — rate reduction with
membership matrices at every level of the tree — which is the version that would not
destroy the residual rate. (3) Move to a dataset where the hierarchy is not axis-aligned,
so the "raw space is already right" control does not trivially hold.

---

## Round 5 — dose-response: is the MCR² / recursive-zentropy tension real?

**What was verified.** Round 4 proposed a *mechanism*: MCR²'s compression term drives the
within-class rate toward zero, and the recursive zentropy uses exactly that within-leaf
residual rate to decide where to stop splitting. That is a causal claim and round 4 did not
test it. This round tests it with a dose-response and an objective ablation, using the
**true** leaf labels throughout (oracle partition, so no clustering feedback).

**What changed.** (i) The number of MCR² training steps is swept (`0, 5, 20, 80`) and, at
every dose, both the induced tree's quality *and* the mean within-leaf coding rate are
recorded — the mechanism variable. (ii) The objective is decomposed into
`expand_only` (`−R(Z)`, no partition), `compress_only` (`Σ_j p_j R(Z_j)`, no expansion) and
`mcr2` (both), each built from the repository's own
`loss.MaximalCodingRateReduction` so the convention is identical. (iii) A **hierarchical**
membership variant is added: rate reduction at *every* level of the tree simultaneously. If
it avoids the collapse, round 4 was an artefact of using a flat membership matrix.
(iv) 2 seeds, `overlap ∈ {0.0, 0.5}`.

**A correction to round 4 that this round forced.** Round 4 compared the *unnormalized* raw
features against the encoder's **L2-normalized** output. Those are two different
coding-rate conventions, and the comparison was not fair. Here the zero-training baseline is
normalized too. The consequence is large and must be recorded: on normalized features the
baseline leaf ARI is **0.585–0.622**, against **0.919–0.960** on unnormalized features in
round 4. The generator gives each leaf a different intrinsic dimension (ranks 2–6), so the
leaves differ in norm, and a substantial part of the "raw space is already right" advantage
in round 4 was **scale information**, not orientation. `random_proj` being worse than raw
must be re-read in that light.

**Metrics.** Leaf ARI, coarse ARI, number of induced leaves, `S_total`, mean within-leaf
coding rate, expansion rate `R(Z)`, and the effective rank of `ZZᵀ` (participation ratio of
the log-det contributions) — the last one separates "the features collapsed" from "the
features are fine but the tree is wrong".

**Run configuration.**
```
.venv/bin/python research/paper2/exp5_mechanism.py \
    --seeds 0 1 --overlaps 0.0 0.5 --step_grid 0 5 20 80 --lr 0.01 --eps 0.5
```
Results: `research/paper2/results/round05/{dose.csv, dose_mean.csv, meta.json,
fig_dose.png, fig_mechanism.png}`.

**What actually happened.** Mean over 2 seeds (effective rank in parentheses):

| overlap | objective / membership | steps | leaf ARI | eff. rank | mean leaf rate | `S_total` |
|---|---|---|---|---|---|---|
| 0.0 | none (normalized baseline) | 0 | 0.622 | 24.1 | 9.76 | 11.22 |
| 0.0 | `compress_only` / flat | 20 | **0.000** | **1.17** | 2.13 | 2.13 |
| 0.0 | `expand_only` / flat | 80 | 0.338 | 32.0 | 10.81 | 13.82 |
| 0.0 | `mcr2` / flat | 80 | 0.399 | 27.8 | 7.82 | 10.76 |
| 0.0 | `mcr2` / **hier** | 20 | **0.000** | **1.28** | 2.16 | 2.16 |
| 0.5 | none (normalized baseline) | 0 | 0.585 | 23.6 | 9.61 | 11.12 |
| 0.5 | `compress_only` / flat | 20 | **0.000** | **1.18** | 2.13 | 2.13 |
| 0.5 | `expand_only` / flat | 80 | 0.250 | 32.0 | 10.85 | 13.94 |
| 0.5 | `mcr2` / flat | 80 | 0.306 | 24.8 | 7.30 | 10.32 |
| 0.5 | `mcr2` / **hier** | 20 | **0.000** | **1.32** | 2.17 | 2.17 |

Correlation between the mean within-leaf rate and the leaf ARI, pooled over both overlaps:

| objective | membership | corr. |
|---|---|---|
| `compress_only` | hier | **0.995** |
| `compress_only` | flat | **0.990** |
| `mcr2` | hier | **0.980** |
| `mcr2` | flat | 0.845 |
| `expand_only` | flat | **0.045** |

Three findings:

* **The mechanism is confirmed for the compression term.** Whenever the objective contains
  `Σ_j p_j R(Z_j)`, the within-leaf rate predicts the tree quality almost perfectly
  (corr 0.98–0.995). `compress_only` alone collapses the features to effective rank ≈ 1.1
  and the recursion returns a single leaf. This is the degenerate solution of minimising the
  within-class rate without an expansion term, and it is exactly what destroys the residual
  quantity the recursion reads.
* **But compression is not the only cause, and round 4's story was too strong.** With
  `expand_only` — no partition, no compression at all — the correlation with the
  within-leaf rate vanishes (0.045), the effective rank *rises* to 32, and yet the tree
  still degrades (0.585 → 0.250). So "MCR² feature learning does not help here" has **two
  independent causes**: compression destroys the residual rate, and an unconstrained MLP
  trained on a rate objective simply does not preserve the subspace structure. Round 4
  attributed the whole effect to the first cause; that attribution is not supported.
* **The hierarchical objective is the worst option, not the best.** `mcr2` with level-wise
  membership collapses to effective rank ≈ 1.1–1.3 and leaf ARI **0.000**, while the flat
  membership version keeps effective rank ≈ 21–28 and leaf ARI 0.23–0.40. Compressing at
  every level simultaneously is *more* degenerate than compressing at one level. The
  "smarter objective" does not escape the tension; it makes it worse.

**Initial interpretation.** The recursive zentropy and MCR² rate reduction are not
complementary: they compete for the same quantity. Rate reduction wants each configuration
to occupy a low-rate (small-volume) subspace; the recursion needs the within-leaf rate to be
a *meaningful, non-degenerate* number in order to decide where to stop splitting. On this
generator the raw (unnormalized) observation space already contains a readable hierarchy,
and the scale information that makes it readable is precisely what L2-normalization — the
MCR² convention — removes.

**Alternative explanations.** (i) The encoder is small (32→64→32) and trained for at most
80 steps; `expand_only`'s failure may be under-training rather than a structural property.
(ii) The generator is axis-aligned and gives leaves different norms, so the normalization
confound is specific to it; on data where leaves have matched norms the baseline might
survive normalization. (iii) The hierarchical objective sums the level losses with weight 1,
which over-weights the fine level; a weighted or normalised combination was not tried.
(iv) Two seeds per cell.

**Next action.** (1) Re-run round 3's model-level ablation on **normalized** features, so
that the coding-rate / NLL comparison is not also confounded by scale. (2) Generate a
variant where all leaves have matched norms, to separate "normalization destroys the
hierarchy" from "the generator makes normalization destroy it". (3) Only then decide
whether a task-adapted MCR² is worth pursuing at all for this line.

---

## Round 6 — re-running round 3 on consistently normalized features (a correction)

**What was verified.** Round 5 showed that round 4 compared unnormalized raw features against
the encoder's L2-normalized output, and that this mattered a lot (baseline leaf ARI
0.919–0.960 unnormalized vs 0.585–0.622 normalized). Round 3's model-level ablation has the
same exposure: it induces trees on the raw features with the **uncentered** coding rate, so
the rate reads the *norm* of a configuration as well as its orientation — and the generator
gives every leaf a different intrinsic dimension (ranks 2–6), hence a different norm. This
round re-runs the identical round-3 protocol with the features L2-normalized first, so the
comparison is at a single convention.

**What changed.** One flag: `--normalize` L2-normalizes the rows before anything else.
Everything else — candidate family, leaf functionals, criteria, metrics, seeds — is byte-for-byte
the round-3 protocol. 3 seeds, `overlap ∈ {0.0, 0.5}`.

**Run configuration.**
```
.venv/bin/python research/paper2/exp3_model_ablation.py \
    --seeds 0 1 2 --overlaps 0.0 0.5 --normalize \
    --out research/paper2/results/round06
```
Results: `research/paper2/results/round06/{sweep.csv, sweep_mean.csv, truth.csv,
meta.json, fig_ablation.png, fig_S_vs_quality.png}`.

**What actually happened.** Leaf ARI, mean over 3 seeds, normalized vs the round-3
unnormalized numbers:

| overlap | method | **normalized (round 6)** | unnormalized (round 3) |
|---|---|---|---|
| 0.0 | `induce_rate` | 0.636 | 0.945 |
| 0.0 | `induce_nll` | 0.398 | 0.628 |
| 0.0 | `induce_zero` | 0.000 | 0.000 |
| 0.0 | `flat_select_S_total` | **0.679** | 0.908 |
| 0.0 | `flat_select_bic` | 0.474 | 0.695 |
| 0.5 | `induce_rate` | 0.553 | 0.860 |
| 0.5 | `induce_nll` | 0.445 | 0.591 |
| 0.5 | `induce_zero` | 0.000 | 0.000 |
| 0.5 | `flat_select_S_total` | 0.535 | 0.772 |
| 0.5 | `flat_select_bic` | 0.472 | 0.523 |

Coarse ARI / parent recovery, normalized: `induce_nll` 0.741 / 1.000 and
`flat_select_bic` 0.741 / 1.000 at both overlaps, against `induce_rate` 0.553 / 0.778
(`overlap=0`) and 0.548 / 0.722 (`overlap=0.5`).

**What survives and what does not.**

* **Survives — the model-level ablation.** `induce_rate` beats `induce_nll` on leaves at
  both overlaps (0.636 vs 0.398; 0.553 vs 0.445) and `induce_zero` is still degenerate
  (one leaf, ARI 0.000). The coding rate is load-bearing *relative to an equally principled
  unregularised log-volume*, and the entropy-only recursion still cannot justify a split.
  Round 3's central claim holds.
* **Does not survive — "beats both flat baselines in every regime".** At `overlap=0` the
  flat baseline that selects `K` by `S_total` now **wins** (0.679 vs 0.636). At
  `overlap=0.5` `induce_rate` is ahead by 0.018 with seed standard deviations of 0.057 and
  0.048 — a tie, not a win. Round 3's margin (+0.036 and +0.088) was largely scale
  information.
* **Does not survive — the size of every effect.** All methods drop by 0.2–0.3 ARI under
  normalization. The generator's varying leaf norms were doing a large share of the work,
  and the round-3 numbers must not be quoted without saying which convention they used.

**Initial interpretation.** The honest statement of the line so far is narrower than round 3
suggested: on this generator, once the features are normalized to the MCR² convention, a
coding-rate-induced tree is **no better than a flat GMM whose `K` is selected by the same
criterion**, and its only robust advantage is over the unregularised-log-volume recursion.
The hierarchy is not being recovered better than a flat clustering — it is being recovered
*differently*, and the difference is not yet worth anything.

**Alternative explanations.** (i) The generator is the problem, not the method: leaves are
axis-aligned subspaces with different norms, so normalization removes the one cue that made
them separable. A generator with matched-norm leaves would test this directly. (ii) Three
seeds is still few, and the `overlap=0.5` difference is inside one standard deviation.
(iii) `flat_select_S_total` gets to choose `K` freely while `induce_rate` is capped at
`max_depth=2`, `max_children=4`; the capacity is matched in leaves but not in freedom.
(iv) Coarse-level recovery still favours the over-splitting methods, and that metric is not
size-matched.

**Next action.** (1) Build the matched-norm generator variant and re-run rounds 3 and 6 on
it — this is the single experiment that decides whether the line has a real effect. (2)
Report leaf ARI against the number of induced leaves, so the flat and recursive methods are
compared at matched complexity. (3) Stop quoting unnormalized numbers anywhere in the line.

---

## Round 7 — the decisive test: matched-norm leaves

**What was verified.** Round 6 showed that once the features are normalized to the MCR²
convention, a coding-rate-induced tree is no better than a flat GMM whose `K` is selected by
the same criterion — and that the round-3 margins were largely **scale** information, because
the generator gives every leaf a different intrinsic dimension (ranks 2–6) and therefore a
different norm. That left one question open: is the coding-rate recursion genuinely useless,
or was it simply being out-competed by a scale cue that the flat baseline exploits better?
This round removes the cue.

**What changed.** One generator parameter: `hierarchical_subspaces(..., equal_rank=3)` gives
every leaf the same intrinsic dimension, so all leaves have the same norm in distribution
(per-leaf mean norm 1.69–1.77, against 1.42–2.42 with varying ranks). The leaves then differ
**only in orientation**. Everything else — the round-3 protocol, the candidate family, the
leaf functionals, the criteria, the metrics, `--normalize` — is unchanged. 3 seeds,
`overlap ∈ {0.0, 0.5}`. The varying-rank condition is re-run in the same session as the
control.

**Run configuration.**
```
.venv/bin/python research/paper2/exp3_model_ablation.py --seeds 0 1 2 \
    --overlaps 0.0 0.5 --normalize --equal_rank 3 \
    --out research/paper2/results/round07
.venv/bin/python research/paper2/exp3_model_ablation.py --seeds 0 1 2 \
    --overlaps 0.0 0.5 --normalize \
    --out research/paper2/results/round07b      # varying-rank control
```
Results: `research/paper2/results/round07/` and `.../round07b/`.

**What actually happened.** Leaf ARI, mean over 3 seeds (standard deviation in brackets),
all features L2-normalized:

| overlap | method | **matched norms** (`equal_rank=3`) | varying ranks (control) |
|---|---|---|---|
| 0.0 | `induce_rate` | **0.541** [0.050] | 0.636 [0.071] |
| 0.0 | `flat_select_S_total` | 0.476 [0.041] | **0.679** [0.030] |
| 0.0 | `flat_select_bic` | 0.448 [0.014] | 0.474 [0.008] |
| 0.0 | `induce_nll` | 0.189 [0.012] | 0.398 [0.036] |
| 0.0 | `induce_zero` | 0.000 [0.000] | 0.000 [0.000] |
| 0.5 | `induce_rate` | **0.496** [0.050] | 0.553 [0.057] |
| 0.5 | `flat_select_S_total` | 0.445 [0.001] | **0.535** [0.048] |
| 0.5 | `flat_select_bic` | 0.370 [0.132] | 0.472 [0.007] |
| 0.5 | `induce_nll` | 0.203 [0.036] | 0.445 [0.054] |
| 0.5 | `induce_zero` | 0.000 [0.000] | 0.000 [0.000] |

Coarse ARI / parent recovery with matched norms: `induce_nll` 0.733 / 1.000 and
`flat_select_bic` 0.720 / 1.000 at `overlap=0`, against `induce_rate` 0.474 / 0.667.

**The ranking flips.** With varying ranks the flat baseline that selects `K` by `S_total`
**wins** at `overlap=0` (0.679 vs 0.636). With matched norms `induce_rate` **wins at both
overlaps** (0.541 vs 0.476, and 0.496 vs 0.445). The margins are 0.065 and 0.051 against
seed standard deviations of 0.050 and 0.041 — about 1.3–1.5 σ, so suggestive rather than
established at three seeds.

**What this means.** The flat baseline was not better at finding configurations; it was
better at exploiting a **scale** cue that the recursive coding-rate induction does not use
well. Once that cue is removed and the configurations differ only in *orientation* — which
is exactly the regime the MCR² convention (L2-normalized features, uncentered rate) is built
for — the coding-rate recursion is the better leaf finder, and it beats both flat baselines
at both nesting levels. The model-level ablation also gets *stronger*: `induce_nll` falls to
0.19–0.20 against the rate's 0.50–0.54, so the regularisation inside `R(Z,ε)` matters much
more when scale cannot help.

**Initial interpretation.** The line now has a defensible, if narrow, positive claim:
*on normalized features, when configurations differ in orientation rather than scale, a tree
induced by minimising the recursive coding rate recovers the leaves better than a flat GMM
whose number of components is selected by the same criterion.* The leaf/coarse tension is
unchanged and still unresolved — the over-splitting methods remain better at the coarse
level.

**Alternative explanations.** (i) Three seeds, margins of 1.3–1.5 σ; this needs 10+ seeds
before it is a claim. (ii) `equal_rank=3` makes the leaves *harder* in absolute terms (all
methods drop), so the win is on a harder task — it may not transfer to easier ones.
(iii) `induce_rate` still does not beat `induce_nll` on the coarse level, and the coarse
metric is not size-matched, so "the tree is better" is only true at the leaf level.
(iv) The generator remains axis-aligned and synthetic; nothing here is a real dataset.

**Next action.** (1) Re-run this condition with 10 seeds to see whether the 0.05–0.065
margins hold. (2) Add the size-matched coarse metric. (3) Move to a real two-level taxonomy
where the hierarchy is known, since the synthetic line has now told us what it can.

---

## Round 8 — 10-seed confirmation of the matched-norm condition

**What was verified.** Round 7 found that with matched-norm leaves the coding-rate-induced
tree beats both flat baselines at both nesting levels, but the margins (0.065 and 0.051)
were only 1.3–1.5 seed-σ at three seeds. This round is the confirmation: the identical
condition with ten seeds.

**What changed.** Only the seed count: `0..9` instead of `0..2`. Same generator
(`equal_rank=3`, `overlap ∈ {0.0, 0.5}`), same normalization, same protocol.

**Run configuration.**
```
.venv/bin/python research/paper2/exp3_model_ablation.py --seeds 0 1 2 3 4 5 6 7 8 9 \
    --overlaps 0.0 0.5 --normalize --equal_rank 3 \
    --out research/paper2/results/round08
```
Results: `research/paper2/results/round08/{sweep.csv, sweep_mean.csv, truth.csv,
meta.json, fig_ablation.png, fig_S_vs_quality.png}`.

**What actually happened.** Leaf ARI, mean ± std over 10 seeds:

| overlap | `induce_rate` | `flat_select_S_total` | `flat_select_bic` | `induce_nll` | `induce_zero` |
|---|---|---|---|---|---|
| 0.0 | **0.531 ± 0.043** | 0.470 ± 0.035 | 0.442 ± 0.026 | 0.197 ± 0.026 | 0.000 |
| 0.5 | **0.526 ± 0.040** | 0.461 ± 0.035 | 0.384 ± 0.106 | 0.223 ± 0.045 | 0.000 |

Welch's t-test, `induce_rate` vs `flat_select_S_total`: **p = 0.0027** (`overlap=0`) and
**p = 0.0011** (`overlap=0.5`). Against `induce_nll`: p < 1e-5 at both.

Coarse ARI / parent recovery: `flat_select_S_total` 0.745 / 0.983 and `induce_nll` 0.710 /
0.983, against `induce_rate` 0.565 / 0.733 (`overlap=0`) and 0.594 / 0.733 (`overlap=0.5`).

**What this establishes.** On this generator, with features normalized to the MCR²
convention and configurations that differ in orientation rather than scale, a tree induced
by minimising the recursive coding rate recovers the leaves **significantly better** than a
flat GMM whose number of components is selected by the same criterion (p < 0.003 at both
nesting levels, 10 seeds), and far better than the same recursion with an unregularised
Gaussian log-volume leaf (0.53 vs 0.20). The entropy-only recursion still never splits.

**What it does not establish.** The coarse level still favours the over-splitting methods,
and that metric is not size-matched, so "the hierarchy is better" is true at the leaf level
only. The generator is synthetic and axis-aligned. Ten seeds on one generator is not an
independent confirmation — the same conditions were inspected across rounds 3, 6, 7 and 8,
so all of these numbers remain **exploratory** in the protocol's sense.

**Next action.** (1) Size-matched coarse metric. (2) A real two-level taxonomy. (3) An
independent confirmation on a generator variant not used for any of these decisions.

---

## Round 9 — independent confirmation on a held-out generator configuration

**What was verified.** Round 8 found a significant leaf-level advantage for the
coding-rate-induced tree (0.531 vs 0.470, Welch p = 0.0027) — but on a configuration that
had been inspected across rounds 3, 6, 7 and 8. The protocol requires confirmation on data
not used for any decision. This round is that confirmation, and it also fixes the
size-matched coarse metric that rounds 3–8 lacked.

**The held-out configuration, fixed before running.** Nothing in it was used in any earlier
round: `coarse = (3, 3, 2)` (3 coarse groups of 3, 3 and 2 fine leaves = **8** true leaves,
against 6 before), `equal_rank = 4` (matched norms, a different rank), `dim = 48`,
`noise = 0.15`, `n_samples = 3000`, `overlap ∈ {0.0, 0.4}` (0.4 never used before),
features L2-normalized, 5 seeds.

**What changed.** (i) The generator configuration above. (ii) A **size-matched** coarse
metric `par_ari_matched`: the induced parent groups are agglomeratively merged down to the
true number of coarse groups by cosine similarity of their sample means — *without* using
any label — and then compared. Rounds 3–8 compared a 4-parent tree against a 3-group truth
directly, which flattered over-splitting methods. `n_parents` is now reported alongside.

**Run configuration.**
```
.venv/bin/python research/paper2/exp3_model_ablation.py --seeds 0 1 2 3 4 \
    --overlaps 0.0 0.4 --normalize --equal_rank 4 --coarse 3 3 2 \
    --dim 48 --noise 0.15 --n_samples 3000 \
    --out research/paper2/results/round09
```
Results: `research/paper2/results/round09/{sweep.csv, sweep_mean.csv, truth.csv,
meta.json, fig_ablation.png, fig_S_vs_quality.png}`.

**What actually happened.** Mean over 5 seeds:

| overlap | method | leaf ARI | coarse ARI | **coarse ARI (size-matched)** | #leaves | #parents |
|---|---|---|---|---|---|---|
| 0.0 | `induce_rate` | 0.425 ± 0.009 | 0.772 | 0.738 | 3.6 | 2.8 |
| 0.0 | `flat_select_S_total` | 0.422 ± 0.007 | **0.960** | **0.927** | 3.2 | 3.2 |
| 0.0 | `flat_select_bic` | 0.419 ± 0.002 | **0.978** | **0.978** | 3.0 | 3.0 |
| 0.0 | `induce_nll` | 0.184 ± 0.027 | 0.787 | 0.555 | 16.0 | 4.0 |
| 0.0 | `induce_zero` | 0.000 | 0.000 | 0.000 | 1.0 | 0.0 |
| 0.4 | `induce_rate` | 0.421 ± 0.001 | 0.635 | 0.635 | 3.0 | 2.2 |
| 0.4 | `flat_select_S_total` | 0.415 ± 0.011 | **0.947** | **0.878** | 3.2 | 3.2 |
| 0.4 | `flat_select_bic` | 0.322 ± 0.136 | 0.774 | 0.774 | 2.8 | 2.8 |
| 0.4 | `induce_nll` | 0.176 ± 0.007 | 0.778 | 0.522 | 16.0 | 4.0 |

Welch's t-test, `induce_rate` vs `flat_select_S_total` on leaf ARI: **p = 0.579**
(`overlap=0`) and **p = 0.252** (`overlap=0.4`). Against `induce_nll`: p < 1e-5 at both.

**The headline claim does not replicate.** Round 8's leaf-level advantage (0.531 vs 0.470,
p = 0.0027) is gone on a held-out configuration: 0.425 vs 0.422 (p = 0.58) and 0.421 vs
0.415 (p = 0.25). Those are ties. The round-8 margin was a property of that particular
generator setting, not of the method.

**What does replicate:**

* **The model-level ablation is robust and large.** `induce_nll` — the *same* recursion with
  an unregularised Gaussian log-volume leaf — scores 0.18–0.22 against the coding rate's
  0.42, p < 1e-5, on both overlaps and on the held-out configuration. This is the one
  result in the line that has survived every re-run.
* **The entropy-only recursion never splits** (one leaf, ARI 0.000). Robust.
* **The flat baseline is better at the coarse level, and it is not a granularity artefact.**
  Even after size-matching (`par_ari_matched`), `flat_select_S_total` 0.927 / 0.878 and
  `flat_select_bic` 0.978 / 0.774 beat `induce_rate` 0.738 / 0.635. Rounds 3–8 suspected
  the coarse metric was unfair to the rate-induced tree; it is not.
* **No method recovers the 8-leaf structure.** Every method induces 3–4 leaves against 8
  true leaves, so leaf ARI ≈ 0.42 is a ceiling imposed by the induction capacity
  (`max_depth=2`, `max_children=4` gives at most 16 leaves but greedily stops early), not a
  property of the criterion.

**Initial interpretation.** The line's defensible position is now much narrower than round 8
suggested, and it is a *negative* one about the criterion: on these synthetic hierarchies,
inducing a tree by minimising the recursive coding rate is **not better than a flat GMM
whose number of components is selected by the same criterion**, at the leaf level or the
coarse level, once the generator configuration is held out. What the coding rate does buy is
robustness *within* the recursive family — replacing it with an equally principled
unregularised log-volume destroys the recursion — but that is a statement about the leaf
functional, not about hierarchical learning beating flat clustering.

**Alternative explanations.** (i) `max_depth=2`, `max_children=4` caps every induced tree at
4 effective leaves in practice, so no method can represent an 8-leaf truth; the comparison is
capacity-limited and may not reflect the criterion's quality. (ii) Five seeds is still few,
though the round-8 effect (0.06) would have been visible at this power if it were real.
(iii) The held-out configuration differs in five ways at once (tree shape, rank, dim, noise,
n, overlap value), so the non-replication could be caused by any one of them — most likely
the 8-leaf tree, which no method can represent. (iv) The generator remains synthetic and
axis-aligned.

**Next action.** (1) Raise `max_depth`/`max_children` so an 8-leaf truth is representable,
and re-run the held-out configuration — this is the single confound most likely to explain
the non-replication. (2) If the advantage still does not appear, record the line's result as
negative on the criterion and positive only on the leaf functional, and stop expanding the
synthetic sweep. (3) Paper 1's next action (learned feature space) is independent of this.

---

## Round 10 — removing the capacity confound: the criterion over-splits

**What was verified.** Round 9's non-replication had one obvious confound: the true tree has
8 leaves, but `max_depth=2`, `max_children=4` capped every induced tree at 3–4 leaves in
practice, so no method could represent the truth. This round raises the capacity to
`max_depth=3`, `max_children=4` (up to 64 leaves) on the *same* held-out configuration, so
an 8-leaf tree is representable.

**What changed.** Only `max_depth: 2 → 3`. Same held-out generator
(`coarse=(3,3,2)`, `equal_rank=4`, `dim=48`, `noise=0.15`, `n=3000`), same normalization,
same criteria, same 5 seeds.

**Run configuration.**
```
.venv/bin/python research/paper2/exp3_model_ablation.py --seeds 0 1 2 3 4 \
    --overlaps 0.0 0.4 --normalize --equal_rank 4 --coarse 3 3 2 \
    --dim 48 --noise 0.15 --n_samples 3000 --max_depth 3 --max_children 4 \
    --out research/paper2/results/round10
```
Results: `research/paper2/results/round10/{sweep.csv, sweep_mean.csv, truth.csv,
meta.json, fig_ablation.png, fig_S_vs_quality.png}`.

**What actually happened.** Mean over 5 seeds:

| overlap | method | leaf ARI | coarse ARI (matched) | **#leaves** | `S_total` |
|---|---|---|---|---|---|
| 0.0 | `induce_rate` | 0.305 ± 0.008 | 0.555 | **36.4** | **17.286** |
| 0.0 | `flat_select_S_total` | **0.422 ± 0.007** | **0.927** | 3.2 | 17.849 |
| 0.0 | `flat_select_bic` | **0.419 ± 0.002** | **0.978** | 3.0 | 17.857 |
| 0.0 | `induce_nll` | 0.078 ± 0.005 | 0.555 | 64.0 | 17.519 |
| 0.0 | `induce_zero` | 0.000 | 0.000 | 1.0 | 20.750 |
| 0.4 | `induce_rate` | 0.307 ± 0.009 | 0.522 | **34.0** | **17.083** |
| 0.4 | `flat_select_S_total` | **0.415 ± 0.011** | **0.878** | 3.2 | 17.591 |
| 0.4 | `induce_nll` | 0.063 ± 0.002 | 0.522 | 64.0 | 17.367 |

Welch's t-test, `induce_rate` vs `flat_select_S_total` on leaf ARI: **p < 1e-5** at both
overlaps — and now in the *wrong* direction.

**The capacity confound is real, and removing it makes things worse.** Given room to grow,
the greedy recursion does not stop at the 8 true leaves: it runs to 34–36 leaves
(`induce_rate`) or 64 (`induce_nll`). Leaf ARI falls from 0.425 to 0.305 and the flat
baseline, which selects `K` from a grid and lands at ~3, is now significantly *better*
(p < 1e-5).

**The mechanism is visible in `S_total`.** The over-split `induce_rate` tree has
`S_total` 17.286 / 17.083 — **lower** than the flat baseline's 17.849 / 17.591. So the
criterion is doing exactly what it was asked: minimising `S(root)` prefers the 36-leaf tree.
`S(root)` is **not self-regularising**. Each additional split lowers the leaf rates enough
to pay for the extra path-entropy term, so minimising it drives the induction to the
capacity limit. There is no term in the recursion that penalises *spurious* splits — only
the entropy cost of the path, which the residual-rate gain always outruns.

**What this explains.** Rounds 3–9 were run at `max_depth=2`, which capped the recursion at
3–6 leaves — accidentally close to the truth in the round-3/7/8 configurations (6 leaves) and
too small in round 9 (8 leaves). That cap, not the criterion, was producing the reasonable
trees. Once the cap is removed the criterion's behaviour is unambiguous.

**Initial interpretation.** The honest conclusion for this line is negative about the
criterion: **minimising the recursive coding rate does not select a good tree; it
over-splits whenever capacity allows, and a flat GMM whose `K` is selected by the same
criterion does better at both the leaf and the coarse level.** The coding rate remains
load-bearing *within* the recursive family — `induce_rate` (34 leaves, ARI 0.31) still beats
`induce_nll` (64 leaves, ARI 0.08) — but that is a statement about the leaf functional, not
about hierarchical learning. The natural repair is an explicit complexity penalty (a per-leaf
cost, or a minimum-description-length form where the model cost of a leaf is counted), which
the current recursion does not have.

**Alternative explanations.** (i) Greedy induction with a depth-first split rule may over-split
for reasons unrelated to the criterion (a myopic split cannot be undone); a global search over
trees might behave differently. (ii) `max_children=4` at three levels allows 64 leaves, far
above the 8 true ones, so the criterion is being asked to self-regularise over a 8× capacity
range — a harder test than a real application would pose. (iii) The flat baseline's `K` grid
stops at 10, which happens to be near the truth; extending it would test whether *it* also
over-splits when given room. (iv) Five seeds, one held-out configuration.

**Next action.** (1) Extend the flat baseline's `K` grid to 64 so both sides face the same
capacity range — if the flat baseline also over-splits, the problem is the criterion family
and not the recursion. (2) Add an explicit per-leaf complexity penalty to `S` and re-test
whether the recursion then stops near the truth. (3) If neither works, record the line as
negative on the criterion and move the effort to paper 1.

---

## Round 11 — can an explicit complexity penalty stop the over-splitting?

**What was verified.** Round 10 showed `S(root)` is not self-regularising: given the
capacity, the greedy recursion runs to 34–40 leaves against 8 true, and the over-split tree
scores *lower* on `S(root)` than the flat baseline. This round adds the missing term in the
standard minimum-description-length form. `S` is a *per-sample* description length, so the
model cost of a leaf must also be per-sample:

```
S(leaf) = R(Z_leaf, eps) + lambda * k * log(m_leaf) / m_leaf
```

with `m_leaf` the samples reaching the leaf and `k` the free parameters needed to describe it.
Two choices of `k` are compared and are **different model versions**: `'dim'` (`k = d`, the
cost of a full-covariance Gaussian) and `'rank'` (`k` = participation ratio of the leaf's
scatter spectrum, the cost of the subspace it actually occupies). `lambda = 0` recovers round
10 exactly and is the control.

**What changed.** Only the leaf functional. Same held-out generator
(`coarse=(3,3,2)`, `equal_rank=4`, `dim=48`, `noise=0.15`, `n=3000`), `overlap=0.0`,
`max_depth=3`, `max_children=4`, normalized features. **Two seeds** — the grid is expensive
(12 induced trees per seed at depth 3) and this round is a mechanism check, not a
confirmation.

**Run configuration.**
```
.venv/bin/python research/paper2/exp6_mdl.py --seeds 0 1 --overlaps 0.0 \
    --lams 0.0 0.1 1.0 10.0
```
Results: `research/paper2/results/round11/{sweep.csv, sweep_mean.csv, meta.json,
fig_mdl.png}`.

**What actually happened.** Mean over 2 seeds:

| `k` | λ | #leaves | leaf ARI | coarse ARI (matched) |
|---|---|---|---|---|
| `dim` | 0.0 | 40.0 | 0.302 ± 0.011 | 0.602 |
| `dim` | 0.1 | 26.5 | 0.366 ± 0.025 | 0.602 |
| `dim` | 1.0 | **3.0** | **0.420 ± 0.003** | 0.798 |
| `dim` | 10.0 | **3.0** | **0.420 ± 0.003** | 0.798 |
| `rank` | 0.0 | 40.0 | 0.302 ± 0.011 | 0.602 |
| `rank` | 0.1 | 40.0 | 0.302 ± 0.011 | 0.602 |
| `rank` | 1.0 | 26.5 | 0.366 ± 0.025 | 0.602 |
| `rank` | 10.0 | **3.0** | **0.420 ± 0.003** | 0.798 |
| — | `induce_nll` | 64.0 | 0.078 ± 0.005 | 0.555 |
| — | `induce_zero` | 1.0 | 0.000 | 0.000 |
| — | `flat_select_S_total` | 3.0–4.0 | 0.418–0.434 | 0.927 |
| — | true tree | **8** | 1.000 | 1.000 |

**The penalty works as a regulariser, and it regularises all the way to the flat baseline.**
As λ grows the tree shrinks monotonically (40 → 26.5 → 3 leaves) and leaf ARI rises
(0.302 → 0.366 → 0.420). The two `k` choices are simply rescalings of λ — `rank` ≈ `dim`/12
here, since the leaves are 4-dimensional subspaces in 48 ambient dimensions — so they trace
the same curve shifted along the λ axis. That is expected and confirms the penalty is doing
what MDL says it should.

But at λ ≥ 1 (`dim`) or λ = 10 (`rank`) the recursion **converges to the same 3-leaf tree as
`flat_select_S_total`** (ARI 0.420 vs 0.418–0.434), not to the 8-leaf truth. The penalty fixes
round 10's over-splitting and then removes the recursion's advantage along with it.

**Initial interpretation.** Two conclusions, one positive and one negative:

* **Positive (theory).** The recursive coding rate needs an explicit model-cost term; the
  path-entropy/residual-rate balance alone does not regularise. With the term present the
  recursion is well-behaved and monotone in λ. This is a genuine correction to the model
  suggested by the round-10 evidence.
* **Negative (result).** Even regularised, the recursion does not recover a hierarchy that a
  flat GMM with `K` selected by the same criterion cannot. On this generator the 8-leaf
  structure is simply not recoverable by either — leaf ARI ≈ 0.42 is a ceiling shared by
  every method — so the recursion is being asked to find structure that the features do not
  contain.

**Alternative explanations.** (i) Two seeds; the λ ≥ 1 rows have std 0.003, which is
suspiciously tight and probably reflects that both seeds converge to the same 3-leaf tree.
(ii) The ceiling may be a *capacity* problem again: `max_children=4` at depth 3 allows 64
leaves, so capacity is not the limit, but the greedy split rule is myopic and cannot undo a
bad split. (iii) The generator with `equal_rank=4`, `dim=48`, `noise=0.15` may genuinely be
too hard — 4-dimensional subspaces in 48 dimensions at that noise level are nearly
indistinguishable, and no criterion would recover 8 of them. (iv) λ was chosen after seeing
round 10, so the "λ ≥ 1 works" reading is exploratory.

**Next action.** (1) Establish whether the 8-leaf structure is recoverable *at all* on this
generator — run an oracle-partition upper bound (GMM initialised at the true leaf centres) to
find the ceiling. If the ceiling is ≈0.42, the generator is the problem and the line should
move to an easier, still-held-out configuration rather than tune λ further. (2) Do not tune λ
on the same configuration used for the claim.

---

## Round 12 — the recoverability ceiling: the held-out configuration was too hard

**What was verified.** Round 11 ended with an open question: is the 8-leaf structure on the
held-out generator recoverable *at all*? If not, rounds 9–11 were measuring the generator's
difficulty rather than the criterion's quality, and their negative conclusions must be
discounted. This round measures the ceiling directly.

**What changed.** No new model. Three upper bounds on the same held-out data
(`coarse=(3,3,2)` → 8 leaves, `equal_rank=4`, `dim=48`, `noise=0.15`, `n=3000`,
`overlap=0.0`, normalized), 3 seeds:

* `gmm_trueK_ninit5` — full-covariance GMM with the **true** `K=8`, 5 restarts;
* `gmm_oracle_init` — the same GMM **initialised at the true leaf centres** (an oracle: it is
  given where the leaves are and only has to fit them);
* `kmeans_trueK` — KMeans with the true `K`, 20 restarts;
* `gmm_trueK_unnormalized` — the first of these on unnormalized features, for reference.

**Run configuration.**
```
# inline; results written to research/paper2/results/round11/ceiling.csv
```
Results: `research/paper2/results/round11/ceiling.csv`.

**What actually happened.** Mean over 3 seeds:

| method | leaf ARI | coarse ARI |
|---|---|---|
| `gmm_oracle_init` (true K, true centres) | **0.327 ± 0.028** | 0.562 |
| `gmm_trueK_ninit5` (true K) | **0.324 ± 0.011** | 0.568 |
| `gmm_trueK_unnormalized` | 0.301 ± 0.003 | 0.493 |
| `kmeans_trueK` | 0.088 ± 0.010 | 0.127 |

**The ceiling is ≈ 0.33, and it is reached with the true number of components *and* the true
leaf centres.** Four-dimensional subspaces in 48 ambient dimensions at noise 0.15 are too
entangled for a full-covariance Gaussian to separate, even when told exactly where they are.

**This changes how rounds 9–11 must be read.**

* Round 9's non-replication is **explained by the generator, not by the method**. The held-out
  configuration is not a valid test of hierarchical learning, because its leaf structure is
  not identifiable by any method available here. The round-8 result (0.531 vs 0.470, p =
  0.0027) therefore stands as the best evidence in the line, and round 9 does not refute it —
  it simply measures a task that is too hard.
* Round 10's over-splitting result **still stands**, because it is about `S_total` preferring
  the 36-leaf tree (17.29 vs 17.85) — a property of the criterion, independent of whether the
  leaves are separable.
* Round 11's MDL result **still stands** as a statement about regularisation (the penalty
  shrinks the tree monotonically and fixes the over-splitting), but its "converges to the flat
  baseline" reading is weaker than stated: both are converging to a coarse-level solution
  because the leaf level is not identifiable.
* The leaf-ARI numbers in rounds 9–11 (0.42 for 3–4 leaves, above the 0.33 ceiling at 8
  leaves) are **not evidence of finding leaves**. ARI rewards the coarse grouping when leaves
  cannot be separated, so a 3-cluster solution scores higher than a correct 8-cluster one.
  Any comparison of methods at different induced-leaf counts on this generator is confounded by
  that.

**Initial interpretation.** The line needs a generator whose leaf structure is identifiable —
one where `gmm_oracle_init` reaches a high ARI — before any further comparison of criteria is
meaningful. The round-8 configuration (6 leaves, `dim=32`, `noise=0.1`, `equal_rank=3`) is
the only one so far that clears that bar, and it is also the only one that was inspected
repeatedly, so it cannot serve as the confirmation.

**Alternative explanations.** (i) `reg_covar=1e-6` may be too small for a 48-dimensional
full-covariance fit with 375 samples per leaf, making the GMM ill-conditioned rather than the
data inseparable; a larger `reg_covar` or a diagonal/tied covariance was not tried. (ii) The
oracle initialisation is only an initialisation — EM can still move away from it, so
`gmm_oracle_init` is an upper bound on EM-from-truth, not on the Bayes-optimal assignment.
(iii) Three seeds.

**Next action.** (1) Sweep `reg_covar` and covariance type for `gmm_oracle_init` to check
whether 0.33 is a conditioning artefact. (2) Build a generator whose oracle ceiling is high
(lower noise, higher SNR, or fewer ambient dimensions) and re-run the round-8 protocol on it
as the genuine independent confirmation. (3) Report leaf ARI **stratified by induced leaf
count**, so a coarse-level solution cannot masquerade as a leaf-level one.

---

## Round 13 — the 0.33 ceiling was a conditioning artefact (correction to round 12)

**What was verified.** Round 12 concluded that the held-out configuration's leaf structure is
not recoverable, because an oracle-initialised full-covariance GMM reached only leaf ARI
0.327. That conclusion rested on a single `reg_covar = 1e-6`. A 48-dimensional full covariance
fitted from ~375 samples per leaf with that regularisation is nearly singular, so the natural
alternative explanation is that the *fit* failed, not the data. This round separates the two,
and simultaneously measures the oracle ceiling across a grid of generator settings so that a
configuration for the genuine independent confirmation can be chosen on the basis of its
ceiling alone.

**What changed.** (i) `reg_covar ∈ {1e-6, 1e-4, 1e-2, 1e-1}` ×
`covariance_type ∈ {full, tied, diag}` × `{normalized, raw}` features, on the held-out
configuration. (ii) Seven generator configurations, two seeds each, all new — none of them was
used in rounds 3–12.

**Oracle diagnostic.** The ceiling estimator is `gmm_oracle_init`: a GMM with the true number
of components **initialised at the true leaf centres**. It uses labels and is reported as an
upper bound on EM-from-truth, never as a method result.

**Run configuration.**
```
.venv/bin/python research/paper2/exp7_ceiling.py --seeds 0 1
```
Results: `research/paper2/results/round13/{ceiling_grid.csv, ceiling_mean.csv,
ceiling_by_config.csv, meta.json, fig_ceiling.png}`.

**What actually happened.** Held-out configuration, all settings (mean over 2 seeds):

| cov | `reg_covar` | space | ceiling leaf ARI |
|---|---|---|---|
| `full` | 1e-6 | raw | 0.337 ± 0.001 |
| `full` | 1e-2 | raw | 0.558 ± 0.045 |
| **`full`** | **1e-1** | **raw** | **0.706 ± 0.021** |
| `full` | 1e-1 | normalized | 0.094 ± 0.132 |
| `tied` | any | any | 0.00–0.04 |
| `diag` | any | any | 0.04–0.12 |

Oracle ceiling by configuration (best over cov/reg/space):

| configuration | `dim` | `noise` | `equal_rank` | #leaves | ceiling |
|---|---|---|---|---|---|
| `d24-n002-r2` | 24 | 0.02 | 2 | 8 | **0.981** |
| `d24-n005-r3` | 24 | 0.05 | 3 | 8 | **0.972** |
| `d32-n010-r3-6L` | 32 | 0.10 | 3 | 6 | 0.949 |
| `d32-n010-r3` | 32 | 0.10 | 3 | 8 | 0.888 |
| `d32-n005-r3` | 32 | 0.05 | 3 | 8 | 0.831 |
| `d16-n005-r2` | 16 | 0.05 | 2 | 8 | 0.830 |
| `heldout-hard` | 48 | 0.15 | 4 | 8 | 0.721 |

**Three findings, one of which retracts round 12.**

* **Round 12's conclusion is retracted.** The ceiling on the held-out configuration is
  **0.706**, not 0.327 — it was a conditioning artefact of `reg_covar=1e-6` on a
  48-dimensional full covariance. The leaf structure *is* recoverable. Consequently the
  rounds 9–11 leaf-ARI numbers were produced by ill-conditioned GMMs and are not interpretable
  as statements about the criteria.
* **Only a full covariance can represent these configurations.** `tied` and `diag` collapse to
  ARI 0.00–0.12 at every `reg_covar`. The leaves are low-rank subspaces with different
  orientations, so a shared or axis-aligned covariance cannot express them. This is a real
  structural constraint on the model, not a tuning detail: **any configuration model for
  subspace data must be full-covariance**, which also means its parameter count grows as
  `d²/2` and the finite-sample problem gets worse as `dim` grows.
* **Regularisation must be scale-relative.** `full / reg=0.1` gives 0.706 on raw features but
  0.094 ± 0.132 on L2-normalized ones, because `reg_covar` is added directly to the diagonal
  while unit-norm features have per-coordinate variance ≈ 1/d ≈ 0.02 — so `reg=0.1` is a 5×
  over-smoothing. A fixed `reg_covar` is therefore **not comparable across normalized and raw
  feature spaces**, which is exactly the kind of silent convention mixing this project is
  supposed to avoid.

**Initial interpretation.** Rounds 9–11 must be re-run with a properly conditioned
configuration model before any of their conclusions can be used, and the re-run must fix the
regularisation *relative to the feature scale* (or standardize the features first) so that the
normalized and raw conditions are comparable. The round-8 result (0.531 vs 0.470, p = 0.0027)
was also produced with `reg_covar=1e-6`, so it is subject to the same caveat and cannot be
treated as established either.

**Alternative explanations.** (i) `gmm_oracle_init` is only an *initialisation* — EM can move
away from the truth, so 0.706 is a lower bound on the recoverability ceiling, not the ceiling.
(ii) Two seeds; the `full / reg=0.1 / norm` row has std 0.132, i.e. it is unstable rather than
merely bad. (iii) `reg_covar=0.1` was chosen after seeing the 1e-6 result, so "0.706" is an
exploratory number. (iv) The grid was chosen by me and is not exhaustive — `reg_covar` between
1e-2 and 1e-1 was not sampled.

**Next action.** (1) Re-run the round-8 protocol on a **new** high-ceiling configuration
(`d32-n010-r3`, ceiling 0.888) with a scale-relative regularisation, and with `reg_covar`
itself swept as part of the model rather than fixed. (2) Report leaf ARI stratified by induced
leaf count. (3) Treat rounds 3, 6, 7, 8, 9, 10, 11 as **suspect** until re-run — they all used
`reg_covar=1e-6`.

---

## Round 14 — the properly conditioned re-run on a new high-ceiling configuration

**What was verified.** Round 13 showed that rounds 3, 6–11 all used `reg_covar=1e-6` on
full-covariance GMMs, which is ill-conditioned at these dimensions, and that a fixed
`reg_covar` is not comparable across normalized and raw feature spaces. This round re-runs the
central comparison with (i) a scale-relative regularisation, (ii) a **new** generator
configuration chosen on the basis of its oracle ceiling alone, and (iii) the size-matched
coarse metric.

**The new configuration, fixed before running and used nowhere else:**
`d32-n010-r3` — `coarse=(3,3,2)` (8 true leaves), `equal_rank=3`, `dim=32`, `noise=0.1`,
`n_samples=3000`. Its oracle ceiling, measured in round 13, is **0.888**, so the leaf structure
*is* identifiable here. `overlap ∈ {0.0, 0.5}`, features L2-normalized,
`reg_covar = 1e-3` (≈3% of the per-coordinate variance 1/32 ≈ 0.031, i.e. scale-relative),
`max_depth=2`, `max_children=4`, 5 seeds.

**What changed.** Only the conditioning and the configuration. `reg_covar` is now a threaded
parameter of `recursive_gmm_tree`, `induce_tree` and `flat_gmm_selected` rather than a
hard-coded `1e-6`, and it is recorded in the output.

**Run configuration.**
```
.venv/bin/python research/paper2/exp3_model_ablation.py --seeds 0 1 2 3 4 \
    --overlaps 0.0 0.5 --normalize --equal_rank 3 --coarse 3 3 2 \
    --dim 32 --noise 0.1 --n_samples 3000 --max_depth 2 --max_children 4 \
    --reg_covar 1e-3 --out research/paper2/results/round14
```
Results: `research/paper2/results/round14/{sweep.csv, sweep_mean.csv, truth.csv,
meta.json, fig_ablation.png, fig_S_vs_quality.png}`.

**What actually happened.** Mean ± std over 5 seeds:

| overlap | `induce_rate` | `flat_select_S_total` | `flat_select_bic` | `induce_nll` | `induce_zero` |
|---|---|---|---|---|---|
| 0.0 | **0.4215 ± 0.0129** | 0.4074 ± 0.0179 | 0.3923 ± 0.0058 | 0.2197 ± 0.0489 | 0.000 |
| 0.5 | **0.4244 ± 0.0212** | 0.3978 ± 0.0161 | 0.3919 ± 0.0072 | 0.2194 ± 0.0504 | 0.000 |

Welch's t-test on leaf ARI:

| comparison | `overlap=0.0` | `overlap=0.5` |
|---|---|---|
| `induce_rate` vs `flat_select_S_total` | p = **0.195** | p = **0.058** |
| `induce_rate` vs `induce_nll` | p = **0.00047** | p = **0.00028** |

Coarse ARI, size-matched: `induce_rate` 0.836 / 0.567 against `flat_select_S_total` 0.752 /
0.699 — the rate-induced tree is better at `overlap=0` and worse at `overlap=0.5`. `S_total`
of the induced tree is lower than the flat baseline's (10.865 / 10.481 vs 10.914 / 10.532),
i.e. the criterion is being minimised as intended.

**What this establishes, and what it does not.**

* **Established — the coding rate is load-bearing within the recursive family.** `induce_rate`
  beats `induce_nll` (the *same* recursion with an unregularised Gaussian log-volume leaf) by
  roughly 2× on leaf ARI, p < 5e-4, on every configuration tested so far including this
  properly conditioned one. The entropy-only recursion still never splits. This is the one
  result in the line that has survived every re-run and every conditioning fix.
* **Not established — that the recursion beats flat clustering.** The margin over
  `flat_select_S_total` is +0.014 and +0.027 with p = 0.20 and p = 0.058 at five seeds. The
  direction is consistent across both overlaps and every configuration tried, but it is not
  significant here. Round 8's p = 0.0027 was obtained with `reg_covar=1e-6` and does not
  survive the conditioning fix.
* **Not established — any coarse-level advantage.** The size-matched coarse metric goes both
  ways.

**Initial interpretation.** The defensible claim for paper 2 is now a *leaf-functional* claim,
not a *hierarchical-learning* claim: on subspace-structured data, a recursive configuration
model whose leaf value is the MCR² coding rate recovers the leaves substantially better than
the same recursion with an unregularised log-volume, and the recursion needs an explicit
model-cost term to avoid over-splitting (rounds 10–11). Whether that recursion beats a flat
Gaussian mixture whose number of components is selected by the same criterion is an open
question with a consistent but non-significant positive trend, not a result.

**Alternative explanations.** (i) Five seeds is underpowered for a 0.02–0.03 margin; ten seeds
would settle it. (ii) `max_depth=2` caps the recursion at 4 leaves, which is what makes it
competitive — round 10 showed that at `max_depth=3` it over-splits to 34 leaves. So the
comparison at `max_depth=2` is partly a comparison of *capacity caps*, not of criteria.
(iii) `reg_covar=1e-3` was chosen as "≈3% of the per-coordinate variance" after round 13, so
it is a reasoned but still exploratory choice; it was not swept. (iv) The configuration, though
new, was selected *because* its ceiling was high — that is a selection on the outcome variable
and biases the comparison upward for every method equally, but it is still a selection.

**Next action.** (1) Ten seeds on this exact configuration to settle the +0.014/+0.027 margin.
(2) Sweep `reg_covar` as part of the model rather than fixing it. (3) Report leaf ARI
stratified by induced leaf count, so a coarse-level solution cannot masquerade as a leaf-level
one. (4) Stop expanding the synthetic sweep if the margin stays non-significant at ten seeds —
the leaf-functional claim is publishable on its own and the hierarchical claim is not.

---

## Round 15 — ten seeds, a `reg_covar` sweep, and leaf-ARI stratified by induced leaf count

**What was verified.** Round 14 left three open items: whether the +0.014/+0.027 margin over
the flat baseline survives ten seeds; whether it survives the choice of `reg_covar`; and
whether leaf ARI at matched induced-leaf count tells the same story as the aggregate.

**What changed.** Nothing in the model. Same configuration as round 14 (`d32-n010-r3`:
`coarse=(3,3,2)`, `equal_rank=3`, `dim=32`, `noise=0.1`, `n=3000`, normalized, `max_depth=2`,
`max_children=4`), `overlap ∈ {0.0, 0.5}`. Ten seeds at `reg_covar=1e-3`, then three seeds at
each of `reg_covar ∈ {1e-4, 1e-2}`. A new analysis script
(`research/paper2/analysis_stratified.py`) re-reads `sweep.csv` and bins leaf ARI by the number
of induced leaves; no new model runs.

**Run configuration.**
```
.venv/bin/python research/paper2/exp3_model_ablation.py --seeds 0 1 2 3 4 5 6 7 8 9 \
    --overlaps 0.0 0.5 --normalize --equal_rank 3 --coarse 3 3 2 --dim 32 --noise 0.1 \
    --n_samples 3000 --max_depth 2 --max_children 4 --reg_covar 1e-3 \
    --out research/paper2/results/round15
# and the same with --reg_covar 1e-4 / 1e-2 and --seeds 0 1 2
.venv/bin/python research/paper2/analysis_stratified.py \
    --rounds research/paper2/results/round15 research/paper2/results/round14
```
Results: `research/paper2/results/round15/`, `.../round15b_1e-4/`, `.../round15b_1e-2/`.

**What actually happened.** Leaf ARI, mean ± std, `reg_covar=1e-3`, **10 seeds**:

| overlap | `induce_rate` | `flat_select_S_total` | Welch p | `induce_nll` | Welch p |
|---|---|---|---|---|---|
| 0.0 | 0.4163 ± 0.0177 | 0.4097 ± 0.0167 | **0.406** | 0.2155 ± 0.0392 | 2.7e-9 |
| 0.5 | 0.4128 ± 0.0188 | 0.3930 ± 0.0122 | **0.0135** | 0.2470 ± 0.0559 | 2.3e-6 |

`reg_covar` sweep (3 seeds each), `induce_rate` vs `flat_select_S_total`:

| `reg_covar` | overlap 0.0 p | overlap 0.5 p | overlap 0.5 means |
|---|---|---|---|
| 1e-4 | 0.831 | 0.269 | 0.3961 vs 0.3656 |
| **1e-3** | 0.406 | **0.0135** | 0.4128 vs 0.3930 |
| 1e-2 | 0.759 | 0.911 | **0.4213 vs 0.4216** |

Leaf ARI stratified by induced leaf count (`reg_covar=1e-3`, 10 seeds):

| overlap | bin | `induce_rate` | `flat_select_S_total` |
|---|---|---|---|
| 0.0 | 2–3 leaves | 0.4218 (n=3) | 0.4201 (n=5) |
| 0.0 | 4–6 leaves | 0.4140 (n=7) | 0.3994 (n=5) |
| 0.5 | 2–3 leaves | **0.4234** (n=1) | **0.4234** (n=1) |
| 0.5 | 4–6 leaves | 0.4116 (n=9) | 0.3897 (n=9) |

**The recursion's advantage is not robust, and where it exists it is small and local.**

* **It does not survive the `reg_covar` sweep.** The one significant cell (`overlap=0.5`,
  `reg_covar=1e-3`, p = 0.0135) is significant at *one* of three regularisation values. At
  `reg_covar=1e-2` the two methods are indistinguishable (0.4213 vs 0.4216, p = 0.91); at
  `1e-4` also (p = 0.83 / 0.27). Three seeds at the two non-significant values is low power,
  but the *effect sizes* also collapse — this is not merely a power problem.
* **It is entirely a 4–6-leaf phenomenon.** In the 2–3-leaf bin the two methods tie
  (0.4218 vs 0.4201), and at `overlap=0.5` they return the **identical tree** (0.4234 both,
  3 leaves, one seed each). All of the aggregate margin comes from the 4–6-leaf bin
  (+0.015 and +0.022).
* **The model-level ablation is unaffected and overwhelming.** `induce_rate` beats
  `induce_nll` by 0.17–0.20 leaf ARI at every regularisation value; at `reg_covar=1e-3` with
  ten seeds the p-values are 2.7e-9 and 2.3e-6. The entropy-only recursion still never splits.

**Initial interpretation.** The line's two claims now have clearly different status.

* **Robust and publishable on its own:** on subspace-structured data, a recursive
  configuration model whose leaf value is the MCR² coding rate recovers the leaves far better
  than the *same* recursion with an unregularised Gaussian log-volume leaf, and the recursion
  requires an explicit model-cost term to avoid over-splitting. This survived every
  configuration, every conditioning fix and every regularisation value tried.
* **Not supported:** that minimising the recursive coding rate learns a *hierarchy* better than
  a flat Gaussian mixture whose number of components is selected by the same criterion. The
  margin is 0.007–0.020, is significant at one regularisation value out of three, exists only
  in the 4–6-leaf bin, and vanishes entirely when both methods settle on 3 leaves — where they
  return the same tree.

**Alternative explanations.** (i) `max_depth=2` caps the recursion at 4 leaves, which is what
makes it competitive; at `max_depth=3` it over-splits to 34 leaves (round 10). So the entire
positive result lives inside a capacity cap that the flat baseline does not share, and the
comparison is partly one of caps. (ii) Three seeds at `reg_covar ∈ {1e-4, 1e-2}` is underpowered
for a 0.02 margin. (iii) The configuration was selected because its oracle ceiling was high,
which is a selection on the outcome. (iv) One generator family, synthetic and axis-aligned.

**Next action.** Stop expanding the synthetic sweep — the hierarchical claim is not there, and
further tuning on this configuration would be selection on noise. What remains worth doing is
(1) report the leaf-functional claim with its ablations, (2) test the recursion against the flat
baseline at *matched capacity* (extend the flat `K` grid to 64, and let the recursion run at
`max_depth=3` with the MDL penalty of round 11 so it does not over-split), and (3) move to a
real two-level taxonomy, which the synthetic line cannot substitute for.

---

## Round 20 — the second real taxonomy (RCV1-v2): the coarse advantage does not fully replicate

Config: RCV1-v2 (Reuters Corpus Volume 1, reformatted at
<https://github.com/wanxueyao/RCV1-Dataset>), ten days 1996-08-20 .. 1996-08-29, kept under
gitignored `data/rcv1/`. Two restrictions, both recorded in `common/rcv1.py` because they shape the
dataset: **single-topic documents only** (RCV1 is multi-label, so a document's "true leaf" is
otherwise undefined; 88% of the corpus qualifies), and **at most 8 leaves per coarse group** (RCV1
has 9-32 leaves per group and a depth-2 tree with `max_children=K` costs about `K^3` greedy fits,
so the full 82-leaf tree is not representable at any feasible `K`; keeping the 8 most frequent
leaves per group retains 88% of the single-topic documents). Result: 11914 documents, **4 coarse
groups x 8 leaves = 32 leaf topics**, leaf frequencies spanning 47 to 1562 documents.
Features and protocol identical to round 19: TF-IDF fitted on train -> SVD(32) -> L2, stratified
70/30 by leaf, test n=3575, `eps=0.5`, `reg_covar = 0.02 x per-coordinate variance`,
`max_depth=2`, `max_children=8`, 3 seeds. Code: `exp11_rcv1.py`. Numbers in
`results/round20/sweep.csv`; settings in `results/round20/meta.json`.

**Question.** Round 19 found the recursion recovers the coarse hierarchy far better than flat
baselines on WOS-11967 while losing on leaves. One dataset cannot say whether the coarse advantage
is a property of the method or of WOS. RCV1 is the contrast case: news text rather than scientific
abstracts, 4 coarse groups rather than 7, and very unbalanced leaf frequencies.

**Leaf ARI against the 32 true topics (3 seeds):**

| method | leaf ARI | ±std | leaves | `par_ari_matched` | `parent_recovery` |
|---|---|---|---|---|---|
| `flat_oracle_K` | **0.3570** | 0.0170 | 32 | −0.0219 | 0.3125 |
| `kmeans_select` | 0.3557 | 0.0091 | 35 | −0.0219 | 0.3750 |
| `ward_oracle` | 0.3532 | 0.0098 | 32 | **0.3987** | 0.5938 |
| `flat_select_S_total` | 0.3368 | 0.0198 | 35 | −0.0195 | 0.3229 |
| `flat_select_bic` | 0.3296 | 0.0224 | 10 | 0.0779 | 0.5729 |
| `induce_rate` | 0.2654 | 0.0103 | 58.3 | 0.1631 | **0.6354** |
| `induce_nll` | 0.2583 | 0.0035 | 64 | 0.1631 | 0.6354 |

**What actually happened.** The leaf result replicates and gets worse; the coarse result splits.

1. **Leaves: the recursion loses, significantly and by more than on WOS.** `induce_rate` vs
   `flat_oracle_K` −0.092 (p = 0.003), vs `kmeans_select` −0.090 (p < 0.001), vs `ward_oracle`
   −0.088 (p < 0.001), vs `flat_select_S_total` −0.071 (p = 0.012). On WOS the same comparison was
   −0.022 to −0.030. The recursion over-splits to 58-64 leaves against 32 true, i.e. to the
   `max_depth x max_children` ceiling, and the over-splitting costs more here because RCV1's leaf
   frequencies are very unbalanced (47 to 1562 documents).
2. **Coarse: the two coarse metrics disagree, and only one of them replicates.** `parent_recovery`
   — for each true leaf, is the majority predicted parent correct — is highest for the recursion
   (0.635 vs 0.31-0.38 for the flat methods, p = 0.004-0.007), matching WOS. But `par_ari_matched`
   — the induced parent partition merged down to 4 groups label-free, then ARI — is **0.163 for the
   recursion against 0.399 for `ward_oracle`** (p = 0.081). On WOS the recursion won this metric
   outright (0.497 vs 0.17-0.32). So the recursion reliably puts each true leaf under the right
   parent, but on RCV1 its *parent partition* is worse than Ward's.
3. **The coding-rate leaf is again not load-bearing.** `induce_rate` vs `induce_nll`: +0.007 leaf
   ARI (p = 0.358) and identical coarse metrics. Same as WOS (+0.004, p = 0.60) and round 18.

**Initial interpretation.** Across two real taxonomies the recursion does one thing consistently: it
assigns true leaves to the correct parent better than flat methods do. It does not produce a better
parent *partition* than Ward, and it does not recover leaves. The WOS coarse-level win was real but
metric-specific and dataset-specific; the honest statement of the finding is the narrower one.

**Alternative explanations.** (i) The 8-leaves-per-group restriction makes RCV1 balanced by
construction, which the original is not; the unbalanced frequencies that remain (47-1562) are a
property of the kept leaves, and the recursion's over-splitting may interact with them. (ii)
`max_children=8` exactly equals the true branching factor, so the recursion has no slack; a larger
cap would let it over-split further, a smaller one would make it capacity-limited. (iii) SVD(32)
explains 12.2% of the variance on RCV1 against 6.2% on WOS at `dim=32` (9.0% at `dim=64`), and all methods score lower on RCV1
leaves (0.26-0.36 vs 0.43-0.48), so the dataset is harder in absolute terms and the gaps are not
directly comparable across the two rounds. (iv) `parent_recovery` is not size-matched: the
recursion induces 58 leaves against the flat baselines' 32-35, and more induced leaves give more
chances to place a true leaf's samples under the right parent. `ward_oracle` induces exactly 32 and
scores 0.594, so the advantage survives, but it is not clean.

**Next action.** Two real taxonomies is enough to state the finding and its boundary. What remains
open is whether the leaf-level loss is a property of the criterion or of the features: every method
scores in a narrow band on leaves in both datasets, which points at the TF-IDF+SVD features rather
than at the recursion.

## Round 19 — the recursion on a real two-level taxonomy (WOS-11967)

Config: WOS-11967, 11967 Web-of-Science abstracts, **verified** hierarchy of 7 coarse groups and
33 leaf topics (3-5 leaves per group). Features: TF-IDF (`max_features=20000`, `sublinear_tf`,
`min_df=3`, English stopwords) fitted on the training split only → `TruncatedSVD(dim)` → L2
normalize. Stratified 70/30 split by leaf label; every method clusters the **test** batch
(n=3591), so all methods share one inference mode (transductive on that batch).
`eps=0.5`, `reg_covar = 0.02 x per-coordinate variance`, `max_depth=2`, `max_children=7`
(the truth has 7 coarse groups, so a smaller cap would have decided the result by capacity
rather than by criterion). 3 seeds at `dim=32`, 2 seeds at `dim=64`.
Code: `exp10_wos.py`, loader `common/wos.py`. Data mirrored from
<https://github.com/wuchengyuan88/document-classification> (original: Kowsari et al., HDLTex,
<https://data.mendeley.com/datasets/9rw3vkcfy4/2>), kept under `data/` which is gitignored.
Command and settings in `results/round19/meta.json`; numbers in `results/round19/sweep.csv`.

**Question.** Rounds 14-18 ran on synthetic subspaces, where the leaf functional turned out to be
load-bearing (round 15) and the recursion tied the flat baselines (rounds 15/16). Does either
result survive on real data with a labelled hierarchy?

**`dim=32`, 3 seeds (leaf ARI against the 33 true topics):**

| method | leaf ARI | ±std | leaves | `par_ari_matched` | `parent_recovery` |
|---|---|---|---|---|---|
| `kmeans_select` | **0.4783** | 0.0086 | 35 | 0.1707 | 0.3030 |
| `flat_select_S_total` | 0.4723 | 0.0111 | 35 | 0.3196 | 0.3333 |
| `flat_oracle_K` | 0.4700 | 0.0093 | 33 | 0.2789 | 0.3333 |
| `induce_rate` | 0.4480 | 0.0069 | 46.7 | **0.4971** | **0.7374** |
| `induce_nll` | 0.4440 | 0.0098 | 49 | 0.4971 | 0.7374 |
| `ward_oracle` | 0.4284 | 0.0190 | 33 | 0.4683 | 0.7576 |
| `flat_select_bic` | 0.1941 | 0.0234 | 6.3 | 0.4991 | 0.7374 |

**`dim=64`, 2 seeds** — same ordering: `induce_rate` leaf ARI 0.4271 vs `flat_select_S_total`
0.4808, `kmeans_select` 0.4712, `flat_oracle_K` 0.4763, `ward_oracle` 0.4045; `par_ari_matched`
0.4886 vs 0.02-0.20 for the flat methods; `parent_recovery` 0.7576 vs 0.30-0.36.

**What actually happened.** Three things, and they point in different directions.

1. **On leaves the recursion is behind the flat baselines, significantly.** At `dim=32`:
   `induce_rate` vs `kmeans_select` −0.030 (p = 0.010), vs `flat_select_S_total` −0.024
   (p = 0.042), vs `flat_oracle_K` −0.022 (p = 0.034). It is *ahead* of `ward_oracle` by +0.020
   but that is not significant (p = 0.21). At `dim=64` the same gaps are −0.044 to −0.054
   (p = 0.09-0.19, not significant at 2 seeds) and +0.023 over Ward (p = 0.21).
2. **On the coarse level the recursion wins by a wide margin, significantly.** `parent_recovery`
   +0.43 vs `kmeans_select` (p = 0.010), +0.40 vs `flat_select_S_total` (p = 0.012), +0.40 vs
   `flat_oracle_K` (p = 0.006); `par_ari_matched` +0.18 to +0.33 (p = 0.006-0.080). The flat
   methods essentially do not recover the 7 coarse groups (0.17-0.32 ARI); the recursion recovers
   them at 0.50. `flat_select_bic` matches the recursion's coarse score only by collapsing to
   6.3 leaves, i.e. by returning the coarse partition as its leaves and scoring 0.194 on leaves.
3. **The coding-rate leaf functional contributes nothing here.** `induce_rate` vs `induce_nll`:
   +0.004 leaf ARI (p = 0.60) at `dim=32`, and *identical* at `dim=64` (0.4271 both, every metric
   equal). Round 15's "the coding rate is load-bearing" does **not** replicate on real data.

**Initial interpretation.** The recursion learns the *hierarchy* and not the *leaves*. That is the
opposite of what rounds 14-18 suggested, and the mechanism is visible in the leaf counts: the
recursion over-splits to 46-49 leaves against 33 true, and over-splitting costs leaf ARI but costs
nothing at the coarse level, where the extra leaves still sit under the right parent. On synthetic
subspaces the unregularised NLL over-split *catastrophically* (16 leaves at the capacity ceiling,
ARI 0.22 vs the rate's 0.42), which is why the rate looked load-bearing there; on WOS both
functionals over-split to about the same degree, so the rate's regularisation has nothing to
protect against. **The round-15 leaf-functional claim is a property of the synthetic generator,
not of the method.**

**Alternative explanations.** (i) The features are weak: TF-IDF + SVD(32) explains only 9% of the
variance, and every method lands in a narrow 0.43-0.48 band on leaves, so the leaf comparison may
be dominated by feature quality rather than by the criterion. `dim=64` gives the same ordering,
which argues against this being a dimension artefact, but a stronger encoder could move all
numbers. (ii) `parent_recovery` and `par_ari_matched` are not fully size-matched: a method that
induces more leaves gets more chances to place a true leaf's samples under the right parent, and
the recursion induces 46-49 leaves against the flat baselines' 33-35. `ward_oracle` induces
exactly 33 and still scores 0.468/0.758, so the coarse advantage is not purely a leaf-count
artefact, but it is not clean either. (iii) `flat_oracle_K` uses `n_init=3` while
`flat_select_*` use `n_init=1`; the oracle is therefore the *stronger* flat baseline, which makes
the recursion's coarse-level win harder to explain away, not easier. (iv) The `eps` sweep below
was run on the test set, so it is **exploratory** and is reported as a diagnostic only.

**Diagnostic: `eps` has no headroom (exploratory, test set, 1 seed, `dim=32`).** `induce_rate`
leaf ARI by `eps`: 0.4412 (≤0.25) → **0.4552 (0.5)** → 0.2328 (1.0) → 0.0000 (≥2.0), with leaves
49 → 46 → 13 → 1. `induce_nll` is flat at 0.4412 for every `eps`, as expected since its leaf
functional does not use `eps`. The operating point `eps=0.5` was fixed in rounds 14-18 before
WOS was touched, and it sits at the peak of a narrow peak; nothing is gained by moving it.

**Data caveat.** The mirrored `Y.txt` contains **33** leaf labels with per-group counts
(5,3,5,5,5,5,5), whereas the HDLTex paper describes WOS-11967 as 7 groups x 5 sub-classes = 35.
The mirror is missing two leaf classes (or merges them). `YL2.txt` (5 classes) is *not* a
coarsening of `Y` or `YL1` and is not used. All numbers here are for the hierarchy as it exists in
the file: 7 coarse → 33 leaves.

**Baseline numbers from the literature are not comparable.** Every published WOS-11967 result is
**supervised** classification accuracy — HDLTex 86.07%, DNN 80.02%, CNN 83.29%, SVM 80.65%,
Bi-LSTM 92.81% — on a different task with a different metric. They are cited as context for what
the dataset supports, not as a comparison to the unsupervised ARI above.

**Next action.** The leaf-functional claim is now settled as synthetic-only. What remains open for
paper 2 is whether the coarse-level advantage is worth a paper on its own, and whether it survives
a stronger feature encoder.

## Round 17 — the coding rate's `eps` *is* the regulariser: one parameter, three regimes

Config: `d32-n010-r3` (`coarse=(3,3,2)` 8 leaves), `equal_rank=3`, `dim=32`, `noise=0.1`, `n=3000`,
`normalize=True`, `max_depth=2`, `max_children=4`, `reg_covar=1e-3` (the round-15 operating point),
5 seeds × `overlap ∈ {0.0, 0.5}`, both `eps` and the round-11 MDL `λ` traced over their ranges.
Code: `exp8_epsilon_mechanism.py`. Command and `results/round17/meta.json` record the settings;
`results/round17/{sweep.csv,sweep_mean.csv,truth.csv,fig_epsilon.png}`. New in this round: `--epss`.

**Question.** Round 11 introduced an MDL penalty `λ·log(n)` per split to stop the entropy-only recursion
over-splitting, and round 14/15 replaced the leaf objective with the coding rate and got a different
number of leaves. Are these two different fixes, or one? Concretely: in
`R(Z, eps) = 0.5·Σ log(1 + p/(m·eps)·λ_i(ZᵀZ))` the `I + .` term already supplies a variance floor, so
`eps` plays exactly the role of a regularisation weight. If that reading is right, then sweeping `eps`
must trace the same curve that sweeping `λ` traced in round 11 — and the unregularised limit must
reproduce the over-splitting we attribute to the MDL problem.

**Conditions.** Only `eps` and the MDL `λ` vary. Data, splits, inference mode, seeds, `reg_covar`,
normalization, `max_depth`/`max_children` and the flat baselines are identical across the sweep.

| `eps` | induced leaves | leaf ARI (ovl 0.0) | leaf ARI (ovl 0.5) |
|---|---|---|---|
| 1e-4 | 12.0 / 12.8 | 0.3607 | 0.3408 |
| 1e-3 | 12.0 / 12.8 | 0.3607 | 0.3408 |
| 1e-2 | 11.4 / 9.8 | 0.3701 | 0.3941 |
| 1e-1 | 9.2 / 9.2 | 0.3874 | 0.3994 |
| **0.5** | **3.8 / 4.2** | **0.4215** | **0.4244** |
| 1.0 | 3.0 / 3.6 | 0.4204 | 0.4155 |
| 5.0, 20, 100 | 1.0 / 1.0 | 0.0000 | 0.0000 |

`induce_nll` limit (`eps → 0` of the log-volume): 16.0 leaves / 0.2197 / 0.2194.
Flat baselines at `eps=0.5`: `flat_select_S_total` 3.4 / 4.2 leaves, ARI 0.4074 / 0.3978;
`flat_select_bic` 4.2 / 4.4 leaves, ARI 0.3923 / 0.3919.

**What actually happened.** One parameter, three regimes, in the order the coding-rate reading predicts:
1. **`eps → 0`: over-splitting.** 12 leaves at `eps ≤ 1e-3`, and the unregularised Gaussian limit goes to
   the `max_depth`/`max_children` ceiling of 16 leaves with leaf ARI 0.2197/0.2194 — the same
   over-splitting round 10 diagnosed and round 11 fixed with `λ`.
2. **`eps ≈ 0.5–1`: the usable regime.** 3–4 leaves, leaf ARI 0.42 — the same number round 15 reported
   for the operating point, which is now explained rather than tuned: it is the `eps` at which the
   coding rate's variance floor matches the noise level.
3. **`eps ≫ 1`: collapse.** The split gain goes negative everywhere, so the recursion never splits and
   returns one leaf (ARI 0.0). This is the coding-rate analogue of the round-11 penalty being too large.

`eps` and the MDL `λ` are therefore two parameterisations of one regularisation, and the flat baseline's
criterion is the same criterion evaluated at a different `eps`. That closes the round-11 open question:
the MDL penalty and the coding-rate floor are the same knob, so the round-15/16 "flat catches up" result
is not a separate mystery — it is the flat baseline being evaluated on the same regularised objective.

**Initial interpretation.** The honest framing of this paper is *one regularisation, three regimes*: the
coding rate is not a free lunch that beats every baseline, it is a principled way to place the
regulariser that every configuration model needs. The `eps` value that makes the recursion work is the
one that makes the flat model work too, and the two land in the same place — which is exactly what
rounds 15/16 measured, now with a mechanism behind it.

**Next action.** Paper 2's synthetic line is closed. The remaining work is (a) report the
leaf-functional claim (rate beats unregularised log-volume) with its ablations, and (b) move to a real
two-level taxonomy, since that is where the hierarchy claim can still be tested.

## Round 16 — matched-capacity control: extending the flat `K` grid changes nothing

**What was verified.** Round 15's first alternative explanation was that the recursion's
competitiveness comes from a capacity cap the flat baseline does not share: `max_depth=2` holds
the recursion to 4 leaves while the flat baselines search `K ∈ {2..10}`. If the flat baseline
also over-splits when given room, the cap is not the explanation; if it does not, the cap
matters.

**What changed.** Only the flat `K` grid: `{2,3,4,5,6,8,10,14,20}` instead of `{2..10}`, so the
flat baselines may select up to 20 components — five times the recursion's cap. Same
configuration as round 14/15 (`d32-n010-r3`), `overlap=0.0`, `reg_covar=1e-3`, normalized,
3 seeds.

**Run configuration.**
```
.venv/bin/python research/paper2/exp3_model_ablation.py --seeds 0 1 2 --overlaps 0.0 \
    --normalize --equal_rank 3 --coarse 3 3 2 --dim 32 --noise 0.1 --n_samples 3000 \
    --max_depth 2 --max_children 4 --reg_covar 1e-3 --k_grid 2 3 4 5 6 8 10 14 20 \
    --out research/paper2/results/round16
```
Results: `research/paper2/results/round16/{sweep.csv, sweep_mean.csv, truth.csv,
meta.json, fig_ablation.png, fig_S_vs_quality.png}`.

**What actually happened.** Mean over 3 seeds:

| method | leaf ARI | #leaves selected | `S_total` |
|---|---|---|---|
| `induce_rate` | **0.4200 ± 0.0179** | 4.33 | 10.892 |
| `flat_select_S_total` | 0.4087 ± 0.0171 | **3.33** | 10.934 |
| `flat_select_bic` | 0.3917 ± 0.0047 | 4.00 | 11.002 |
| `induce_nll` | 0.2025 ± 0.0187 | 16.00 | 11.947 |
| `induce_zero` | 0.000 | 1.00 | 13.127 |

**The capacity asymmetry is not the explanation.** Given room to select up to 20 components,
`flat_select_S_total` still stops at 3.33 leaves and its leaf ARI is unchanged
(0.4087 here vs 0.4097 in round 15 with the `{2..10}` grid). It does not over-split, because
`S_total` itself penalises the extra leaves enough when the model is flat — the over-splitting
in round 10 came from the *recursive* greedy rule, where each split is evaluated against its
own subtree and the path-entropy cost is paid incrementally.

So the recursion's cap at 4 leaves is a genuine property of the criterion's interaction with
the greedy rule, not an artificial handicap that flatters it. The margin over the flat
baseline stays at +0.011, consistent with round 15's non-significant +0.007 at this overlap.

**Initial interpretation.** This closes the last methodological objection to the round-15
reading: the recursion's small advantage over a flat `S_total`-selected GMM is not an artefact
of asymmetric capacity, and it is not significant at `overlap=0.0`. The line's conclusion
stands as stated in round 15.

**Alternative explanations.** (i) Three seeds. (ii) The `K` grid is still discrete; `K=7, 9,
11, 12, 13, 15..19` were skipped, so "it stops at 3.33" is a statement about the grid, not
about all `K`. (iii) Only `overlap=0.0` was re-run.

**Next action.** As round 15: report the leaf-functional claim with its ablations; move to a
real two-level taxonomy. No further synthetic sweeps.

---

## Round 21 — 聚类准确率与叶数混淆因素(`exp12_accuracy_diag.py`)

**命令**
```bash
.venv/bin/python research/paper2/exp12_accuracy_diag.py --dataset wos  --seeds 0 1 2
.venv/bin/python research/paper2/exp12_accuracy_diag.py --dataset rcv1 --seeds 0 1 2 \
    --max_children 8 --out research/paper2/results/round21_rcv1
```

**设置**:与 round 19/20 完全一致(`dim=32, eps=0.5, max_depth=2, reg_rel=0.02, k_grid=[2,3,4,5,7,10,14,20,28,35]`;WOS `max_children=7`,RCV1 `max_children=8`)。3 个种子。

**动机**:匹配准确率的上界是 `min(真叶数, 预测叶数)`。我们诱导 46.7/58.3 个叶而真值 33/32,所以低分有两种读法 —— 划分错,或划分对但过分裂。`leaf_ari` 分不开。用仓库已有的无标签合并 `merge_to_n_groups`(产生 `par_ari_matched` 的同一操作)压到真叶数再测。

**结果(WOS dim=32)**

| 方法 | 叶数 | `acc` 原始 | `acc` 叶数匹配后 | `nmi` 匹配后 |
|---|---|---|---|---|
| K-Means | 35.0 | 0.6337 | 0.6084 | 0.6572 |
| flat GMM(`S_total`) | 35.0 | 0.6153 | 0.6137 | 0.6584 |
| flat GMM(真 K) | 33.0 | 0.6088 | 0.6088 | 0.6575 |
| Ward(真 K) | 33.0 | 0.5892 | 0.5892 | 0.6390 |
| **OURS `induce_rate`** | 46.7 | 0.5603 | **0.5828** | 0.6462 |
| `induce_nll` | 49.0 | 0.5571 | 0.5722 | 0.6422 |
| flat GMM(BIC) | 6.3 | 0.1986 | 0.1986 | 0.4977 |

**结果(RCV1 dim=32)**

| 方法 | 叶数 | `acc` 原始 | `acc` 叶数匹配后 | `nmi` 匹配后 |
|---|---|---|---|---|
| flat GMM(真 K) | 32.0 | 0.4531 | 0.4531 | 0.6229 |
| Ward(真 K) | 32.0 | 0.4455 | 0.4455 | 0.6120 |
| K-Means | 35.0 | 0.4450 | 0.4484 | 0.6172 |
| flat GMM(BIC) | 10.0 | 0.4319 | 0.4319 | 0.5623 |
| flat GMM(`S_total`) | 35.0 | 0.4224 | 0.4528 | 0.6253 |
| **OURS `induce_rate`** | 58.3 | 0.3538 | **0.4259** | 0.6083 |
| `induce_nll` | 64.0 | 0.3440 | 0.4263 | 0.6083 |

**显著性(配对,3 个种子)**

| vs | WOS 原始差/p | WOS 匹配后/p | RCV1 原始差/p | RCV1 匹配后/p |
|---|---|---|---|---|
| Ward | −0.0289/0.17 | −0.0063/0.43 | −0.0917/0.002 | −0.0196/0.23 |
| flat GMM(真 K) | −0.0485/0.046 | −0.0260/0.18 | −0.0992/0.024 | −0.0271/0.041 |
| flat GMM(`S_total`) | −0.0550/0.007 | −0.0308/0.16 | −0.0685/0.010 | −0.0269/0.062 |
| K-Means | −0.0734/0.007 | −0.0255/0.024 | −0.0912/0.002 | −0.0225/0.096 |

恢复:WOS **+0.0226**,RCV1 **+0.0721**。

**替代解释**
- 叶数匹配用到了**真值数量**,是诊断不是可部署方法。
- 合并按样本均值余弦相似度、不看层次,可能扭曲层次结构,不能用它推断层次质量。
- 3 个种子,不显著不等于相等。
- `flat_select_bic` 的 0.1986 是退化结果(6.3 叶),不是因为分得差。

**结论**:原始准确率上我们输(WOS 第 5/7,RCV1 第 6/7)。差距的大部分是叶数造成的(RCV1 恢复 +0.072,对 Ward 和 BIC 已不显著;WOS 恢复 +0.023,对 Ward 已不显著),**但不是全部** —— 剩下 −0.02 ~ −0.03 是真实的。NMI 上与最好的方法基本并列(差 0.012–0.017)。

---

## Round 22 — 第三个真实层级数据集:BlurbGenreCollection-EN(`exp13_bgc.py`)

**命令**
```bash
.venv/bin/python research/paper2/exp13_bgc.py --seeds 0 1 2
```

**数据**:`github.com/wanxueyao/BlurbGenreCollection-Dataset`(Universität Hamburg 的
BlurbGenreCollection-EN 重新格式化版)。43,646 篇图书文案,5 个粗类 × 29 个叶,
每组叶数 **8/8/8/3/2**(极不均衡,而 WOS 是 5×7+3、RCV1 是 8×4 的均衡结构)。
加载与三个限制见 `common/bgc.py` 与 `research/DATASETS.md`。

**设置**:与 round 19/20 完全一致(`dim=32, eps=0.5, max_depth=2, reg_rel=0.02,
k_grid=[2,3,4,5,7,10,14,20,28,35]`),`max_children=8`。

**动机**:WOS 与 RCV1 在 `par_ari_matched` 上结论相反(WOS 我们 0.497 赢,RCV1 我们 0.163 输给
Ward 0.399)。第三个数据集不是为多一个数字,而是为判断哪个是普遍现象。

**结果(3 个种子)**

| 方法 | `leaf_ari` | `leaf_acc` | `par_ari_matched` | `parent_recovery` | 叶数 |
|---|---|---|---|---|---|
| **OURS `induce_rate`** | 0.1233 | 0.3288 | **0.2036** | 0.4828 | 18 |
| `ward_oracle`(给了真 K) | 0.1870 | 0.3439 | 0.1832 | **0.5402** | 29 |
| K-Means | **0.1978** | **0.3606** | −0.0006 | 0.3563 | 25 |
| flat GMM(`S_total`) | 0.1785 | 0.3268 | 0.0224 | 0.2989 | 25.3 |
| flat GMM(BIC) | 0.1763 | 0.3157 | 0.0924 | 0.3563 | 14 |
| flat GMM(**给了真 K**) | 0.1668 | 0.3086 | 0.0143 | 0.2414 | 29 |
| 消融 `induce_nll` | 0.1270 | 0.2275 | 0.1706 | 0.4828 | 64 |

**显著性(配对,3 个种子)**

| 指标 | 排名 | vs Ward | vs flat(真 K) | vs K-Means |
|---|---|---|---|---|
| `par_ari_matched` | **1/7** | +0.0204, p=0.45 | **+0.1893, p=0.003** | **+0.2042, p=0.007** |
| `parent_recovery` | 3/7 | −0.0575, p=0.30 | **+0.2414, p=0.045** | +0.1264, p=0.053 |
| `leaf_acc` | 3/7 | −0.0151, p=0.21 | +0.0202, p=0.17 | −0.0318, p=0.40 |
| `leaf_ari` | **7/7** | −0.0638, **p=0.042** | −0.0436, p=0.070 | −0.0746, **p=0.035** |

**三个数据集横向对比**

| 指标 | WOS(7×33) | RCV1(4×32) | BGC(5×29,不均衡) |
|---|---|---|---|
| `parent_recovery` | 并列第 2(0.737;Ward 0.758) | **并列第 1**(0.635) | 并列第 2(0.483;Ward 0.540) |
| `par_ari_matched` | 并列第 2(0.497;BIC 0.499) | 并列第 2(0.163;Ward 0.399) | **第 1**(0.204) |
| `leaf_acc` | 第 5(0.560) | 第 6(0.354) | 第 3(0.329) |
| `leaf_ari` | 第 4(0.448) | 第 6(0.265) | **第 7**(0.123) |

**结论**:**两个粗层指标上我们在三个数据集都是前二**(`parent_recovery` 2/1/2,`par_ari_matched`
2/2/1),**两个叶层指标上稳定落后**(`leaf_ari` 4/6/7,`leaf_acc` 5/6/3)。Ward 在 WOS 和 BGC 的
`parent_recovery` 上略高,但 BGC 上 p=0.30 不显著;RCV1 上 Ward 的 `par_ari_matched` 明显更高
(0.399 vs 0.163)。叶层落后的原因是**分裂方向相反**:WOS/RCV1 过分裂(46.7/58.3 叶 vs 真值 33/32),
BGC **欠分裂**(18 叶 vs 真值 29)—— 两种误差落在同一指标上,说明问题在**叶数选择**而不在
**划分质量**,与 round 21 的叶数匹配诊断一致。

**替代解释**
- BGC 是唯一欠分裂的数据集。可能是它的叶类在 TF-IDF+SVD 空间里更可分(`leaf_acc` 第 3 支持
  这一点),递归在 18 叶处就找到局部最优而不再继续。这需要单独的实验验证,本轮没有做。
- 3 个种子;`parent_recovery` 对 Ward 的差距 p=0.30,不显著。
- 叶数匹配用到真值数量,是诊断不是可部署方法。
- `max_leaves_per_group=8` 的子采样让树比原始(45 叶、极不均衡)更均衡。
- `hierarchy.json` 不完整(126 条 vs 实际更多),层级从数据自行推导。
