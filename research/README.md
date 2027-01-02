# Research programme: continuous stacked entropy and hierarchical configurations

Two independent paper lines built on top of the MCR² reproduction in this repository.
They share concepts and tools (`research/common/`) but have separate research questions,
model designs and contributions, and their experiments are logged separately.

| line | question | log |
|---|---|---|
| **paper 1** | given (or estimated) configurations, do configuration probabilities **plus the within-configuration coding rate** give a state representation that is better than probabilities alone? | [`paper1/LOG.md`](paper1/LOG.md) |
| **paper 2** | when the configuration partition *and* hierarchy are unknown, can probability models + coding rate + recursion **learn a meaningful configuration tree**? | [`paper2/LOG.md`](paper2/LOG.md) |

## Shared definitions (single source of truth: `research/common/rate.py`)

Two reference implementations define the quantities that are glued together, and the two
conventions are **never mixed silently**:

1. **MCR² coding rate** (this repository, `loss.py`). For features `Z ∈ R^{m×p}`,
   `R(Z, ε) = ½ logdet(I_p + γ₁ p/(m ε) · ZZᵀ)`, in nats, with `ε` = the paper's `ε²`
   (default 0.5) and `γ₁ = 1`. The repository always uses the **uncentered** form with
   L2-normalized rows. `research/common/rate.py::coding_rate` exposes `centered` and
   `normalize` flags; **every centered variant is a different model version** and is
   labelled `..._centered` everywhere.
   The MCR² compression term is `R_c = Σ_j p_j R(Z_j)` with `p_j = m_j/m`, i.e. the
   mixture-average of the per-configuration rates, and the objective maximises the
   **rate reduction** `dR = R(Z) − Σ_j p_j R(Z_j)`.

2. **Zentropy / stacked entropy** (`yongxi-chen/ZENN`, cloned to `external/ZENN`,
   `Fe3Pt/CZ_1D_Fe3pt.py` and `Image_Classification/CIFAR10/ViT-B:32/CZnew4_LT_image_ddp.py`).
   The total entropy of a system grouped into configurations `k` with probability `p_k`
   and intrinsic entropy `S_k` is `S_z = k_b H(p) + Σ_k p_k S_k`, and the model output is
   the free energy `F = U − T S_z` with `U = Σ_k p_k E_k`.

**Continuous extension used here.** The discrete internal entropy is replaced by the
coding rate of the continuous features of a configuration, `S_k → R(Z_k, ε)`, giving the
*continuous zentropy*

```
S_z(p, Z) = k_b H(p) + Σ_k p_k R(Z_k, ε)          (k_b = 1)
```

which is structurally the MCR² compression term, so that
`R(Z) = S_z − k_b H(p) + dR` when the `p_j` are the hard configuration counts: maximising
the rate reduction is maximising the *between-configuration* part of the continuous
zentropy. The three objects (expansion `R(Z)`, path entropy `H(p)`, residual
`Σ p_k R_k`) are kept separate so that ablations can switch them off independently.

**Hierarchical (recursive) zentropy.** For a tree `T` whose leaves carry feature sets,

```
S(v) = H(p_children(v)) + Σ_c p_c(v) S(c),      S(leaf) = R(Z_leaf, ε)
```

`S(root)` is the description length of the data under the tree: path entropy at every
internal node plus residual coding rate inside the leaves. Over-splitting inflates the
path-entropy terms, under-splitting inflates the leaf rates, so minimising `S(root)` is a
principled tree-selection criterion. Implemented in `common/hierarchy.py`.

## Code and environment

* `research/common/rate.py` — coding rate, rate reduction, entropy, zentropy, tree zentropy.
* `research/common/hierarchy.py` — tree utilities, `S(root)` decomposition, leaf/parent labels.
* `research/common/data.py` — the two synthetic generators with known ground truth
  (`switching_system` for paper 1, `hierarchical_subspaces` for paper 2).
* `research/common/metrics.py` — clustering metrics with Hungarian label matching.
* `.venv` — CPU-only Python 3.11 with numpy/scipy/scikit-learn/matplotlib/pandas and
  torch 2.2.2 (torch is needed only for the MCR² reproduction, not for these rounds).
* `external/ZENN` — shallow clone of the ZENN reference implementation (git-ignored).

## Protocol

Each round is recorded in the paper's `LOG.md` with: the research question, the data and
baselines, what changed, the model versions compared, the metrics, the run configuration
(command, seeds, result paths), what actually happened (including failures), an initial
interpretation with alternative explanations, and the next action. Every round writes to a
**fresh** result directory and never overwrites earlier results. Diagnostics that use the
true configuration labels are marked **oracle** and reported separately from the
unsupervised results. All numbers in these rounds are **exploratory**: the test conditions
were inspected to choose the next round, so they are not final claims.

## Current status

| round | line | question | outcome |
|---|---|---|---|
| 1 | paper 1 | does the within-configuration rate separate states that configuration probabilities cannot? | yes, on a synthetic regime-switching system; +0.35 pairwise accuracy over `p` alone |
| 2 | paper 1 | hard-condition sweep (noise, intrinsic-dimension gap, segment length, #modes) | effect is robust but shrinks with noise and with too many estimated modes |
| 3 | paper 1 | is it the *rate*, or just *a second-moment estimator*? | the rate is the best **compact** functional of the configuration spectrum (5 features: 0.966 vs trace 0.838, neff 0.928, logdet 0.960) but is dominated in raw accuracy by the full spectrum (0.997 at 30 features); the orientation negative control confirms it is not a generic feature |
| 5 | paper 1 | **real data**: MotionSense, 11024 windows of a 3-axis accelerometer, 6 activities, subject-independent split, 3 seeds, `n_modes` in {4,8,16,32} | **the configuration model is the representation; the rate is redundant once dimension is matched.** `p` reaches 0.928 at 32 configurations vs 0.613 for the full covariance (+0.31). Adding the rate gains +0.070/+0.031/+0.023/+0.005 as `n_modes` grows, and at **matched 32 features** `p` alone (0.928) beats `p`+rate (0.900), paired p = 0.041. `R` alone is strong (0.830) but the total stacked entropy is not (0.653) — the decomposition matters. `R_centered` < `R` here, the reverse of the synthetic rounds |
| 4 | paper 1 | the same statistics on a *learned* feature space (raw / untrained 6→32 / MCR²-trained) | **the rate representation is a property of the raw space.** It carries the raw space (`R_centered` 0.904, `p_plus_R_centered` 0.897, `zentropy_centered` 0.998) and collapses on the trained space (`R_centered` 0.605, `p_plus_R_centered` 0.590) while the encoder's own moments reach 1.000; `p` is at chance in all three spaces. MCR² training compresses the within-class rate differences the descriptor reads, so the rate was standing in for a representation that had not been learned yet |
| 1 | paper 2 | does `S(root)` select the right tree over a candidate family? | recovers the leaf count, not the coarse structure; ties with BIC and with flat GMM |
| 2 | paper 2 | hard-condition sweep (noise, dim, overlap, n) | wins clearly when children are *nested* in their parent (overlap 0.5); ties when they are not; fails at high noise / high overlap |
| 3 | paper 2 | model-level ablation: same recursion, different leaf functional | **the coding rate is load-bearing in the model, not just the metric**: entropy-only never splits (1 leaf), and the same recursion with an unregularised Gaussian log-volume over-splits to 14-16 leaves (leaf ARI 0.24-0.63) against the rate's 0.58-0.94; the rate-induced tree beats both flat baselines on leaves without being told the number of leaves, but loses on the coarse level |
| 4 | paper 2 | task-adapted MCR² baseline: does learning the features help the tree? | **no, and for a mechanistic reason**: every feature-learning variant is worse than doing nothing (leaf ARI 0.96 → 0.40 at overlap 0, 0.92 → 0.29 at overlap 0.5), and the oracle-partition and low-lr controls show it is neither the alternation nor an instability. MCR²'s compression term drives the within-leaf rate — the quantity the recursion reads to decide where to stop splitting — toward zero, so the two objectives are in direct tension |
| 7 | paper 1 | **second signal modality**: CWRU bearing vibration, 56 recordings, 4 fault states, split by recording (not window), 5 seeds | **the MotionSense result replicates across modalities.** `p_plus_R_centered` beats `p` in **20 of 20** (window x eps x seed) cells (+0.062 to +0.065, paired t = 7.63, p = 3.4e-07, d = 1.71). Total stacked entropy (0.691-0.697) is again far worse than the decomposition (0.981-0.984), and `R_over_p` is the best single representation in every cell (0.988-0.990) |
| 22 | paper 2 | **third real taxonomy**: BlurbGenreCollection-EN, 43,646 book blurbs, 5 coarse x 29 leaves with a **very unbalanced** group structure (8/8/8/3/2), 3 seeds | **no metric wins on all three datasets.** `par_ari_matched` is **rank 1/7** (0.204; vs flat oracle-K +0.189 p = 0.003, vs K-Means +0.204 p = 0.007, tied with Ward 0.183 p = 0.45); `parent_recovery` **rank 3/7** (0.483, Ward wins 0.540 but p = 0.30 n.s.); `leaf_acc` rank 3/7 (0.329, better than WOS's 5th and RCV1's 6th); `leaf_ari` **rank 7/7** (0.123). This is the only dataset where the recursion **under**-splits (18 leaves vs 29 true), whereas WOS/RCV1 over-split (46.7/58.3 vs 33/32) |
| 21 | paper 2 | **clustering accuracy**, and the leaf-count confound: same setup as rounds 19/20, plus a label-free merge of every method's leaves down to the true leaf count | **on accuracy we lose; most of the gap is leaf count, not partition quality.** WOS: 0.560 raw (5th of 7) -> **0.583** matched (vs Ward -0.006, p = 0.43 n.s.); RCV1: 0.354 raw (6th of 7) -> **0.426** matched (vs Ward -0.020 p = 0.23, vs BIC -0.006 p = 0.59 n.s.). Recovery +0.023 / +0.072. NMI matched is within 0.012-0.017 of the best on both. The residual -0.02 to -0.03 is real |
| 6 | paper 1 | **accuracy as the primary outcome**: 4 window lengths x 5 subject-independent splits, MotionSense, eps fixed at 0.03 | **the representation beats configuration probabilities in 20 of 20 (window x split) cells** (paired t = 9.89, p = 6.3e-09, d = 2.21); +0.036 to +0.054 per window, 5/5 wins each. The gain lands where `p` alone fails: downstairs recall 0.090 -> 0.242, upstairs 0.454 -> 0.577, while sitting/standing stay at ceiling. Total stacked entropy (0.606-0.639) is *worse* than the decomposition, on all four windows |
| 20 | paper 2 | **second real taxonomy**: RCV1-v2, 4 coarse groups x 8 leaves, news text, 3 seeds | **the leaf loss replicates and worsens; the coarse win splits by metric.** Leaves: 0.265 vs 0.357 oracle-K GMM (p = 0.003), 0.356 K-Means (p < 0.001), 0.353 Ward (p < 0.001) — the recursion over-splits to 58 of a possible 64 leaves. `parent_recovery` 0.635, best of all (p = 0.004-0.007 vs flat). But `par_ari_matched` 0.163 **loses to Ward's 0.399**, whereas on WOS it won outright (0.497 vs 0.17-0.32). `induce_rate` vs `induce_nll` +0.007 (p = 0.36) |
| 19 | paper 2 | **real data**: WOS-11967, a verified 7-coarse/33-leaf document taxonomy, TF-IDF+SVD(32), stratified 70/30, 3 seeds | **the recursion learns the hierarchy, not the leaves.** Coarse: `parent_recovery` 0.737 vs 0.30-0.33 for every flat baseline (p = 0.006-0.012), `par_ari_matched` 0.497 vs 0.17-0.32. Leaves: 0.448 vs K-Means 0.478 (p = 0.010), `flat_select_S_total` 0.472 (p = 0.042), `ward_oracle` 0.428 (p = 0.21). **Round 15's leaf-functional claim does not replicate**: `induce_rate` 0.448 vs `induce_nll` 0.444 (p = 0.60), identical at `dim=64`. Published WOS numbers are supervised accuracy, not comparable |
| 18 | paper 2 | a taxonomy generator where coarse = location and leaves = orientation, sweeping `leaf_shift` | **the hierarchy helps only where leaves differ purely in orientation, and only as a tie.** `leaf_shift=0`: 0.861 vs 0.869 for the oracle-K flat model (p = 0.78); `leaf_shift=0.5`: 0.892 vs 0.854 (p = 0.21); from `leaf_shift>=1.0` the flat model wins (p <= 0.04), from `>=2.0` decisively (p <= 0.002). `induce_rate` == `induce_nll` throughout |
| 17 | paper 2 | the coding rate `eps` sweeps the same regularisation the round-11 MDL `lambda` did | **one parameter, three regimes.** 12.0 leaves / 0.361 at `eps<=1e-3` (over-splitting; the `eps->0` limit is 16 leaves / 0.2197), **3.8 leaves / 0.4215 at `eps=0.5`**, 1 leaf / 0.0000 at `eps>=5` (collapse). The coding rate's `I + .` term *is* the variance floor that `lambda*log(n)` was added to approximate, so the flat baseline's tie in rounds 15/16 is the same criterion at a different `eps`, not a separate mystery |
| 16 | paper 2 | matched-capacity control: extend the flat `K` grid to 20 | **the capacity asymmetry is not the explanation.** Given room to select up to 20 components, `flat_select_S_total` still stops at 3.33 leaves and scores 0.4087 — unchanged from round 15's 0.4097 with the `{2..10}` grid. It does not over-split, because `S_total` penalises extra leaves enough for a *flat* model; round 10's over-splitting came from the recursive greedy rule, where the path-entropy cost is paid incrementally per subtree. The margin stays at +0.011, non-significant at `overlap=0.0` |
| 15 | paper 2 | ten seeds, a `reg_covar` sweep, and leaf ARI stratified by induced leaf count | **the hierarchical claim is not supported; the leaf-functional claim is.** `induce_rate` vs `flat_select_S_total`: p = 0.406 (overlap 0) and 0.0135 (overlap 0.5) at 10 seeds, but the one significant cell does not survive the `reg_covar` sweep (p = 0.91 at 1e-2, where the two methods score 0.4213 vs 0.4216). Stratified, the whole margin lives in the 4–6-leaf bin; at 3 leaves the two methods return the **identical tree**. `induce_rate` vs `induce_nll`: 0.17–0.20 leaf ARI at every regularisation, p = 2.7e-9 / 2.3e-6 |
| 14 | paper 2 | the properly conditioned re-run on a **new** high-ceiling configuration (`d32-n010-r3`, ceiling 0.888, `reg_covar=1e-3` scale-relative, 5 seeds) | **splits the line's claim in two.** Established: the coding rate is load-bearing *within* the recursive family — `induce_rate` 0.4215/0.4244 vs `induce_nll` 0.2197/0.2194, Welch p = 0.00047/0.00028, on every configuration and conditioning tried. **Not** established: that the recursion beats a flat GMM whose `K` is selected by the same criterion — margin +0.014/+0.027, p = 0.195/0.058. Round 8's p = 0.0027 does not survive the conditioning fix. Coarse level goes both ways |
| 13 | paper 2 | is the 0.33 ceiling a conditioning artefact, and which configurations are identifiable? | **round 12 is retracted.** The ceiling on the held-out configuration is **0.706**, not 0.327 — `reg_covar=1e-6` on a 48-dim full covariance was the problem. Also: only a **full** covariance can represent these configurations (`tied`/`diag` collapse to 0.00–0.12 at every regularisation), and `reg_covar` must be **scale-relative** (`full/reg=0.1` gives 0.706 raw but 0.094 normalized). Ceilings by configuration: 0.98 (`d24-n002-r2`), 0.97 (`d24-n005-r3`), 0.89 (`d32-n010-r3`), 0.72 (`heldout-hard`). **Rounds 3, 6–11 all used `reg_covar=1e-6` and are suspect** |
| 12 | paper 2 | is the held-out configuration's leaf structure recoverable at all? | **no — the ceiling is ≈ 0.33.** A full-covariance GMM with the *true* `K=8` and 5 restarts reaches leaf ARI 0.324 ± 0.011, and the same GMM **initialised at the true leaf centres** reaches 0.327 ± 0.028. Four-dimensional subspaces in 48 dimensions at noise 0.15 are too entangled to separate. So rounds 9–11 measured the generator's difficulty, not the criterion: round 9's non-replication does **not** refute round 8, and leaf ARI ≈ 0.42 at 3–4 leaves is the coarse level being rewarded, not leaves being found |
| 11 | paper 2 | does an explicit MDL penalty stop the over-splitting? | **it regularises, and regularises all the way to the flat baseline.** `S(leaf) = R(Z_leaf) + λ·k·log(m_leaf)/m_leaf` shrinks the tree monotonically (40 → 26.5 → 3 leaves) and raises leaf ARI (0.302 → 0.366 → 0.420) as λ grows; `k='dim'` and `k='rank'` trace the same curve rescaled by ≈12. At λ ≥ 1 the recursion converges to the *same 3-leaf tree* as `flat_select_S_total` (0.420 vs 0.418-0.434), not the 8-leaf truth. Positive for the theory (the recursion needs a model-cost term), negative for the result (no hierarchy a flat GMM with the same criterion cannot also find) |
| 10 | paper 2 | removing the capacity confound: `max_depth` 2 → 3 on the held-out configuration | **the criterion over-splits.** Given room to grow it runs to 34–36 leaves (`induce_rate`) or 64 (`induce_nll`) against 8 true, leaf ARI falls 0.425 → 0.305, and the flat baseline is now significantly better (p < 1e-5). The mechanism is in `S_total`: the over-split tree scores **lower** (17.29 vs 17.85), so minimising `S(root)` *prefers* it — the recursion is not self-regularising. Rounds 3–9 looked reasonable only because `max_depth=2` capped the recursion near the truth |
| 9 | paper 2 | **independent confirmation** on a held-out generator configuration (`coarse=(3,3,2)`→8 leaves, `equal_rank=4`, `dim=48`, `noise=0.15`, `n=3000`, `overlap∈{0,0.4}`, 5 seeds) | **the round-8 headline does not replicate**: `induce_rate` 0.425 vs `flat_select_S_total` 0.422 (Welch p = 0.58) and 0.421 vs 0.415 (p = 0.25) — ties. What replicates: the model-level ablation (`induce_nll` 0.18-0.22, p < 1e-5), the degenerate entropy-only recursion, and the flat baseline's coarse-level advantage which survives **size-matching** (0.927/0.978 vs 0.738/0.635). No method recovers the 8-leaf truth (all induce 3-4 leaves) — the comparison is capacity-limited |
| 8 | paper 2 | 10-seed confirmation of the matched-norm condition | **holds**: `induce_rate` 0.531 ± 0.043 / 0.526 ± 0.040 against `flat_select_S_total` 0.470 ± 0.035 / 0.461 ± 0.035 (Welch p = 0.0027 and 0.0011), and against `induce_nll` 0.197 / 0.223 (p < 1e-5). The coarse level still favours the over-splitting methods and that metric is not size-matched, so the claim is leaf-level only |
| 7 | paper 2 | **the decisive test**: matched-norm leaves (`equal_rank=3`) | **the ranking flips.** With varying ranks the flat `S_total`-selected baseline wins at overlap 0 (0.679 vs 0.636); with matched norms `induce_rate` wins at *both* overlaps (0.541 vs 0.476; 0.496 vs 0.445). The flat baseline was exploiting a scale cue, not finding configurations better. When configurations differ only in orientation — the regime the MCR² convention is built for — the coding-rate recursion is the better leaf finder, and the model-level ablation gets stronger (`induce_nll` 0.19-0.20). Margins are 1.3-1.5 seed-σ at 3 seeds, so suggestive, not established |
| 6 | paper 2 | re-run of round 3 on consistently normalized features | **corrects round 3**: the model-level ablation survives (`induce_rate` 0.636 vs `induce_nll` 0.398 at overlap 0; 0.553 vs 0.445 at overlap 0.5; `induce_zero` still degenerate), but "beats both flat baselines in every regime" does **not** — at overlap 0 `flat_select_S_total` now wins (0.679 vs 0.636) and at overlap 0.5 the margin is 0.018 against seed stds of 0.05-0.06, i.e. a tie. All methods drop 0.2-0.3 ARI: the generator's varying leaf norms were doing much of the work |
| 5 | paper 2 | dose-response: is the MCR² / recursive-zentropy tension real? | **partly — and round 4's story was too strong.** Compression is confirmed as a mechanism (corr between within-leaf rate and leaf ARI = 0.98–0.995 whenever the objective contains `Σ p_j R(Z_j)`; `compress_only` collapses the features to effective rank ≈ 1.1 and the tree to one leaf), but `expand_only` degrades the tree just as much with *no* compression and a rising effective rank (corr 0.045), so there are two independent causes. The **hierarchical** objective is the worst option (leaf ARI 0.000). Also corrects a normalization confound in round 4: the raw baseline was unnormalized, the encoder output normalized |

## How the results are written up (standing guidance)

The goal is **not** to beat every baseline. A method that is *close* on the main metric and
*distinctive* on some other axis, with a story that follows from the data, is a good paper.
Concretely:

* **Baselines.** If a baseline's number exists in the original paper, cite it there. If it
  does not, report our own reproduction as-is — do not tune a baseline until it looks good,
  and do not tune ours until it wins. A non-significant margin is reported as a non-significant
  margin.
* **Present, do not prove.** The write-up leads with the finding, lets the numbers carry it,
  and states the boundaries before a reviewer has to. No "this demonstrates that" padding; the
  tables do that work.
* **Negative results are results.** Over-splitting, the non-replication, the retraction of
  round 12 and the conditioning artefact are all in the logs and all belong in the paper.
  A finding about *when* a criterion fails is worth as much as one about when it works.
* **Concrete over abstract.** Every claim in a write-up should be traceable to a number in a
  committed CSV, with the command that produced it.
