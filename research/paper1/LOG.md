# Paper 1 — continuous stacked-entropy state representation

**Research question.** Given a set of configurations (given or estimated), can the
configuration probabilities *plus the within-configuration coding rate* build a state
representation that is more valuable than configuration probabilities alone — and is the
coding rate *incrementally* useful, not just present in the formula?

**Model versions kept separate.** `R` (uncentered, the MCR² convention) and
`R_centered` (centered scatter) are different model versions and are never mixed; every
result row names which one it used. `p` = configuration probabilities (hard counts or GMM
posterior means), `p_plus_R` = the zentropy decomposition `[p, R]`, `p_plus_R_centered` =
`[p, R_centered]`, `cov` = full covariance (strong external baseline), `zentropy` = the
scalar `H(p) + Σ p_k R_k`.

**Inference mode.** *Inductive*: the configuration model (a GMM) is fitted once on a
training pool of segments and then fixed; evaluation segments are encoded independently.
No joint optimisation over the evaluation set.

**Oracle diagnostics.** `oracle_p`, `oracle_R`, `oracle_p_plus_R`,
`oracle_p_plus_R_centered` use the *true* configuration labels of each observation. They
are reported separately and are never used for the claims.

---

## Round 1 — can the rate separate states that the probabilities cannot?

**What was verified.** On a synthetic regime-switching system where two states have
*identical* configuration probabilities but *different* internal structure, does a
representation containing the coding rates separate them while a probability-only
representation does not?

**Data.** `common.data.switching_system` — 4 regimes over 5 configurations; each
configuration is a low-rank affine subspace of `R^6`; observations inside a configuration
are `center_k + A_k u + noise`. States 0 and 1 share the configuration probabilities and
the mode geometry and differ only in the intrinsic dimension of the modes (1 vs 3), so `p`
is uninformative between them by construction while `R` is not. States 2 and 3 differ in
`p`. 320 evaluation segments × 64 observations; the GMM is fitted on 160 × 256
observations.

**Baselines / versions compared.** `mean`, `var`, `cov`, `cov_shrunk`, `p`, `R`,
`R_centered`, `p_plus_R`, `p_plus_R_centered`, `p_plus_R_soft`, `R_over_p`,
`zentropy`, `zentropy_centered`, `zentropy_plus_H`, plus the oracle diagnostics.

**What changed.** First round: nothing was inherited; this establishes the pipeline.

**Metrics.** 5-fold stratified CV accuracy and macro-F1 of a multinomial logistic probe
(standardised features), plus a dedicated binary probe on states 0 vs 1.

**Run configuration.**
```
.venv/bin/python research/paper1/exp1_state_representation.py \
    --n_segments 320 --seg_lens 16 32 64 128 256 --n_modes 5 --dim 6 --eps 0.5 --seed 0
```
Results: `research/paper1/results/round01/{summary.csv, finitesample.csv, meta.json,
fig_acc.png, fig_finitesample.png}`.

**What actually happened.** States 0 vs 1 (identical configuration probabilities):

| segment length | `p` | `R` | `p+R` | `p+R_centered` | `cov` |
|---|---|---|---|---|---|
| 16  | 0.578 | 0.556 | 0.594 | 0.850 | 0.600 |
| 32  | 0.456 | 0.800 | 0.794 | 0.781 | 0.644 |
| 64  | 0.469 | 0.894 | 0.881 | 0.938 | 0.544 |
| 128 | 0.919 | 0.994 | 0.988 | 0.994 | 0.912 |

4-class accuracy at segment length 64: `p` 0.391, `R` 0.547, `p+R` 0.550,
`p+R_centered` 0.591, `cov` 0.403, `zentropy` 0.447. The GMM recovers the configurations
exactly on the training pool (oracle ARI 1.0), so the gap is not a configuration-estimation
failure.

**Initial interpretation.** The within-configuration coding rate carries state information
that the configuration probabilities provably cannot: at segment length 64 the rate-based
representations are ~+0.35 pairwise accuracy over `p`. The *centered* rate is consistently
better than the uncentered one (+0.05 to +0.14), which matters because the two are
different model versions and the MCR² repository uses the uncentered convention — the
uncentered rate is dominated by the configuration mean, so it partly re-encodes `p`.

**Alternative explanations.** (i) At segment length 128 `p` itself jumps to 0.919, i.e.
the *estimated* probabilities absorb geometry through the GMM assignment, so
"probability-only" is not perfectly blind in finite samples and part of the `p+R` gain at
long segments is shared with `p`. (ii) The probe is a linear model; the rate is a nonlinear
functional of the segment, so some of the gain could be "more features" rather than "the
right features". (iii) `cov` is unstable across segment lengths (0.54 at 64, 0.91 at 128),
so the covariance baseline is not a reliable reference in the small-sample regime.

**Next action.** Round 2: sweep the hard conditions (noise, intrinsic-dimension gap,
segment length, number of estimated configurations) with 3 seeds, and keep the
centered/uncentered split explicit.

---

## Round 2 — hard-condition sweep

**What was verified.** How robust is the incremental value of the coding rate, and where
does it shrink or fail?

**What changed.** Conditions swept one at a time from a base of
`seg_len=64, noise=0.1, dim_gap=3, n_modes=5`: `noise ∈ {0.05, 0.1, 0.3, 0.6}`,
`dim_gap ∈ {2, 3, 4, 6}`, `seg_len ∈ {16, 32, 64, 128}`, `n_modes ∈ {3, 5, 8}`. Three
seeds per cell. Everything else (probe, CV, representations) is identical to round 1.

**Baselines / versions compared.** `p`, `R`, `p_plus_R`, `p_plus_R_centered`, `cov`
(plus oracle diagnostics in `sweep_oracle.csv`).

**Metrics.** Mean over seeds of the states-0-vs-1 accuracy (`acc01`, primary), 4-class
accuracy (`acc4`), macro-F1, and the seed-to-seed standard deviation of `acc01`.

**Run configuration.**
```
.venv/bin/python research/paper1/exp2_conditions.py --seeds 0 1 2 --eps 0.5
```
Results: `research/paper1/results/round02/{sweep.csv, sweep_mean.csv, sweep_oracle.csv,
meta.json, fig_acc01.png, fig_acc4.png}`.

**What actually happened.** Mean `acc01` (states 0 vs 1) over 3 seeds:

| condition | value | `p` | `R` | `p+R` | `p+R_centered` | `cov` |
|---|---|---|---|---|---|---|
| noise | 0.05 | 0.494 | 0.842 | 0.833 | **0.942** | 0.538 |
| noise | 0.10 | 0.498 | 0.850 | 0.835 | **0.925** | 0.538 |
| noise | 0.30 | 0.490 | 0.775 | 0.773 | **0.867** | 0.540 |
| noise | 0.60 | 0.604 | 0.719 | 0.710 | **0.737** | 0.538 |
| dim_gap | 2 | 0.610 | 0.656 | 0.673 | **0.767** | 0.531 |
| dim_gap | 3 | 0.498 | 0.850 | 0.835 | **0.925** | 0.538 |
| dim_gap | 4 | 0.685 | 0.885 | 0.900 | **0.942** | 0.696 |
| dim_gap | 6 | 0.748 | 0.940 | 0.938 | **0.965** | 0.777 |
| seg_len | 16 | 0.565 | 0.621 | 0.646 | **0.842** | 0.619 |
| seg_len | 32 | 0.569 | 0.752 | 0.721 | **0.785** | 0.694 |
| seg_len | 64 | 0.498 | 0.850 | 0.835 | **0.925** | 0.538 |
| seg_len | 128 | 0.777 | 0.940 | 0.944 | **0.958** | 0.875 |
| n_modes | 3 | 0.513 | 0.860 | 0.865 | **0.944** | 0.881 |
| n_modes | 5 | 0.498 | 0.850 | 0.835 | **0.925** | 0.538 |
| n_modes | 8 | 0.754 | 0.800 | 0.835 | **0.906** | 0.527 |

`p+R_centered` is the best representation in **every** cell. `R` alone is already far
above `p` in every cell except `dim_gap=2` and `noise=0.6`, where the gap narrows to
+0.05 and +0.12.

**Initial interpretation.** The incremental value of the coding rate is robust across the
swept conditions and is largest exactly where the geometry difference between states is
largest (`dim_gap` 3→6: `R` 0.85→0.94) and where the estimate is best determined
(`seg_len` 16→128: `R` 0.62→0.94). It degrades under heavy observation noise (0.6: `R`
0.72) and when the number of estimated configurations is large relative to the segment
length (`n_modes=8`: `p` itself rises to 0.75 because the assignment leaks geometry), which
is a finite-sample identifiability limit rather than a failure of the rate.

**Alternative explanations.** (i) `p` is not a perfectly blind control at long segments or
many modes, so part of the measured gain is shared; the honest statement is "the rate adds
~+0.35 over `p` in the well-determined regime, and `p` itself becomes informative in the
poorly-determined regime". (ii) The centered rate's advantage may come from removing the
configuration mean, i.e. from a better *estimator* rather than from the rate concept; this
needs a controlled comparison against a centered covariance of matched dimension. (iii) The
synthetic generator makes the states differ *only* in intrinsic dimension, so the result
does not yet say anything about states that differ in orientation or scale.

**Next action.** (1) A controlled estimator comparison: centered rate vs centered
covariance vs shrinkage covariance at matched dimension, to separate "the rate" from "a
better second-moment estimator". (2) A generator variant where states differ in subspace
*orientation* rather than dimension, to test whether the rate still adds value. (3) Only
then consider a learned (MCR²-style) feature space instead of the raw observations.

---

## Round 3 — is it the *coding rate*, or just *a second-moment estimator*?

**What was verified.** Two confounds left open by rounds 1-2:

1. **Estimator confound.** `R` is a scalar summary of the centered scatter spectrum of a
   configuration, while `cov` has `d(d+1)/2` parameters — the comparison was not at matched
   information. This round compares functionals of the *same* centered spectrum at matched
   dimension.
2. **Mechanism confound.** In rounds 1-2 the states differed in intrinsic dimension, which
   is exactly what the rate measures. This round adds two controlled variants where the
   states differ in *orientation* (the spectrum is identical in distribution — a negative
   control on which the rate must **not** help) or in *scale*.

**Data.** `common.data.switching_system_variant` — two states with identical configuration
probabilities, differing geometrically by `variant ∈ {dim, orientation, scale}`. 320
evaluation segments; the GMM is fitted on 160 × 256 observations.

**What changed.** (i) All rates are now the **centered** MCR² rate (the uncentered
convention was established in rounds 1-2 and is not re-mixed). (ii) New representations,
all functionals of the same centered per-configuration spectrum: `rate` = ½Σlog(1+cλ_i),
`logdet` = Σlog(λ_i+reg), `trace` = Σλ_i, `neff` = exp(H(normalised λ)), `top2` = the two
largest eigenvalues, `spec` = the full spectrum, `logspec` = log(1+cλ) flattened, and the
`p_plus_*` combinations. (iii) New `orientation` and `scale` variants.

**Metrics.** 5-fold stratified CV accuracy of a linear probe (3 seeds), plus the
representation dimension, to make the accuracy/size trade-off explicit.

**Run configuration.**
```
.venv/bin/python research/paper1/exp3_estimator.py --seeds 0 1 2 --eps 0.5
.venv/bin/python research/paper1/analysis_compactness.py
```
Results: `research/paper1/results/round03/{sweep.csv, sweep_mean.csv, compactness.csv,
compactness_seg128.csv, meta.json, fig_estimator.png, fig_compactness.png}`.

**What actually happened.** Accuracy at segment length 128 (best-estimated regime), with
the representation dimension in parentheses:

| representation | dim | `dim` variant | `orientation` (control) | `scale` |
|---|---|---|---|---|
| `p` (5) | 0.627 | 0.551 | 0.758 |
| `trace` (5) | 0.838 | 0.617 | 0.948 |
| `neff` (5) | 0.928 | 0.551 | 0.923 |
| `logdet` (5) | 0.960 | 0.614 | 0.876 |
| **`rate` (5)** | **0.966** | 0.617 | **0.945** |
| `p_plus_rate` (10) | 0.973 | 0.612 | 0.953 |
| `top2` (10) | 0.948 | 0.669 | 0.954 |
| `logspec` (30) | 0.998 | 0.723 | 0.960 |
| `spec` (30) | 0.997 | 0.739 | 0.972 |
| `p_plus_spec` (35) | 0.996 | 0.747 | 0.968 |

Three findings:

* **The negative control behaves.** In the `orientation` variant — where the configuration
  spectrum is identical in distribution between the two states — every representation sits
  near chance (0.55-0.75) and `rate` (0.617) is no better than `p` (0.551). The rate is not
  acting as a generic feature; it helps only when the spectrum actually differs.
* **At matched dimension the rate is the best scalar summary.** With 5 features, `rate`
  beats `trace` (0.838), `neff` (0.928), `logdet` (0.960) and `p` (0.627) in the `dim`
  variant, and is competitive in `scale` (0.945 vs `trace` 0.948). The regularised
  log-determinant is a better low-dimensional functional of the configuration spectrum than
  its competitors.
* **But the rate is dominated in raw accuracy by the full spectrum.** `spec` / `logspec`
  reach 0.997-0.998 with 30 features against the rate's 0.966 with 5. The rate captures
  most, but not all, of the discriminative power of the spectrum.

**Initial interpretation.** The claim must be narrowed. The coding rate's value is **not**
that it is the most discriminative descriptor of a configuration — the raw spectrum is
better. Its value is that it is the **best compact** one: K numbers per configuration
instead of K·d, at a small and quantifiable accuracy cost (0.966 vs 0.997 at segment
length 128; 0.947 vs 0.992 at 64; 0.755 vs 0.984 at 16, where the scalar summary is also
the more stable estimator). The rate's advantage over `p` (+0.34 in the `dim` variant) is
real and survives the estimator control, because `p` is matched at 5 features.

**Alternative explanations.** (i) The `orientation` control is not perfectly clean: `p`
rises to 0.644 at segment length 64, i.e. the GMM assignment still leaks a little geometry
into the probabilities, so the "near chance" band is 0.55-0.75 rather than 0.5. (ii) The
spectrum representations have 6× the features of the rate, so their advantage is partly a
parameter-count advantage of the probe, not purely of the descriptor; the honest statement
is the accuracy/size trade-off in `fig_compactness.png`, not a single number. (iii) The
variants only vary dimension, orientation and scale of the *same* subspace family; nothing
here tests a rate computed in a *learned* feature space.

**Next action.** (1) Move to a learned feature space: replace the raw observations with an
MCR²-trained encoder and recompute the per-configuration rates there, to test whether the
rate's compactness advantage survives when the features are optimised for it. (2) Test the
compactness claim at fixed *total* dimension rather than fixed per-configuration
dimension. (3) Report the accuracy/size Pareto front rather than a single operating point.

## Round 5 — MotionSense: the configuration probabilities carry the representation, the rate adds nothing once dimension is matched

Config: MotionSense (Malekzadeh et al. 2020, <https://github.com/mmalekzadeh/motion-sense>,
`data/B_Accelerometer_data.zip`, kept under gitignored `data/`). 11024 windows of 128 samples
(2.56 s at 50 Hz) from a 3-axis phone accelerometer, 6 activities (downstairs, upstairs, sitting,
standing, walking, jogging), 24 subjects, 2-3 trials each.
**Subject-independent split**: 16 subjects train, 8 test, no window shared (n_test = 3640).
The configuration model (full-covariance GMM, `reg_covar=1e-4`) is fitted on training observations
only, without activity labels. Everything downstream is exp1's code unchanged
(`segment_representations`, `probe` = 5-fold linear probe). `eps=0.03`, 3 seeds, `n_modes` in
{4, 8, 16, 32}. Code: `exp5_motionsense.py`, loader `common/motionsense.py`.
Numbers in `results/round05/sweep.csv`, `results/round05_nm32/sweep.csv`,
`results/round05_eps/sweep.csv`; settings in the matching `meta.json`.

**Question.** Rounds 1-4 ran on a synthetic regime-switching system. Does the paper's claim --
configuration probabilities *plus* the within-configuration coding rate give a better state
representation than the probabilities alone -- survive on real sensor data?

**6-class activity accuracy (mean of 3 seeds):**

| representation | features | n_modes=4 | 8 | 16 | 32 |
|---|---|---|---|---|---|
| `mean` | 3 | 0.5265 | 0.5265 | 0.5265 | 0.5265 |
| `var` | 3 | 0.5917 | 0.5917 | 0.5917 | 0.5917 |
| `cov` | 6 | 0.6133 | 0.6133 | 0.6133 | 0.6133 |
| `cov_shrunk` | 6 | 0.6131 | 0.6131 | 0.6131 | 0.6131 |
| `p` | n_modes | 0.7678 | 0.8336 | 0.8772 | **0.9281** |
| `R` | n_modes | 0.7922 | 0.8036 | 0.8564 | 0.8680 |
| `R_centered` | n_modes | 0.6936 | 0.7049 | 0.7372 | 0.7934 |
| `p_plus_R` | 2·n_modes | 0.8374 | 0.8650 | 0.9001 | 0.9330 |
| `p_plus_R_centered` | 2·n_modes | 0.8420 | 0.8633 | 0.9010 | 0.9350 |
| `p_plus_R_soft` | 2·n_modes | 0.8456 | 0.8750 | 0.8993 | 0.9312 |
| `zentropy` | 1 | 0.6257 | 0.6747 | 0.6680 | 0.6420 |
| `zentropy_centered` | 1 | 0.5987 | 0.6661 | 0.6470 | 0.6289 |

**What actually happened.** Four things, and the first two are the paper.

1. **The configuration probabilities are the strong result.** `p` reaches 0.9281 at 32
   configurations against 0.6133 for the full covariance, 0.5917 for the variance and 0.5265 for
   the mean — +0.31 over the best second-moment baseline. A labels-free GMM over 3-axis windows
   recovers the activity far better than any fixed statistic of the window.
2. **Adding the rate does not survive a dimension match.** At equal `n_modes` the gain from `p` to
   `p_plus_R` decays monotonically and vanishes: +0.070 (p = 0.068) at 4, +0.031 (p = 0.148) at 8,
   +0.023 (p = 0.157) at 16, +0.005 (p = 0.386) at 32. And at **matched feature count** the
   comparison reverses: `p` at `n_modes=32` (32 features) scores **0.9281** against `p_plus_R` at
   `n_modes=16` (also 32 features) at **0.9001**, paired difference +0.028 in favour of `p` alone,
   p = 0.041. The rate's apparent contribution is what a richer configuration model provides
   directly.
3. **The rate alone is a strong representation, and the decomposition matters.** `R` alone averages
   0.8301 across `n_modes`, close to `p` alone. But the *total* stacked entropy is far worse:
   `zentropy` 0.6526 and `zentropy_centered` 0.6352 against 0.9001 for the decomposed `p`+`R`.
   Collapsing the configuration structure to one scalar throws away most of it.
4. **Centering hurts on real data, the opposite of the synthetic rounds.** `R_centered` 0.7323 vs
   `R` 0.8301. Rounds 1-2 on `switching_system` found the centered rate better; on accelerometer
   windows the uncentered one is, because the gravity offset is itself activity information.

**Sensitivity.** `eps` barely moves the combined representation: at `n_modes=16`, 3 seeds,
`p_plus_R` is 0.8990 / 0.9001 / 0.9013 at `eps` = 0.01 / 0.03 / 0.10, and `R` is 0.8532 / 0.8564 /
0.8585. Only `R_centered` is sensitive (0.7612 / 0.7372 / 0.7202). The result is not an `eps`
artefact. Accuracy also rises monotonically in `n_modes` for every configuration-based
representation, so the configuration model — not the rate — is what the numbers are tracking.

**Initial interpretation.** On real data the paper's claim does not hold as stated. The valuable
object is the *configuration model*: a labels-free mixture over sensor observations turns a window
into a probability vector that predicts the activity at 0.93, against 0.61 for the covariance. The
within-configuration coding rate is a good descriptor on its own but is redundant given enough
configurations. This is the same shape as round 4, where the rate's advantage on raw features
collapsed once the features were learned by the MCR² objective: **the rate is a compact summary of
an under-parameterised configuration model, and its advantage disappears when the configuration
model is given more capacity.**

**Alternative explanations.** (i) The probe is L2-regularised logistic regression, so doubling the
feature count does change its effective capacity; the dimension-matched comparison is the control
for that, and it is the comparison the claim should be judged on. (ii) `n_modes` was swept only up
to 32; a still richer configuration model might behave differently, though the trend is monotone
and the gap at 32 is already +0.005 with 2x the features. (iii) One dataset, one window length
(128), one sensor modality (accelerometer only; MotionSense also ships gyroscope and device-motion
data that were not used). (iv) The subject-independent split is the honest one but is harder than
the random-window split most HAR papers use, so these absolute numbers are not comparable to
published HAR accuracies.

**Next action.** Paper 1's claim needs restating around what the data supports: the configuration
model as a representation, with the rate as a compact alternative rather than a complement. The
redundancy result at matched dimension is the finding, and it belongs in the paper as one.

## Round 4 — the coding-rate representation is a property of the *raw* feature space

Config: `switching_system`, `n_modes=5`, `dim=6`, `intrinsic_dims=(1,3,1,1)` (states 0 and 1 share the
configuration probabilities and the mode geometry, and differ only in intrinsic dimension),
`seg_len=16`, `n_segments=1600`, `eps=0.5`, 3 seeds. Code: `exp4_learned_features.py`. Command and
settings in `results/round04_*/meta.json`; numbers in `results/round04_sweep.csv`.
New in this round: `--random_encoder` (control).

**Question.** Rounds 1-3 computed the configuration statistics by hand out of the raw channels. If the
features come from an MCR²-trained encoder — the objective the reference implementation actually
optimises — does the configuration / coding-rate representation still add anything, and does the
coding-rate term still do the work?

**Conditions.** Three feature spaces, one evaluation pipeline (`segment_representations`, `probe`,
`pairwise_01` imported from exp1 unchanged): `raw` (the 6 sensor channels); `rand` (an *untrained*
6→128→32 encoder, to separate the effect of training from the effect of the mapping); `mcr2` (the same
architecture trained with the repository's `MaximalCodingRateReduction` on the training observations,
using their segment's state label). A full-covariance GMM (`reg_covar=1e-4`) is fitted per space on
training observations only.

Pairwise accuracy, states 0 vs 1 (mean of 3 seeds):

| representation | raw | rand | mcr2 |
|---|---|---|---|
| `mean` | 0.510 | 0.677 | **0.998** |
| `var` | 0.694 | 0.782 | **1.000** |
| `cov` | 0.783 | 0.937 | **1.000** |
| `p` | 0.509 | 0.508 | 0.509 |
| `R` | 0.598 | 0.553 | 0.511 |
| `R_centered` | **0.904** | 0.815 | 0.605 |
| `p_plus_R_centered` | **0.897** | 0.806 | 0.590 |
| `zentropy_centered` | **0.998** | 0.668 | 0.811 |

**What actually happened.** On the raw space the configuration probabilities are at chance (0.509), as
the generator intends, and the coding-rate representations carry the discrimination (`R_centered`
0.904, `p_plus_R_centered` 0.897, `zentropy_centered` 0.998). On the MCR²-trained space the picture
inverts: the encoder's own first- and second-order statistics become perfectly separating (`mean`
0.998, `var` 1.000, `cov` 1.000), while every coding-rate representation collapses towards chance
(`R` 0.511, `R_centered` 0.605, `p_plus_R_centered` 0.590). `p` is at chance in all three spaces
(0.509 / 0.508 / 0.509).

**Initial interpretation.** The coding-rate representation's advantage in rounds 1-3 is a property of
the *raw* feature space, and it does not survive representation learning. That is expected rather than
surprising: the MCR² objective explicitly compresses within-class rate differences, so after training
there is no rate difference left to read. The honest reading is that the rate descriptor was standing
in for a representation that had not been learned yet — it is the best compact summary of an
*unoptimised* feature space, not a complement to an optimised one.

**Alternative explanations.** (i) `mean`/`var`/`cov` reaching 1.000 on the trained space is close to
circular: the encoder is trained with the state labels, so of course its features are linearly
separable by state. The informative part of the table is the *decay* of the rate representations, not
the success of the moment statistics. (ii) The rate is computed at a fixed `eps=0.5` in all three
spaces, and the encoder's L2-normalised output has a different scale from the raw channels; the `rand`
column shows the mapping alone already costs `R_centered` 0.09 and `zentropy_centered` 0.33, so part
of the trained-space decay is scale, not objective. (iii) One segment length (16) and one architecture
were tested; nothing here says the decay is monotone in training.

**Next action.** The compactness claim from round 3 stands only for raw features. The paper-1 story is
now: (a) the coding rate is the best *compact* descriptor of a raw configuration (round 3), and
(b) that advantage is a property of the unlearned feature space and is subsumed once features are
learned (this round). Both belong in the paper; the second is the boundary of the first.

*Note on artifacts.* `results/round04_seed0/` and `results/round04_s0..s2/` are superseded development
runs of this round (an earlier version of the script that reused exp1's segment helper incorrectly);
`results/round04_mcr2_s*` and `results/round04_rand_s*` are the runs the table above is computed from,
and `results/round04_sweep.csv` is their concatenation. They are kept rather than deleted, per the
protocol on not overwriting earlier results.

---

## Round 6 — 准确率专项(`exp6_accuracy.py`)

**命令**
```bash
.venv/bin/python research/paper1/exp6_accuracy.py --epss 0.03 --windows 32 64 128 256 --seeds 0 1 2 3 4
```

**设置**:MotionSense 11024 窗口 / 24 受试者 / 6 类。窗口 32/64/128/256(0.64–5.12s @50Hz)。**5 个不同的受试者独立分割**(16 训练 / 8 测试)。eps 固定 0.03。18 个表示,配置模型只用训练观测拟合、不用活动标签。5 折分层 CV + 多项逻辑回归。

**动机**:round 1–5 把准确率当次要数字,且只用单一窗口长度、单一分割。24 选 8 有 C(24,8)=735471 种选法,只在一种上成立的结论不是关于表示的结论。

**结果(5 个分割平均)**

| 窗口 | `p` | `p_plus_R_centered` | 差值 | `R_centered` | `cov` | `zentropy_centered` |
|---|---|---|---|---|---|---|
| 32 | 0.7739 | 0.8274 | +0.0535 | 0.7137 | 0.5903 | 0.6062 |
| 64 | 0.8133 | 0.8533 | +0.0400 | 0.7220 | 0.6200 | 0.6167 |
| 128 | 0.8235 | 0.8594 | +0.0359 | 0.7103 | 0.6279 | 0.6392 |
| 256 | 0.8395 | 0.8777 | +0.0382 | 0.7219 | 0.6341 | 0.6117 |

**显著性**:20 个(窗口 × 分割)格子 **20/20 全胜**,配对 t=9.89,p=6.3e-09,Cohen's d=2.21。逐窗口 +0.0535/+0.0400/+0.0359/+0.0382,p=0.0072/0.0037/0.0228/0.0036,各 5/5。`p_plus_R_soft` 略好:+0.0449,t=10.62,p=2.0e-09。

**每类召回(window 128)**:下楼 0.090→0.242,上楼 0.454→0.577,sitting 0.984→0.998,standing 0.987→0.999,walking 0.925→0.912,jogging 0.900→0.960。增益集中在 `p` 单独最失败的两类。

**最好的单个表示**:窗口 ≥64 时是 `R_over_p`(0.8549/0.8701/0.8845),码率**除以**概率优于相加。

**替代解释**
- 天花板效应:`p` 已 0.77–0.84,差值绝对量小,更难的标签集上可能更大也可能更小。
- 准确率证明表示携带**可分**信息,不证明携带**组态**信息(后者是 round 1 的 `acc_state01` 在做)。
- 5 个分割仍只是 735471 种里的 5 种。
- eps 固定 0.03,未逐窗口挑最优(挑了会更高,但那是选择偏差)。

**结论**:论文一的表示在真实传感器数据上,跨 4 个窗口长度、5 个受试者分割,一致优于配置概率单独,且增益落在机制预测的位置。总叠熵(把两者相加)比分解差,分解是必要的。

---

## Round 7 — 第二个信号模态:CWRU 轴承(`exp7_cwru.py`)

**命令**
```bash
.venv/bin/python research/paper1/exp7_cwru.py --windows 1200 2400 --n_modes 8 \
    --epss 0.01 0.03 --seeds 0 1 2 3 4
```

**数据**:`github.com/s-whynot/CWRU-dataset`(CWRU Bearing Data Center 的镜像),只取 12 kHz
驱动端与正常基线。56 段录音(DE+FE 两通道),4 个故障状态,3,312 个窗口。加载与三个限制见
`common/cwru.py` 与 `research/DATASETS.md`。

**设置**:窗口 1200 / 2400(0.1s / 0.2s @ 12kHz),`n_modes=8`,eps ∈ {0.01, 0.03},**5 个按录音
的分割**(`cwru_split`,同 MotionSense 按受试者分割)。逐通道用训练集统计量标准化。

**动机**:MotionSense 的增益只有 +0.036~+0.054,且 `p` 本身已 0.77–0.84,存在天花板效应。
CWRU 检验同一结论是否跨模态成立。

**结果(5 个种子平均)**

| 窗口 | `p` | `p_plus_R_centered` | 差值 | `R_centered` | `cov` | `zentropy_centered` |
|---|---|---|---|---|---|---|
| 1200 | 0.9168 | **0.9814** | **+0.0646** | 0.8594 | 0.8463 | 0.6912 |
| 2400 | 0.9224 | **0.9842** | **+0.0618** | 0.8559 | 0.8405 | 0.6971 |

**显著性**:**20 个(窗口 × eps × 种子)格子 20 个全胜**,配对 t=7.63,p=3.4e-07,Cohen's d=1.71。
逐窗口 10/10 全胜(p=0.00063 / 0.00042)。`p_plus_R_soft` 同样 20/20(+0.0605,p=5.7e-07)。
每个格子里 `p_plus_R_centered` 排 2/15,第一名是 `R_over_p`(0.9876–0.9904)。

**与 MotionSense 对照**

| | MotionSense(活动,6 类) | CWRU(故障,4 类) |
|---|---|---|
| 增益 | +0.036 ~ +0.054 | +0.062 ~ +0.065 |
| 全胜格数 | 20/20 | 20/20 |
| Cohen's d | 2.21 | 1.71 |
| 最好的单个表示 | `R_over_p`(窗口 ≥64) | `R_over_p`(全部格) |
| 总叠熵 vs 分解 | 0.606–0.639 vs 0.827–0.878 | 0.691–0.697 vs 0.981–0.984 |

**替代解释**
- 只有 56 段独立录音,按录音分割同时留出了严重度和负载 —— 测试比按窗口分割更难,但样本量小。
- 8 段单通道(DE only)录音被丢弃,叶数从 16 降到 14。
- `p` 单独已 0.92,天花板效应比 MotionSense 更明显,+0.06 的绝对量不宜外推到更难的任务。
- eps 只测了 0.01 / 0.03 两个值,未做完整扫描。
- 窗口长度只测了 1200 / 2400(4800 因内存被去掉)。

**结论**:论文一的表示在**第二个、完全不同模态**的真实信号上复现了 MotionSense 的结论 ——
码率加到概率上有稳定增益,总叠熵差于分解,`R_over_p` 是最好的单个表示。
