# Paper 2 candidate-partition split gains on hierarchical subspace data

Correct: {A1,A2} vs {B1,B2}; Crossed: {A1,B1} vs {A2,B2}; Random: balanced random split averaged over 20 draws.

| Noise | eps | Correct ΔR | Crossed ΔR | Random ΔR (mean ± std) |
|---:|---:|---:|---:|---:|
| 0.1 | 0.5 | 2.659875 | 2.670445 | 0.012634 ± 0.004516 |
| 0.1 | 1.0 | 1.090427 | 1.093243 | 0.007175 ± 0.002537 |
| 0.1 | 2.0 | 0.228114 | 0.228609 | 0.001827 ± 0.000637 |
| 0.3 | 0.5 | 1.199671 | 1.229148 | 0.011297 ± 0.003449 |
| 0.3 | 1.0 | 0.677378 | 0.691996 | 0.007168 ± 0.002168 |
| 0.3 | 2.0 | 0.184355 | 0.187984 | 0.002186 ± 0.000652 |
| 0.5 | 0.5 | 0.494606 | 0.524074 | 0.010074 ± 0.002183 |
| 0.5 | 1.0 | 0.344414 | 0.364286 | 0.007259 ± 0.001564 |
| 0.5 | 2.0 | 0.127571 | 0.134687 | 0.002825 ± 0.000602 |

Note: for the symmetric orthogonal subspaces, correct and crossed partitions have the same theoretical spectrum; finite-sample differences are small. All deltas are reported separately from H(C)=ln(2); no DeltaR - H(C) stop rule is applied here.
