# Paper 1 high-dimensional go/no-go (d=64, low-rank signal, 5 seeds)

Task: spectral correlation swap; group labels = oracle diagnostic. Features: [p, p_k R_k, H] (9 scalars) for each covariance estimator.

| n | Estimator | Test ACC mean±std | Test F1 mean±std | R_rmse | pR_rmse | ms/window |
|---:|---|---:|---:|---:|---:|---:|
| 20 | sample | 0.528±0.042 | 0.528±0.042 | 55.7167 | 13.7218 | 0.189 |
| 20 | lw | 0.557±0.046 | 0.556±0.046 | 22.8270 | 8.0351 | 2.303 |
| 20 | oas | 0.577±0.045 | 0.576±0.045 | 12.9887 | 7.2019 | 1.928 |
| 20 | lowrank | 0.520±0.039 | 0.518±0.041 | 32.2675 | 9.1884 | 0.353 |
| 50 | sample | 0.537±0.030 | 0.535±0.029 | 44.5982 | 11.1336 | 0.186 |
| 50 | lw | 0.683±0.048 | 0.682±0.048 | 3.6646 | 4.2598 | 2.222 |
| 50 | oas | 0.708±0.057 | 0.708±0.056 | 2.2218 | 4.1550 | 1.922 |
| 50 | lowrank | 0.552±0.055 | 0.551±0.054 | 5.8533 | 4.5076 | 0.504 |
| 100 | sample | 0.493±0.053 | 0.491±0.052 | 32.1862 | 8.2252 | 0.226 |
| 100 | lw | 0.817±0.058 | 0.816±0.058 | 3.5019 | 2.9247 | 3.178 |
| 100 | oas | 0.822±0.055 | 0.822±0.055 | 2.8128 | 2.8616 | 2.684 |
| 100 | lowrank | 0.480±0.051 | 0.479±0.051 | 2.2240 | 3.0784 | 1.227 |

Storage per window: compact scalar summary 9 floats (36 bytes); full group covariance matrices 8320 floats (~33.3 KB); low-rank group representation ~780 floats (~3.1 KB).

Paired accuracy differences (sample minus other estimator):
- n20_sample_minus_lw_acc: mean=-0.0283, 95%CI=[-0.0732, 0.0166]
- n20_sample_minus_oas_acc: mean=-0.0483, 95%CI=[-0.1131, 0.0165]
- n20_sample_minus_lowrank_acc: mean=0.0083, 95%CI=[-0.0175, 0.0342]
- n50_sample_minus_lw_acc: mean=-0.1467, 95%CI=[-0.2123, -0.0810]
- n50_sample_minus_oas_acc: mean=-0.1717, 95%CI=[-0.2338, -0.1096]
- n50_sample_minus_lowrank_acc: mean=-0.0150, 95%CI=[-0.0474, 0.0174]
- n100_sample_minus_lw_acc: mean=-0.3233, 95%CI=[-0.4106, -0.2361]
- n100_sample_minus_oas_acc: mean=-0.3283, 95%CI=[-0.4167, -0.2400]
- n100_sample_minus_lowrank_acc: mean=0.0133, 95%CI=[-0.0043, 0.0309]
