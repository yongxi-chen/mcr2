# Paper 2 direct Q optimization diagnostic (test split, 5 seeds)

Directly optimizing softmax logits for Q (not deployable); 10 random inits + oracle-initialized run per seed.

| Seed | Oracle ΔR | max ΔR (ARI) | max ARI (ΔR) | mean ARI±std | Spearman ΔR–ARI | Oracle-init ARI | Oracle-init ΔR | grad max diff |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.7635 | 0.7635 (0.951) | 0.960 (0.7625) | 0.664±0.251 | 0.924 | 0.941 | 0.7647 | 1.82e-11 |
| 1 | 0.8251 | 0.8287 (0.837) | 0.846 (0.8287) | 0.416±0.376 | 0.902 | 0.837 | 0.8299 | 3.10e-11 |
| 2 | 0.8391 | 0.8382 (0.951) | 0.951 (0.8382) | 0.620±0.341 | 0.936 | 0.951 | 0.8395 | 5.68e-11 |
| 3 | 0.8590 | 0.8588 (0.951) | 0.951 (0.8588) | 0.525±0.314 | 0.976 | 0.951 | 0.8600 | 1.68e-11 |
| 4 | 0.8170 | 0.8172 (0.893) | 0.893 (0.8172) | 0.386±0.403 | 0.779 | 0.921 | 0.8184 | 4.45e-11 |

Runs with ARI > 0.95: 5/50
Seeds where max random-init ΔR exceeded oracle ΔR: 3/5
Gradient check max abs diff: 5.68e-11
Oracle-initialized run final ARI mean: 0.920±0.048; final ΔR mean: 0.8225±0.0357
