# Paper 2 hybrid root model (GMM likelihood + beta * DeltaR)

Selection by val_select objective only; test ARI/NMI diagnostic.

| Method | Test ARI mean±std | Test NMI mean±std | Val_select objective | Val_evaluate objective | Val_evaluate ΔR |
|---|---:|---:|---:|---:|---:|
| gmm_baseline | 0.9584±0.0128 | 0.9188±0.0193 | 1.6318 | 1.4920 | 0.7872 |
| hybrid_beta_0.0 | 0.9584±0.0128 | 0.9188±0.0193 | 1.6312 | 1.4925 | 0.7872 |
| hybrid_beta_0.1 | 0.9584±0.0128 | 0.9188±0.0193 | 1.5509 | 1.4138 | 0.7872 |
| hybrid_beta_1.0 | 0.9584±0.0128 | 0.9188±0.0193 | 0.8288 | 0.7053 | 0.7872 |
