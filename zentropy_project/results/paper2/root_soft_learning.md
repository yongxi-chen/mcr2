# Paper 2 non-oracle root partition (5 data seeds, test coarse metrics)

Selection of soft-gate initialization uses validation score only; test ARI/NMI reported for diagnosis.

| Method | Test ARI mean±std | Test NMI mean±std | Val ΔR mean±std | Val score mean±std |
|---|---:|---:|---:|---:|
| kmeans_raw | 0.0004±0.0041 | 0.0021±0.0030 | 0.0196±0.0069 | -0.0137±0.0061 |
| kmeans_product | 0.0498±0.0208 | 0.1602±0.0310 | 0.3001±0.0671 | 0.2688±0.0664 |
| gmm2_product_soft | 0.9448±0.0306 | 0.9033±0.0513 | 0.8206±0.0361 | 0.7895±0.0360 |
| gmm2_raw_soft | 0.9546±0.0298 | 0.9175±0.0494 | 0.8204±0.0361 | 0.7897±0.0357 |
| oracle_true_coarse | 1.0000±0.0000 | 1.0000±0.0000 | 0.8207±0.0357 | 0.7886±0.0380 |
| soft_gate_selected_by_val_score | 0.9257±0.0462 | 0.8857±0.0594 | 0.8182±0.0358 | 0.7874±0.0356 |

Soft-gate all-init test ARI mean across seeds: 0.9024 (selected-by-val model test ARI mean: 0.9257)
