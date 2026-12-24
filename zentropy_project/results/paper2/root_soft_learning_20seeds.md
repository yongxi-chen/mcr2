# Paper 2 root partition: 20 seeds, val_select / val_evaluate / test

Selection uses val_select score only (no labels). Test metrics are diagnostic.

| Method | Test ARI mean±std | Test NMI mean±std | Val_evaluate score mean±std | Val_select score mean±std |
|---|---:|---:|---:|---:|
| kmeans_raw | -0.0004±0.0030 | 0.0015±0.0022 | -0.0190±0.0157 | -0.0293±0.0185 |
| kmeans_product | 0.0483±0.0201 | 0.1578±0.0296 | 0.2451±0.0616 | 0.2823±0.0768 |
| gmm2_product_soft | 0.9526±0.0227 | 0.9116±0.0369 | 0.7387±0.0542 | 0.7527±0.0484 |
| gmm2_raw_soft | 0.9579±0.0200 | 0.9185±0.0326 | 0.7391±0.0542 | 0.7535±0.0477 |
| soft_gate_selected | 0.9338±0.0370 | 0.8919±0.0458 | 0.7387±0.0540 | 0.7546±0.0479 |
| oracle_true_coarse | 1.0000±0.0000 | 1.0000±0.0000 | 0.7383±0.0538 | 0.7521±0.0484 |

Paired differences over seeds:
- soft_minus_gmm2_raw_soft_test_ari: mean=-0.0241, 95%CI=[-0.0386, -0.0097], soft wins 4/20
- soft_minus_gmm2_product_soft_test_ari: mean=-0.0188, 95%CI=[-0.0321, -0.0054], soft wins 5/20
- soft_minus_gmm2_raw_val_evaluate_score: mean=-0.0003 ± 0.0031
