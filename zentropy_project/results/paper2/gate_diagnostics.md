# Paper 2 gate expressiveness and oracle-parent error decomposition

## Root gate comparison (5 seeds, test coarse ARI/NMI)

| Method | Test ARI mean±std | Test NMI mean±std | Val_select score | Val_evaluate score | Entropy | Mass min | Co-membership agreement |
|---|---:|---:|---:|---:|---:|---:|---:|
| linear_raw | 0.1082±0.0174 | 0.2293±0.0167 | 0.1667±0.0342 | 0.1361±0.0753 | 0.042±0.010 | 0.166±0.016 | 0.5536±0.0087 |
| quadratic_linear | 0.8989±0.0455 | 0.8495±0.0462 | 0.7156±0.0394 | 0.7105±0.0644 | 0.146±0.013 | 0.478±0.022 | 0.9495±0.0227 |
| mlp_product | 0.9159±0.0359 | 0.8713±0.0409 | 0.7340±0.0382 | 0.7270±0.0615 | 0.030±0.010 | 0.482±0.015 | 0.9580±0.0180 |
| gmm2_raw_soft | 0.9584±0.0128 | 0.9188±0.0193 | 0.7327±0.0406 | 0.7266±0.0612 | 0.023±0.007 | 0.494±0.007 | 0.9792±0.0064 |
| gmm2_product_soft | 0.9506±0.0168 | 0.9090±0.0246 | 0.7313±0.0427 | 0.7271±0.0611 | 0.008±0.002 | 0.492±0.008 | 0.9753±0.0084 |

Partition consistency of trained gates:
- linear_raw: mean pairwise test ARI between initializations = 0.307±0.094; selected vs GMM raw test ARI agreement = 0.107±0.017
- quadratic_linear: mean pairwise test ARI between initializations = 0.965±0.017; selected vs GMM raw test ARI agreement = 0.916±0.038
- mlp_product: mean pairwise test ARI between initializations = 0.948±0.090; selected vs GMM raw test ARI agreement = 0.929±0.024

Score–ARI Spearman correlations (across initializations):
- linear_raw: mean rho=0.122 ± 0.352
- quadratic_linear: mean rho=-0.186 ± 0.534
- mlp_product: mean rho=-0.001 ± 0.534
- pooled_gate_inits: mean rho=0.705 ± 0.172

## Oracle-parent vs predicted-parent fine-level error decomposition

| Parent source | Child learner | Test fine ARI mean±std |
|---|---|---:|
| oracle_parent | gmm_child | 0.8611±0.0295 |
| oracle_parent | soft_child | 0.6516±0.0327 |
| predicted_parent_gmm_root | gmm_child | 0.8406±0.0383 |
| predicted_parent_gmm_root | soft_child | 0.6399±0.0338 |

Paired oracle − predicted fine ARI differences:
- gmm_child: mean=0.0204, 95%CI=[0.0108, 0.0301]
- soft_child: mean=0.0117, 95%CI=[-0.0012, 0.0246]

Predicted-parent root coarse ARI mean: 0.9584
