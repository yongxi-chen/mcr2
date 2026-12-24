# Paper 2 depth-2 non-oracle recursive tree learning (test metrics)

Submission acceptance uses val_select permutation score only.

## Identifiable shared-subspace (5 seeds, noise=0.1, product features for soft gate)

| Method | Coarse ARI mean±std | Fine ARI mean±std | Fine NMI mean±std | Leaf count mean |
|---|---:|---:|---:|---:|
| recursive_kmeans | 0.0001±0.0002 | 0.0381±0.0852 | 0.0563±0.1258 | 1.60 |
| recursive_gmm | 0.9584±0.0128 | 0.8430±0.0384 | 0.8181±0.0398 | 4.00 |
| recursive_soft_gate | 0.9178±0.0352 | 0.6138±0.0120 | 0.6524±0.0071 | 4.00 |
| oracle_true_hierarchy | 1.0000±0.0000 | 1.0000±0.0000 | 1.0000±0.0000 | 4.00 |

## Difficulty hierarchy datasets (seed 100, raw features for soft gate)

| Dataset | Method | Coarse ARI | Fine ARI | Fine NMI | Leaf count |
|---|---|---:|---:|---:|---:|
| easy | recursive_kmeans | 0.0000 | 0.0000 | 0.0000 | 1 |
| easy | recursive_gmm | 0.0000 | 0.0000 | 0.0000 | 1 |
| easy | recursive_soft_gate | 0.0885 | 0.2469 | 0.3906 | 4 |
| easy | oracle_true_hierarchy | 1.0000 | 1.0000 | 1.0000 | 4 |
| medium | recursive_kmeans | 0.0000 | 0.0000 | 0.0000 | 1 |
| medium | recursive_gmm | 0.0000 | 0.0000 | 0.0000 | 1 |
| medium | recursive_soft_gate | -0.0019 | 0.0981 | 0.1689 | 4 |
| medium | oracle_true_hierarchy | 1.0000 | 1.0000 | 1.0000 | 4 |
| hard | recursive_kmeans | 0.0000 | 0.0000 | 0.0000 | 1 |
| hard | recursive_gmm | 0.0000 | 0.0000 | 0.0000 | 1 |
| hard | recursive_soft_gate | -0.0025 | 0.1019 | 0.1725 | 4 |
| hard | oracle_true_hierarchy | 1.0000 | 1.0000 | 1.0000 | 4 |

## Symmetric negative control (3 seeds, noise=0.1)

Symmetric data has three equally valid pairings in theory; coarse ARI against one externally defined semantic pairing is not expected to be uniquely recoverable.

| Method | Coarse ARI vs semantic pairing mean±std | Fine ARI mean±std | Leaf count mean |
|---|---:|---:|---:|
| recursive_kmeans | 0.0000±0.0000 | 0.0000±0.0000 | 1.00 |
| recursive_gmm | -0.0025±0.0001 | 0.9603±0.0131 | 4.00 |
| recursive_soft_gate | -0.0024±0.0000 | 0.9338±0.0118 | 4.00 |
