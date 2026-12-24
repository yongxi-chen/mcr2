# Paper 2 baselines: train/val/test evaluation (test metrics shown)

Label mapping (accuracy) fitted on train only and frozen for test.

| Method | Level | Test ARI | Test NMI | Test mapped ACC | Runtime (s) |
|---|---|---:|---:|---:|---:|
| flat_kmeans_k4 | fine | 0.9409 | 0.9227 | 0.9775 | 0.073 |
| recursive_kmeans_depth2 | coarse | 1.0000 | 1.0000 | 1.0000 | 0.037 |
| recursive_kmeans_depth2 | fine | 0.9409 | 0.9227 | 0.9775 | 0.037 |
| agglomerative_ward_k4 | fine | 0.9474 | 0.9302 | 0.9800 | 1.422 |
