# Results of the reduced-scale reproduction (MNIST)

Four runs, `{MCR$^2$, CE} x {0%, 50%} corrupted labels`, each `408` SGD steps (17 epochs over a deterministic 12 000-image subsample of MNIST, batch size 500), ResNet-10 of this repository, feature dimension 128, `eps^2 = 0.5`, `gam1 = gam2 = 1`, SGD with momentum 0.9 and weight decay 5e-4.  MCR$^2$ used `lr = 0.1`, the CE baseline `lr = 1.0` with a linear head on the L2-normalized features.  ~27 min per run on 2 CPU cores.

Test set: the full MNIST test set (10 000 images).  `noisy readout` = the readout of the repository (the class subspaces / kNN votes are built from the *corrupted* training labels, which is what the paper does); `clean readout` = the same readout with the *true* training labels (diagnostic: how much of the real class structure the features recovered).

## final checkpoint (epoch 16) — accuracies

| run | readout | nearest subspace (SVD, $r_j$=30) | nearest subspace (PCA) | kNN ($k$=10) | linear SVM | CE head |
|---|---|---|---|---|---|---|
| CE / 0% noise | clean | 98.59 | 98.58 | 97.79 | 98.28 | 95.56 |
| CE / 0% noise | noisy | 98.59 | 98.58 | 97.79 | 98.28 | 95.56 |
| CE / 50% noise | clean | 94.81 | 94.89 | 93.92 | 95.03 | 75.97 |
| CE / 50% noise | noisy | 90.21 | 90.74 | 89.32 | 93.42 | 75.97 |
| MCR$^2$ / 0% noise | clean | 48.26 | 48.34 | 48.52 | 37.00 | - |
| MCR$^2$ / 0% noise | noisy | 48.26 | 48.34 | 48.52 | 37.00 | - |
| MCR$^2$ / 50% noise | clean | 13.18 | 13.92 | 15.79 | 18.11 | - |
| MCR$^2$ / 50% noise | noisy | 11.64 | 11.20 | 15.31 | 17.86 | - |

## best-objective checkpoint (epoch 12) — accuracies

| run | readout | nearest subspace (SVD, $r_j$=30) | nearest subspace (PCA) | kNN ($k$=10) | linear SVM | CE head |
|---|---|---|---|---|---|---|
| CE / 0% noise | clean | 97.57 | 97.59 | 96.23 | 97.14 | 80.93 |
| CE / 0% noise | noisy | 97.57 | 97.59 | 96.23 | 97.14 | 80.93 |
| CE / 50% noise | clean | 93.87 | 94.05 | 93.50 | 93.99 | 40.11 |
| CE / 50% noise | noisy | 89.83 | 90.24 | 89.33 | 92.99 | 40.11 |
| MCR$^2$ / 0% noise | clean | 28.75 | 29.67 | 63.82 | 57.64 | - |
| MCR$^2$ / 0% noise | noisy | 28.75 | 29.67 | 63.82 | 57.64 | - |
| MCR$^2$ / 50% noise | clean | 40.84 | 43.09 | 48.40 | 46.69 | - |
| MCR$^2$ / 50% noise | noisy | 32.17 | 34.45 | 42.50 | 43.32 | - |

## MCR$^2$ training dynamics (mean per epoch)

| epoch | $\Delta R$ (lcr=0) | $R$ | $R^c$ | $\Delta R$ (lcr=0.5) | $R$ | $R^c$ |
|---|---|---|---|---|---|---|
| 0 | 4.76 | 19.17 | 14.41 | 3.20 | 19.35 | 16.14 |
| 1 | 7.02 | 23.57 | 16.54 | 4.63 | 22.47 | 17.84 |
| 2 | 7.07 | 23.87 | 16.81 | 2.99 | 17.78 | 14.79 |
| 3 | 8.60 | 27.14 | 18.54 | 3.40 | 16.01 | 12.61 |
| 4 | 9.51 | 26.23 | 16.72 | 3.95 | 21.20 | 17.25 |
| 5 | 7.84 | 21.27 | 13.43 | 2.42 | 14.44 | 12.02 |
| 6 | 8.72 | 21.30 | 12.57 | 3.85 | 18.50 | 14.65 |
| 7 | 2.54 | 9.83 | 7.29 | 3.66 | 16.54 | 12.88 |
| 8 | 3.23 | 13.23 | 10.00 | 3.22 | 12.77 | 9.55 |
| 9 | 4.98 | 17.16 | 12.17 | 3.38 | 12.23 | 8.85 |
| 10 | 7.03 | 19.72 | 12.70 | 4.08 | 14.53 | 10.45 |
| 11 | 8.14 | 22.55 | 14.41 | 2.97 | 12.13 | 9.17 |
| 12 | 9.19 | 21.04 | 11.85 | 3.64 | 12.61 | 8.98 |
| 13 | 6.74 | 18.76 | 12.02 | 3.00 | 9.65 | 6.66 |
| 14 | 6.70 | 20.08 | 13.38 | 2.75 | 8.63 | 5.87 |
| 15 | 5.88 | 17.57 | 11.69 | 2.87 | 8.10 | 5.23 |
| 16 | 0.09 | 3.72 | 3.63 | 2.25 | 5.78 | 3.53 |

## Reference values from the paper

Table 1 of the paper (CIFAR-10, ResNet-18, 500 epochs, nearest-subspace readout) : CIFAR-10, 50% corrupted labels, nearest-subspace readout — MCR$^2$ **84.30%**, CE **60.37%** (a gap of 23.93 points in favour of MCR$^2$).
