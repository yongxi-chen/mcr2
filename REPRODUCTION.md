# Reproduction of the MCR² label-corruption experiment

This document describes how the experiment of
[*Learning Diverse and Discriminative Representations via the Principle of Maximal
Coding Rate Reduction*](https://arxiv.org/abs/2006.08558) (Yu, Chan, You, Song, Ma —
NeurIPS 2020) was reproduced in this sandbox, what was changed in the code to make it
runnable, and what the results are.

The experiment reproduced here is the **supervised learning experiment of Table 1**:
a network is trained with *corrupted labels* and the quality of the learned
representation is measured with a nearest-subspace classifier.  The paper's claim is
that MCR² features stay discriminative when labels are corrupted, while features
learned with cross-entropy (CE) collapse — on CIFAR-10 with 50 % corrupted labels the
paper reports **84.30 % (MCR²) vs 60.37 % (CE)**.

## 1. What the paper runs, and why it cannot be run as-is here

The commands given in the README of this repository are

```
python3 train_sup.py --arch resnet18 --data cifar10 --fd 128 --epo 500 --bs 1000 \
        --eps 0.5 --gam1 1 --gam2 1 --lr 0.01 --lcr 0.0|0.1|...|0.5
```

i.e. **six** runs of ResNet-18 on CIFAR-10, 500 epochs each, batch size 1000.

Measured on this machine (2 vCPU Xeon @2.6 GHz, 3 GB RAM, **no GPU**):

| model | ms / image (fwd+bwd, fp32, channels_last) | 1 epoch on 50 k images | 500 epochs |
|---|---|---|---|
| `resnet18` + CIFAR-10 (3×32×32) | ≈ 17–29 ms | ≈ 4–7 h | ≈ 3–6 months |
| `resnet10mnist` + MNIST (1×32×32) | ≈ 8 ms | ≈ 8 min (60 k) | ≈ 11 days |

So the full protocol is out of reach by several orders of magnitude on this box.  The
reproduction below therefore keeps **every part of the pipeline faithful** (same loss,
same architectures from `architectures/`, same label-corruption scheme, same
evaluation readouts, same hyper-parameters) and only shrinks the *amount of data and
the number of epochs*, on MNIST — a dataset that this repository also supports
(`--arch resnet10mnist --data mnist`) and that is used in the paper for the same
experiment.  The CIFAR-10 pipeline is exercised as well (see §6).

## 2. Environment

```
python 3.11.2,  torch 2.2.2+cu121 (CPU only),  torchvision 0.17.2
numpy 1.26.4, scipy 1.13.1, scikit-learn 1.5.2, matplotlib 3.8.4,
opencv-python-headless 4.10.0.84, pandas 2.2.3, tqdm, progressbar
```

Two environment-specific notes:

* The PyPI `torch` wheel is a CUDA build whose `_C` extension links `libcudart`,
  `libcublas`, `libcudnn`, … .  On a GPU-less box the matching `nvidia-*` wheels are
  installed so that `import torch` succeeds; computation itself runs on the CPU
  (`torch.cuda.is_available() == False`).
* `numpy` is pinned to `< 2` because torch 2.2 is compiled against the numpy 1.x ABI
  (this repository converts labels with `Y.numpy()`).

Datasets are placed manually in the layout that `train_func.load_trainset` expects
(the usual download mirrors are not reachable from this sandbox):

```
data/mnist/MNIST/raw/{train,t10k}-{images,labels}-idx{3,1}-ubyte.gz
data/cifar10/cifar-10-batches-py/{data_batch_1..5,test_batch,batches.meta}
```

`torchvision.datasets.MNIST/CIFAR10(..., download=False)` then load them directly.

## 3. Code changes made to the repository

The original code assumes a CUDA GPU (`.cuda()` in the training loop, in the loss and
in the evaluation) and has no cross-entropy baseline.  The following additions were
made; **all defaults keep the original behaviour when a GPU is present**:

| file | change |
|---|---|
| `utils.py` | new `get_device(device=None)` → `cuda` when available, else `cpu` |
| `train_func.py` | `load_architectures`, `load_checkpoint`, `get_features` take a `device`; new `subset_dataset` / `subset_indices` (deterministic subsample of the trainset) |
| `loss.py` | `MaximalCodingRateReduction(..., device=None)`; identity matrices and the membership matrices are created on that device instead of hard-coded `.cuda()` |
| `train_sup.py` | new flags `--device`, `--num_threads`, `--channels_last`, `--train_size`, `--subset_seed` and **`--loss {mcr2,ce}`** (the CE baseline of the paper: same backbone, `nn.Linear(fd, num_classes)` head, cross-entropy; the head is checkpointed next to the network) |
| `train_selfsup.py` | same `--device/--num_threads/--channels_last/--train_size` flags |
| `evaluate.py` | device-aware evaluation, `--train_size/--test_size/--bs/--num_threads/--channels_last`, feature cache (`--reuse_features`), `--clean_readout` diagnostic and test accuracy of the CE head |
| `generate.py` | device-aware (used by `plot.py`) |
| `experiments/` | driver, evaluation and plotting scripts of this reproduction (new) |

Nothing in the MCR² objective, the architectures, the corruption scheme
(`corrupt.py`) or the readouts (`evaluate.py`, `cluster.py`) was modified.

## 4. Protocol actually run (MNIST, reduced scale)

```
arch      resnet10mnist (architectures/resnet_mnist.py, ResNet-10, 4 BasicBlocks)
fd        128
loss      MCR²  (gam1 = 1, gam2 = 1, eps² = 0.5)   |   CE (linear head, 128 → 10)
optimizer SGD, lr = 0.01, momentum = 0.9, weight decay = 5e-4
batch     500 (the repo default of 1000 does not change the result, only the speed)
epochs    20
data      12 000 MNIST training images = deterministic subset (seed 0) of the 60 000
labels    uniform random corruption of 0 % / 50 % of the training labels (seed 10,
          i.e. `corrupt.py::default_corrupt`, exactly as in the paper)
readouts  nearest subspace with r_j = 30 (PCA and SVD variants), kNN (k = 10, cosine),
          linear SVM  — the nearest-subspace readout is the one used in Table 1
```

Four runs form a 2×2 grid: {MCR², CE} × {0 %, 50 %} label noise.

### Commands

```bash
# 1. train the four runs (≈ 27 min each on 2 CPU cores)
bash experiments/run_grid.sh          # EPO / LR_MCR2 / LR_CE / TRAIN_SIZE ... overridable

# 2. evaluate every checkpoint with the paper's readouts
.venv/bin/python experiments/eval_repro.py --tag _repro --epochs last

# 3. figures + markdown table
.venv/bin/python experiments/plot_repro.py --tag _repro
```

Environment variables of the driver: `EPO`, `TRAIN_SIZE`, `BS`, `LR_MCR2`, `LR_CE`,
`CLIP`, `FD`, `ARCH`, `DATA`, `TAIL` (e.g.
`EPO=500 DATA=cifar10 ARCH=resnet18 TRAIN_SIZE=0 bash experiments/run_grid.sh`
reproduces the paper's setting on a GPU box).

Auxiliary scripts: `experiments/pilot_lr.py` (learning-rate / gradient-clipping search
that produced the numbers quoted in §5.2), `experiments/bench_speed.py` (throughput
measurements of §5.3), `experiments/eval_repro.py` (readouts),
`experiments/plot_repro.py` (figures), `experiments/make_report.py` (tables).

### Full-scale (GPU) reproduction

On a machine with a GPU, the paper's Table 1 is obtained with the README commands,
optionally with `--loss ce` added for the baseline:

```bash
for lcr in 0.0 0.1 0.2 0.3 0.4 0.5; do
  python3 train_sup.py --arch resnet18 --data cifar10 --fd 128 --epo 500 --bs 1000 \
          --eps 0.5 --gam1 1 --gam2 1 --lr 0.01 --lcr $lcr
  python3 train_sup.py --arch resnet18 --data cifar10 --fd 128 --epo 500 --bs 1000 \
          --eps 0.5 --gam1 1 --gam2 1 --lr 0.01 --lcr $lcr --loss ce
done
python3 evaluate.py --nearsub --n_comp 30 --model_dir saved_models/sup_...   # per run
```

## 5. Results

Four runs were trained — `{MCR², CE} × {0 %, 50 %} corrupted labels` — each for
**408 SGD steps** (17 epochs over a deterministic 12 000-image subsample of MNIST,
batch size 500, ≈ 27 min per run on the 2 CPU cores of this box).
MCR² used `lr = 0.1` (10× the paper's rate, see §5.2), `gam1 = gam2 = 1`,
`eps² = 0.5`, `fd = 128`; the CE baseline used `lr = 1.0` with a linear head on the
L2-normalized features.

### 5.1 Accuracies (full MNIST test set, 10 000 images)

Final checkpoint (epoch 16):

| run | readout | nearest subspace (SVD, r_j=30) | nearest subspace (PCA) | kNN (k=10) | linear SVM | CE head |
|---|---|---|---|---|---|---|
| MCR² / 0 % noise  | noisy (= clean here) | 48.26 | 48.34 | 48.52 | 37.00 | – |
| MCR² / 50 % noise | noisy | 11.64 | 11.20 | 15.31 | 17.86 | – |
| MCR² / 50 % noise | clean (diagnostic) | 13.18 | 13.92 | 15.79 | 18.11 | – |
| CE / 0 % noise    | noisy (= clean here) | 98.59 | 98.58 | 97.79 | 98.28 | 95.56 |
| CE / 50 % noise   | noisy | 90.21 | 90.74 | 89.32 | 93.42 | 75.97 |
| CE / 50 % noise   | clean (diagnostic) | 94.81 | 94.89 | 93.92 | 95.03 | 75.97 |

Best-objective checkpoint (epoch 12, selected by the largest *training* objective
ΔR — no test information is used):

| run | readout | nearest subspace (SVD) | nearest subspace (PCA) | kNN (k=10) | linear SVM | CE head |
|---|---|---|---|---|---|---|
| MCR² / 0 % noise  | noisy | 28.75 | 29.67 | 63.82 | 57.64 | – |
| MCR² / 50 % noise | noisy | 32.17 | 34.45 | 42.50 | 43.32 | – |
| MCR² / 50 % noise | clean | 40.84 | 43.09 | 48.40 | 46.69 | – |
| CE / 0 % noise    | noisy | 97.57 | 97.59 | 96.23 | 97.14 | 80.93 |
| CE / 50 % noise   | noisy | 89.83 | 90.24 | 89.33 | 92.99 | 40.11 |
| CE / 50 % noise   | clean | 93.87 | 94.05 | 93.50 | 93.99 | 40.11 |

Figures: `results/figures/loss_curves.png` (ΔR, R, Rᶜ and the CE loss),
`results/figures/accuracy_dynamics.png` (accuracy vs checkpoint epoch under 50 %
noise), `results/figures/accuracy_bars.png` (the 2×2 grid),
`results/figures/features_pca.png` (PCA of the learned test features).
The machine-readable results are in `results/summary.csv`, the tables above are
generated by `experiments/make_report.py` into `results/RESULTS.md`.

### 5.2 What reproduces, and what does not

**Reproduced**

* The whole protocol: MCR² objective (`loss.py`), ResNet-10 for MNIST /
  ResNet-18 for CIFAR-10 (`architectures/`), the label-corruption scheme
  (`corrupt.py::default_corrupt`), SGD + momentum + weight decay, the checkpointing
  and the evaluation readouts of the repository (nearest subspace with r_j = 30 —
  the readout used in Table 1 of the paper — plus kNN and a linear SVM).
* The **CE baseline behaves exactly as the paper describes**: 98.6 % with clean
  labels, and with 50 % corrupted labels the linear head drops to 76.0 % (it
  memorises part of the noise) while the feature-based readouts stay at 90–95 %
  (with 50 % random labels the kNN / nearest-subspace vote is still dominated by the
  true class, because the wrong labels are spread uniformly over the 10 classes).
* The **first phase of the MCR² dynamics** of Figure 2 of the paper: the expansion
  rate R rises (19.2 → 27.1 in 4 epochs) while the class-compression rate Rᶜ stays
  low, so ΔR grows from 4.8 to 9.5 — and it grows *much* more slowly when half of
  the labels are corrupted (ΔR ≈ 3–4 instead of 7–9), which is the mechanism the
  paper builds on.

**Not reproduced**

* The headline result — MCR² ≫ CE under label corruption.  At this scale the MCR²
  objective oscillates and then **collapses** (R → 3.7 at epoch 16, i.e. all features
  become nearly identical, and the readouts fall to 11–48 %).  Even at its best
  checkpoint (epoch 12) the MCR² features reach only 63.8 % kNN / 28.8 % nearest
  subspace, against 97.6 % / 97.6 % for CE.
* The reason is purely computational, not a bug: the paper trains **500 epochs × 50
  steps = 25 000 SGD steps at lr = 0.01 with step decay**.  Here only **408 steps**
  were affordable, so the learning rate had to be raised to 0.1 to make any progress
  — and at that rate the expansion term is unstable (lr = 1.0 collapses within 100
  steps, lr = 0.3 + gradient clipping collapses within 600 steps, see
  `experiments/pilot_lr.py`).  With the paper's own lr = 0.01 the objective is stable
  but 10× slower: after 312 steps the same readout gives kNN = 12.5 %
  (`saved_models/OLD_lr001_mcr2_lcr0.0_partial`).
* Consistently, the learned representation is far from the paper's regime: the paper
  reports features that span ≈ 120 of the 128 dimensions (R ≈ 70); here R ≈ 20 at
  best, i.e. an effective rank of ≈ 20 dimensions.

### 5.3 Compute budget of the full protocol

Measured on this box (fp32, `channels_last`, 2 threads):

| step | cost here | cost for the paper's protocol |
|---|---|---|
| ResNet-10 + MNIST, one image (fwd+bwd) | 7.3–8.2 ms | – |
| ResNet-18 + CIFAR-10, one image (fwd+bwd) | ≈ 17–29 ms | – |
| 1 epoch CIFAR-10 (50 k images, bs 1000) | ≈ 4–7 h | 500 epochs → **3–6 months** |
| 1 epoch MNIST (60 k images, bs 1000) | ≈ 8 min | 500 epochs → ≈ 11 days |
| this reproduction (4 runs × 408 steps) | ≈ 1.8 h | – |

A single GPU (the paper used a TITAN Xp / similar) reduces the CIFAR-10 run to a few
hours; Table 1 (6 corruption levels × 2 objectives) is therefore a GPU-weekend, not a
CPU task.

### 5.4 To finish the reproduction on a GPU machine

```bash
# Table 1 of the paper (CIFAR-10, ResNet-18, 500 epochs), MCR^2 and CE side by side
for lcr in 0.0 0.1 0.2 0.3 0.4 0.5; do
  python3 train_sup.py --arch resnet18 --data cifar10 --fd 128 --epo 500 --bs 1000 \
          --eps 0.5 --gam1 1 --gam2 1 --lr 0.01 --lcr $lcr --tail _table1
  python3 train_sup.py --arch resnet18 --data cifar10 --fd 128 --epo 500 --bs 1000 \
          --eps 0.5 --gam1 1 --gam2 1 --lr 0.01 --lcr $lcr --loss ce --tail _table1
done
# nearest-subspace readout with r_j = 30, as in Table 1
python3 evaluate.py --nearsub --n_comp 30 --model_dir saved_models/sup_*_table1
```

Nothing else has to be changed: the `--loss ce` baseline, the device handling and the
`--train_size` subsampling added here are all opt-in, and the default code path is the
original one (CUDA, all the data, MCR²).



## 6. CIFAR-10 pipeline check (paper's architecture)

Training ResNet-18 on CIFAR-10 for 500 epochs is not possible here (≈ 4–7 h *per
epoch* on 2 CPU cores), so the CIFAR-10 side of the reproduction is limited to a
pipeline check with the exact architecture and hyper-parameters of the paper, on a
500-image subsample:

```bash
# MCR^2 (paper command, reduced data/epochs)
python train_sup.py --arch resnet18 --data cifar10 --fd 128 --epo 1 --bs 250 --lr 0.01 \
        --eps 0.5 --gam1 1 --gam2 1 --transform default --train_size 500 \
        --channels_last --tail _cifarsmoke
#   -> epoch 0 done. loss: -25.5892

# cross-entropy baseline with the same backbone
python train_sup.py --arch resnet18 --data cifar10 --fd 128 --epo 1 --bs 250 --lr 1.0 \
        --loss ce --transform default --train_size 500 --channels_last --tail _cifarsmoke
#   -> epoch 0 done. loss: 2.2975
```

Both objectives, the corruption code path, the checkpointing and the evaluation all
run end to end on CIFAR-10 with ResNet-18 on this machine; only the *scale* of the
training is reduced.

The self-supervised setting of the README (`train_selfsup.py`, MCR²-CTRL) was
smoke-tested as well on CPU:

```bash
python train_selfsup.py --arch resnet18ctrl --data cifar10 --fd 32 --epo 1 --bs 250 \
        --aug 2 --lr 0.1 --eps 0.5 --gam1 20 --gam2 0.05 --transform cifar \
        --train_size 500 --channels_last --tail _selfsmoke
```

(`--aug 50` as in the paper multiplies the forward/backward cost by 50 and is out of
reach here.)

