"""Paper 1 round 4 - the configuration / coding-rate representation on a *learned* feature space.

Rounds 1-3 built the configuration statistics by hand out of the raw sensor channels. This round asks
the question that connects the two papers: if the features come from an MCR^2-trained encoder -- the
actual objective in the reference implementation -- does the configuration / coding-rate representation
still add anything, and does the coding-rate term still do the work?

Two feature spaces, one evaluation pipeline (both imported from exp1, unchanged):

  raw   : the 6 sensor channels of each observation.
  mcr2  : a 2-layer encoder (6 -> 128 -> 32) trained with the repository's own
          `MaximalCodingRateReduction` (`loss.py`; its `eps` is eps^2, the same convention as
          `MCR2/rate.py`), using the 4 state labels of the segments the observation belongs to.

For each space a configuration model (full-covariance GMM, `reg_covar=1e-4`) is fitted on the training
observations of that space only, and `segment_representations` produces every candidate representation.
`oracle_*` entries use the true configuration labels and are diagnostics, never claims.

Everything else -- segment construction, the GMM, the linear probe, the metrics -- is exp1's code.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[2]
for p in (REPO_ROOT / "research", REPO_ROOT / "research" / "paper1", REPO_ROOT):
    sys.path.insert(0, str(p))

from common.data import switching_system
from paper1.exp1_state_representation import segment_representations, probe, pairwise_01
from loss import MaximalCodingRateReduction

from sklearn.mixture import GaussianMixture


class Encoder(nn.Module):
    def __init__(self, in_dim=6, hidden=128, dim=32):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.BatchNorm1d(hidden), nn.ReLU(inplace=True),
                                 nn.Linear(hidden, dim), nn.BatchNorm1d(dim))

    def forward(self, x):
        z = self.net(x)
        return z / (z.norm(dim=1, keepdim=True) + 1e-8)


def train_mcr2(obs, y_obs, dim, eps, epochs, seed, lr=1e-3, bs=256):
    """Train the encoder with the repository's MCR^2 loss. obs: (N, d), y_obs: (N,)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = Encoder(obs.shape[1], dim=dim)
    crit = MaximalCodingRateReduction(eps=eps, device="cpu")
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    X = torch.tensor(obs, dtype=torch.float32)
    Y = torch.tensor(y_obs, dtype=torch.long)
    n = len(X)
    for _ in range(epochs):
        perm = torch.randperm(n)
        model.train()
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            if len(idx) < 8:
                continue
            opt.zero_grad()
            loss, _, _ = crit(model(X[idx]), Y[idx], num_classes=4)
            loss.backward()
            opt.step()
    model.eval()
    return model


@torch.no_grad()
def embed(model, obs):
    return model(torch.tensor(obs, dtype=torch.float32)).numpy()


def main():
    import argparse
    import json

    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n_segments", type=int, default=1600)
    ap.add_argument("--seg_len", type=int, default=16)
    ap.add_argument("--n_modes", type=int, default=5)
    ap.add_argument("--dim", type=int, default=6, help="observation dimension (raw space)")
    ap.add_argument("--feat_dim", type=int, default=32, help="encoder output dimension")
    ap.add_argument("--eps", type=float, default=0.5, help="coding-rate eps (eps^2 convention)")
    ap.add_argument("--mcr_eps", type=float, default=0.5, help="MCR^2 loss eps")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--random_encoder", action="store_true",
                    help="control: use an untrained encoder, to separate the effect of training from "
                         "the effect of the 6->32 mapping")
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    X, y, y_mode, meta = switching_system(n_segments=args.n_segments, seg_len=args.seg_len,
                                          dim=args.dim, n_modes=args.n_modes, seed=args.seed)
    rng = np.random.RandomState(args.seed)
    idx = rng.permutation(len(y))
    n = len(y)
    tr, va, te = idx[:n // 2], idx[n // 2:int(n * 0.75)], idx[int(n * 0.75):]
    Xtr, ytr = X[tr], y[tr]
    Xte, yte = X[te], y[te]
    y_mode_te = y_mode[te]

    # ---- encoder trained on the training observations, with the state label of their segment
    obs_tr = Xtr.reshape(-1, args.dim)
    y_obs_tr = np.repeat(ytr, args.seg_len)
    if args.random_encoder:
        torch.manual_seed(args.seed)
        model = Encoder(args.dim, dim=args.feat_dim)
        model.eval()
    else:
        model = train_mcr2(obs_tr, y_obs_tr, args.feat_dim, args.mcr_eps, args.epochs, args.seed)

    rows = []
    for space, Xtr_s, Xte_s in [
        ("raw", Xtr, Xte),
        ("rand" if args.random_encoder else "mcr2",
         embed(model, obs_tr).reshape(len(tr), args.seg_len, args.feat_dim),
                 embed(model, Xte.reshape(-1, args.dim)).reshape(len(te), args.seg_len, args.feat_dim)),
    ]:
        d = Xtr_s.shape[2]
        gmm = GaussianMixture(n_components=args.n_modes, covariance_type="full",
                              reg_covar=1e-4, random_state=args.seed, max_iter=300)
        gmm.fit(Xtr_s.reshape(-1, d))
        reprs, _, _ = segment_representations(Xte_s, gmm, d, eps=args.eps)
        res = probe(reprs, yte, seed=args.seed)
        pair = pairwise_01(reprs, yte, seed=args.seed)
        for name, r in res.items():
            rows.append(dict(space=space, representation=name, acc_state01=pair[name], **r))

    df = pd.DataFrame(rows)
    out = Path(args.out) if args.out else Path(__file__).resolve().parent / "results" / f"round04_seed{args.seed}"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "summary.csv", index=False)
    (out / "meta.json").write_text(json.dumps(vars(args), indent=2))

    print("=== pairwise accuracy states 0 vs 1")
    print(df.pivot_table(index="representation", columns="space", values="acc_state01").to_string(float_format=lambda v: f"{v:.3f}"))
    print("\n=== 4-class accuracy")
    print(df.pivot_table(index="representation", columns="space", values="acc").to_string(float_format=lambda v: f"{v:.3f}"))
    print("\nwrote results to", out)


if __name__ == "__main__":
    main()
