#!/usr/bin/env python3
"""WORKLOG §93 diagnosis, offline: is the fact still in the EC LII spikes after random convergence onto DG / CA3?
Real EC LII wake spikes (0-120 ms) -> random fixed in-degree K -> the most driven cells fire (k-WTA), jitter only breaks ties.
noise = SD of an added per-block private noise, in units of the SD of the drive across cells. Usage: RUN.h5 ..."""
import os, sys
import h5py, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from score_reinstate import counts
from decode_identity import loo_acc
for path in sys.argv[1:]:
    with h5py.File(path) as f:
        P, U = int(f.attrs["n_patterns"]), int(f["lii_lv"].attrs["learn_until"]); y = np.asarray(f.attrs["epoch_pattern"])[:U]
        X = counts(f, "ec_lii", (0, 120))[:U]; codes = [f[f"ec_codes/{p}"][:] for p in range(P)]
    on = np.mean([X[y == p][:, codes[p]].mean() for p in range(P)]); off = np.mean([np.delete(X[y == p], codes[p], 1).mean() for p in range(P)])
    print(f"{os.path.basename(path)} EC LII spikes per block: code cells {on:.2f}, other cells {off:.3f}, all {X.sum(1).mean():.0f}")
    rng = np.random.default_rng(0)
    for name, n, K, act in (("DG", 12000, 50, 0.03), ("CA3", 2640, 12, 0.1)):
        D = np.zeros((U, n))
        src = np.stack([rng.choice(X.shape[1], K, replace=False) for _ in range(n)])
        D = X[:, src].sum(2)
        for noise in (0, 1, 2, 4):
            Z = D + noise * D.std(1, keepdims=True) * rng.standard_normal(D.shape) + 1e-6 * rng.random(D.shape)
            A = (Z >= np.quantile(Z, 1 - act, axis=1, keepdims=True)).astype(float)
            print(f"  {name} K {K} top {act:.0%}, noise {noise} SD: LOO {loo_acc(A, y, P):.2f}")
