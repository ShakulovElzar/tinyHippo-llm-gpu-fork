#!/usr/bin/env python3
"""WORKLOG 130 B: does a layer separate similar facts (0-1, 2-3, ...)? Decoding, active share, and S = r(fact, partner) / r(fact, itself)
between the mean patterns of the odd and the even blocks. Usage: dg_separation.py RUN.h5 ..."""
import os, sys
import h5py, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from score_reinstate import counts
from decode_identity import loo_acc
for path in sys.argv[1:]:
    with h5py.File(path) as f:
        P, U = int(f.attrs["n_patterns"]), int(f["lii_lv"].attrs["learn_until"]); y = np.asarray(f.attrs["epoch_pattern"])[:U]; rep = np.arange(U) // P
        print(os.path.basename(path), f"F {P}")
        for k, w in (("ec_lii", (0, 120)), ("dg_gc", (0, 120)), ("ca3_sup", (0, 120)), ("ca3_sup", (0, 30)), ("ca1_pyr", (0, 120))):
            C = counts(f, k, w)[:U]; m = [np.stack([C[(y == p) & (rep % 2 == h)].mean(0) for p in range(P)]) for h in (0, 1)]
            m = [v - v.mean(0) for v in m]                      # what all facts share is removed
            R = np.array([[np.corrcoef(m[0][a], m[1][b])[0, 1] for b in range(P)] for a in range(P)])
            own = np.diag(R).mean(); par = np.mean([R[a, a // 2 * 2 + 1 - a % 2] for a in range(P)])
            print(f"  {k} {w[0]}-{w[1]} ms: decoding {loo_acc(C, y, P):.2f} | active {(C > 0).mean():.3f} | r own {own:+.3f}, partner {par:+.3f}, S {par / own if own > .02 else float('nan'):.2f}")
