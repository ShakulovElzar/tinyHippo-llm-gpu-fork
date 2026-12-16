#!/usr/bin/env python3
"""CA1 regime in wake, slot-free runs (§134, §137, §142): wake LOO decoding of the fact from CA1 PYR and CA3 SUP counts (0-120 ms
of each wake block before learn_until), share of active cells and spikes per cell. Reproduces the CA1 columns of §134 and §137.
Usage: ca1_regime.py [--win A,B] RUN.h5 ..."""
import os, sys
import h5py, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from score_reinstate import counts
from decode_identity import loo_acc
args = sys.argv[1:]; W = (0, 120)
if args[0] == "--win": W, args = tuple(float(v) for v in args[1].split(",")), args[2:]   # WORKLOG 144: first CA1 wave
for path in args:
    with h5py.File(path) as f:
        P, U = int(f.attrs["n_patterns"]), int(f["lii_lv"].attrs["learn_until"])
        y = np.asarray(f.attrs["epoch_pattern"])[:U]
        C1, C3 = counts(f, "ca1_pyr", W)[:U], counts(f, "ca3_sup", W)[:U]
    print(f"{os.path.basename(path)} F {P}: CA1 decoding {loo_acc(C1, y, P):.2f}, active {(C1 > 0).mean():.2f}, spikes/cell {C1.mean():.2f}"
          f" | CA3 SUP decoding {loo_acc(C3, y, P):.2f}, active {(C3 > 0).mean():.2f}")
