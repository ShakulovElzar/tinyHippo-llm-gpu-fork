#!/usr/bin/env python3
"""WORKLOG 106: where in time and in which stage the replayed fact can be decoded. Leave-one-out decoding per window, first R rounds only
(so that runs with a different number of rounds are comparable). Usage: sleep_loo_windows.py ROUNDS RUN.h5 ..."""
import os, sys
import h5py, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from score_reinstate import counts
from decode_identity import loo_acc
R = int(sys.argv[1])
for p in sys.argv[2:]:
    with h5py.File(p) as f:
        P = int(f.attrs["n_patterns"]); y = np.asarray(f.attrs["epoch_pattern"])[:R * P]
        print(f"{os.path.basename(p)}  F {P}  G {int(f.attrs['n_groups'])}  rounds {R}  chance {1 / P:.2f}")
        for n, k in (("CA3", "ca3_sup"), ("CA1", "ca1_pyr"), ("EC LII", "ec_lii"), ("EC LV", "ec_lv")):
            o = []
            for w in ((0, 10), (10, 30), (30, 50), (50, 70), (70, 120), (0, 120)):
                Z = counts(f, k, w)[:R * P]; o.append(f"{w[0]}-{w[1]}: {loo_acc(Z, y, P):.2f} ({Z.mean():.2f})")
            print(f"  {n:6s} " + " | ".join(o))
