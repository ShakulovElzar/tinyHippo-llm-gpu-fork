#!/usr/bin/env python3
"""WORKLOG §90: leave-one-out decoding of the replayed fact from the sleep blocks, per stage. Usage: sleep_loo.py RUN.h5 ..."""
import os, sys
import h5py, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from score_reinstate import counts
from decode_identity import loo_acc
for p in sys.argv[1:]:
    with h5py.File(p) as f:
        P, U = int(f.attrs["n_patterns"]), int(f["lii_lv"].attrs["learn_until"])
        y = np.asarray(f.attrs["epoch_pattern"])[:U]
        out = []
        for n, k, w in (("CA3", "ca3_sup", (0, 120)), ("CA1", "ca1_pyr", (0, 120)), ("EC LII", "ec_lii", (0, 120)), ("EC LV", "ec_lv", (30, 50))):
            Z = counts(f, k, w)[:U]
            out.append(f"{n} {loo_acc(Z, y, P):.2f} ({Z.sum(1).mean() / Z.shape[1]:.2f} sp/cell)")
        print(f"{os.path.basename(p)}  F {P}  G {int(f.attrs['n_groups'])}  chance {1 / P:.2f} | " + " | ".join(out))
