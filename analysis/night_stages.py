#!/usr/bin/env python3
"""WORKLOG §147: where a slot-free night loses the fact. Sleep blocks only (epochs < sleep_until).
Per stage (CA3 SUP, CA1, EC LII, EC LV): active share and spikes per cell in 0-30 and 0-120 ms after the event start.
EC LII: rate in the fact's own code vs the other facts' codes vs no code (the learned path must light the own code).
Usage: night_stages.py NIGHT.h5 ..."""
import os, sys
import h5py, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from score_reinstate import counts

for path in sys.argv[1:]:
    with h5py.File(path) as f:
        P, U = int(f.attrs["n_patterns"]), int(f["lii_lv"].attrs["sleep_until"])
        y = np.asarray(f.attrs["epoch_pattern"])[:U]
        n = int(f["ec_lii"].attrs["n_cells"]); code = np.zeros((P, n), bool)
        for p in range(P): code[p, f[f"ec_codes/{p}"][:]] = True
        st = {k: (counts(f, k, (0, 30))[:U], counts(f, k, (0, 120))[:U]) for k in ("ca3_sup", "ca1_pyr", "ec_lii", "ec_lv")}
    print(os.path.basename(path) + ": " + "; ".join(
        f"{k} active {(a > 0).mean():.2f}/{(b > 0).mean():.2f} sp/cell {b.mean():.2f}" for k, (a, b) in st.items()) + " (0-30/0-120 ms)")
    X = st["ec_lii"][1]
    own = np.mean([X[y == p][:, code[p]].mean() for p in range(P)])
    oth = np.mean([X[y == p][:, code[[q for q in range(P) if q != p]].any(0) & ~code[p]].mean() for p in range(P)])
    print(f"  EC LII spikes/cell in the own code {own:.3f}, other codes {oth:.3f}, no code {X[:, ~code.any(0)].mean():.3f}")
