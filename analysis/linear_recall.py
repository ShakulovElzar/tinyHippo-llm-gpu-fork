#!/usr/bin/env python3
"""WORKLOG 106: recall without spiking noise. The question code goes through the learned weight changes (w - 1) and is matched to the EC LV
sleep template of each fact. Upper bound for the spiking cortex. Usage: linear_recall.py WIN_A,WIN_B RUN.h5 PROBES.json [RUN.h5 PROBES.json ...]"""
import json, os, sys
import h5py, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from score_reinstate import counts, match
win = tuple(float(v) for v in sys.argv[1].split(","))
for p, q in zip(sys.argv[2::2], sys.argv[3::2]):
    q = json.load(open(q)); l = np.array(q["labels"]); R = []
    with h5py.File(p) as f:
        P = int(f.attrs["n_patterns"]); U = int(f["lii_lv"].attrs["learn_until"]); y = np.asarray(f.attrs["epoch_pattern"])[:U]
        A = counts(f, "ec_lv", win)[:U]; T = np.stack([A[y == k].mean(0) for k in range(P)]); n = A.shape[1]
        i = f["lii_lv/pre_gid"][:].astype(int) - int(f["ec_lii"].attrs["gid_first"]); j = f["lii_lv/post_gid"][:].astype(int) - int(f["ec_lv"].attrs["gid_first"])
        W = f["epoch_weights/lii_lv_M"]; Q = np.zeros((len(l), int(f["ec_lii"].attrs["n_cells"])))
        for a, c in enumerate(q["codes"]): Q[a, c] = 1
        for r in (1, 2, 4, 8):
            if r * P > len(W): continue
            d = W[r * P - 1].astype(float) - 1
            D = np.stack([np.bincount(j, d * x[i], n) for x in Q]); a = match(D, T).argmax(1)
            R.append(f"{r}: {np.mean(a[l >= 0] == l[l >= 0]):.2f}")
    print(f"{os.path.basename(p)} F {P}, template {win}: linear recall after rounds " + " | ".join(R))
