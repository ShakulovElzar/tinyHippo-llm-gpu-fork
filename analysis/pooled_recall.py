#!/usr/bin/env python3
"""WORKLOG 106: recall when the answers to K presentations of the same question are added up (cortex_probe.py --repeats 8).
Usage: pooled_recall.py WIN_A,WIN_B RUN_q.h5 ..."""
import os, sys
import h5py, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from score_reinstate import counts, match
win = tuple(float(v) for v in sys.argv[1].split(",")); M = {}
for p in sys.argv[2:]:
    with h5py.File(p) as f:
        U, P = int(f["lii_lv"].attrs["learn_until"]), int(f.attrs["n_patterns"]); y = np.asarray(f.attrs["epoch_pattern"])
        W = [w.split(":")[0] for w in f["lii_lv"].attrs["arms"].split(",")]; arm = f["lii_lv/arm_of_epoch"][:]
        pr, lab = f["ec_cue_codes/probe_of_epoch"][:], f["ec_cue_codes/label"][:]; A, B = counts(f, "ec_lv", win), counts(f, "ec_lv", (0, 120))
    T = np.stack([A[:U][y[:U] == k].mean(0) for k in range(P)]); o = []
    nq = int(np.sum(arm == 0)) // 8                      # questions per round; probe ids run over all 8 repeats
    for k, w in enumerate(W):
        te = np.flatnonzero((arm == k) & (pr >= 0)); Z = B[te].reshape(8, nq, -1); l = lab[pr[te]].reshape(8, nq)[0]; r = []
        for K in (1, 2, 4, 8):
            v = [np.mean((match(Z[s:s + K].sum(0), T).argmax(1) == l)[l >= 0]) for s in range(0, 8, K)]; r.append(np.mean(v))
        M.setdefault(w, []).append(r); o.append(f"{w} " + "/".join(f"{x:.2f}" for x in r))
    print(f"{os.path.basename(p)} F {P}: presentations 1/2/4/8 | " + " | ".join(o))
if len(sys.argv) > 3: print("mean | " + " | ".join(f"{w} " + "/".join(f"{x:.2f}" for x in np.mean(v, 0)) for w, v in M.items()))
