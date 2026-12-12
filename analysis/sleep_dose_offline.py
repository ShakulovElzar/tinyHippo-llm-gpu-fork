#!/usr/bin/env python3
"""WORKLOG task 5.1, offline check before the test: recall of the real question spikes (EC LII 0-120 ms, arm M blocks) through the
EC LII -> EC LV weights saved after r rounds of sleep. Linear drive, sleep templates of all 8 rounds, centred on the off-topic
questions. No spiking EC LV, so this is an upper estimate. Usage: RUN.h5 ... (runs with --save-epoch-weights)"""
import os, sys
import h5py, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from score_reinstate import counts, unit
for path in sys.argv[1:]:
    with h5py.File(path) as f:
        g = f["lii_lv"]; U, L = int(g.attrs["learn_until"]), int(g.attrs["lesion_at"]); P = int(f.attrs["n_patterns"]); y = np.asarray(f.attrs["epoch_pattern"])
        X, V = counts(f, "ec_lii", (0, 120)), counts(f, "ec_lv", (30, 50))
        i = g["pre_gid"][:] - int(f["ec_lii"].attrs["gid_first"]); j = g["post_gid"][:] - int(f["ec_lv"].attrs["gid_first"])
        W = f["epoch_weights/lii_lv_M"]; arm, pr, lab = g["arm_of_epoch"][:], f["ec_cue_codes/probe_of_epoch"][:], f["ec_cue_codes/label"][:]
        te = np.flatnonzero((np.arange(len(y)) >= L) & (arm == 0) & (pr >= 0)); l = lab[pr[te]]; q = l >= 0
        T = np.stack([V[:U][y[:U] == p].mean(0) for p in range(P)]); T = unit(T - T.mean(0)); out = []
        for r in range(0, U // P + 1):
            w = (np.asarray(W[r * P - 1], float) if r else np.ones(len(i))) - 1
            D = np.stack([np.bincount(j, w * X[t][i], V.shape[1]) for t in te])
            S = unit(D - D[~q].mean(0)) @ T.T
            out.append(f"{r}: {np.mean(S[q].argmax(1) == l[q]):.2f} (|dw| {np.abs(w).mean():.3f})")
    print(os.path.basename(path), "recall after r rounds |", "  ".join(out))
