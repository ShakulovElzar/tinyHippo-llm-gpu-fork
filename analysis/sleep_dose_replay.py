#!/usr/bin/env python3
"""Plan task 5.1, offline check for runs without --save-epoch-weights: replays the covariance rule of LIILVHook.learn (_cov_step) on the
saved sleep spikes, checks the final weights against the saved w_M, and scores the question spikes (EC LII 0-120 ms, arm M) through the
weights after r rounds. Linear drive, no spiking EC LV: an upper estimate. Sleep templates of all rounds, centred on the off-topic questions.
Usage: RUN.h5 ..."""
import os, sys
import h5py, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from score_reinstate import counts, unit
for path in sys.argv[1:]:
    with h5py.File(path) as f:
        g = f["lii_lv"]; a = g.attrs; U, L, eta = int(a["learn_until"]), int(a["lesion_at"]), float(a["eta"]); P = int(f.attrs["n_patterns"])
        y = np.asarray(f.attrs["epoch_pattern"]); X, V = counts(f, "ec_lii", tuple(a["win_pre"])), counts(f, "ec_lv", tuple(a["win_post"]))
        Q = counts(f, "ec_lii", (0, 120)); w_M = g["w_M"][:]
        i = g["pre_gid"][:] - int(f["ec_lii"].attrs["gid_first"]); j = g["post_gid"][:] - int(f["ec_lv"].attrs["gid_first"])
        arm, pr, lab = g["arm_of_epoch"][:], f["ec_cue_codes/probe_of_epoch"][:], f["ec_cue_codes/label"][:]
    te = np.flatnonzero((np.arange(len(y)) >= L) & (arm == 0) & (pr >= 0)); l = lab[pr[te]]; q = l >= 0
    T = np.stack([V[:U][y[:U] == p].mean(0) for p in range(P)]); T = unit(T - T.mean(0))
    w, mx, my, out = np.ones(len(i)), X[0].copy(), V[0].copy(), []
    for e in range(U + 1):
        if e % P == 0:
            D = np.stack([np.bincount(j, (w - 1) * Q[t][i], V.shape[1]) for t in te])
            S = unit(D - D[~q].mean(0)) @ T.T
            out.append(f"{e // P}: {np.mean(S[q].argmax(1) == l[q]):.2f} (|dw| {np.abs(w - 1).mean():.3f})")
        if e < U:
            ex, ey = X[e] - mx, V[e] - my
            ex, ey = ex - ex.mean(), ey - ey.mean()
            w = np.clip(w + eta * ex[i] * ey[j], 0.1, 1.9)
            mx += 0.1 * (X[e] - mx); my += 0.1 * (V[e] - my)
    print(os.path.basename(path), f"max |w - w_M| {np.abs(w - w_M).max():.4f} |", "  ".join(out), flush=True)
