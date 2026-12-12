#!/usr/bin/env python3
"""WORKLOG §84 diagnosis (exploratory, no new runs): where do random codes lose memory against the ring?
EC LII overlap between patterns (wake blocks U..L) and the learned matrix read linearly: drive d_p = (w_M - 1) x_p per EC LV
cell, correlated with the EC LV templates; own minus other. x_p = mean EC LII count of pattern p, wake (full input)."""
import sys, os
import h5py, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from score_reinstate import counts, unit
for a in "RK":
    for s in (606, 707, 808, 909):
        with h5py.File(f"out/em/p84cpu_{a}_s{s}.h5") as f:
            y = np.asarray(f.attrs["epoch_pattern"]); P = int(f.attrs["n_patterns"])
            U, L = int(f["lii_lv"].attrs["learn_until"]), int(f["lii_lv"].attrs["lesion_at"])
            X, A = counts(f, "ec_lii", (0, 120)), counts(f, "ec_lv", (30, 50))
            pre = f["lii_lv/pre_gid"][:] - int(f["ec_lii"].attrs["gid_first"])
            post = f["lii_lv/post_gid"][:] - int(f["ec_lv"].attrs["gid_first"])
            w = f["lii_lv/w_M"][:].astype(float) - 1
        tm = np.arange(U, L)
        x = np.stack([X[tm][y[tm] == p].mean(0) for p in range(P)])
        sl = np.stack([X[:U][y[:U] == p].mean(0) for p in range(P)])
        T = np.stack([A[tm][y[tm] == p].mean(0) for p in range(P)])
        off = ~np.eye(P, dtype=bool)
        cos = lambda v: (v @ v.T / np.outer(np.linalg.norm(v, axis=1), np.linalg.norm(v, axis=1)))
        D = np.stack([np.bincount(post, w * x[p][pre], A.shape[1]) for p in range(P)])
        C = unit(D - D.mean(0)) @ unit(T - T.mean(0)).T
        sw = unit(sl) @ unit(x).T
        print(f"{a} {s}: EC LII cos between patterns wake {cos(x)[off].mean():.2f} sleep {cos(sl)[off].mean():.2f} | "
              f"sleep-wake r own {np.diag(sw).mean():.2f} other {sw[off].mean():+.2f} | spikes/event wake {X[tm].sum(1).mean():.0f} "
              f"sleep {X[:U].sum(1).mean():.0f} | mean|w-1| {np.abs(w).mean():.4f} | learned drive r own {np.diag(C).mean():+.2f} "
              f"other {C[off].mean():+.2f} | drive size {np.abs(D - D.mean(0)).mean():.3f}")
