#!/usr/bin/env python3
"""WORKLOG §89 diagnosis on the calibration seed: which stage loses the fact. Usage: diag_p89.py RUN.h5"""
import os, sys
import h5py, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from score_reinstate import counts, unit, match
from decode_identity import loo_acc
with h5py.File(sys.argv[1]) as f:
    y = np.asarray(f.attrs["epoch_pattern"]); P = int(f.attrs["n_patterns"]); g = f["lii_lv"]
    U, L = int(g.attrs["learn_until"]), int(g.attrs["lesion_at"]); arm = g["arm_of_epoch"][:]
    print("n_groups", f.attrs["n_groups"], "P", P, "U", U, "L", L, "blocks", len(y))
    X, V, V2 = counts(f, "ec_lii", (0, 120)), counts(f, "ec_lv", (30, 50)), counts(f, "ec_lv", (0, 120))
    C1, C3 = counts(f, "ca1_pyr", (0, 120)), counts(f, "ca3_sup", (0, 120))
    i = g["pre_gid"][:] - int(f["ec_lii"].attrs["gid_first"]); j = g["post_gid"][:] - int(f["ec_lv"].attrs["gid_first"])
    w = g["w_M"][:].astype(float) - 1; hg = f["ec_lii/home_group"][:] % P
    pr, lab = f["ec_cue_codes/probe_of_epoch"][:], f["ec_cue_codes/label"][:]
    codes = [f[f"ec_codes/{p}"][:] for p in range(P)]
sl, tm = np.arange(U), np.arange(U, L)
mean = lambda Z, t: np.stack([Z[t][y[t] == p].mean(0) for p in range(P)])
cc = lambda A, B: unit(A - A.mean(0)) @ unit(B - B.mean(0)).T
for n, Z in (("CA3", C3), ("CA1", C1), ("EC LII", X), ("EC LV", V)):
    print(f"{n}: sleep LOO {loo_acc(Z[sl], y[sl], P):.2f}, wake LOO {loo_acc(Z[tm], y[tm], P):.2f}, cells active sleep {(Z[sl] > 0).mean():.3f} wake {(Z[tm] > 0).mean():.3f}, sleep-wake own r {np.diag(cc(mean(Z, sl), mean(Z, tm))).mean():+.2f}")
xs = mean(X, sl); T = mean(V, sl)
print("home cells per fact", np.bincount(hg, minlength=P).tolist())
H = np.stack([[xs[p][hg == q].mean() for q in range(P)] for p in range(P)]); print("sleep EC LII spikes per home cell, fact replayed (row) x home (col)\n", H.round(2))
te = np.flatnonzero((np.arange(len(y)) >= L) & (arm == 0) & (pr >= 0)); l = lab[pr[te]]; q = l >= 0
dr = lambda x: np.bincount(j, w * x[i], V.shape[1])
Dw = np.stack([dr(v) for v in X[te]]); Dc = np.stack([dr(v) for v in mean(X, tm)])
print("w: mean|dw|", np.abs(w).mean().round(4), "at +0.9", (w > .89).mean().round(4), "at -0.9", (w < -.89).mean().round(4))
print("linear drive -> sleep template: probe recall", np.mean(cc(Dw[q], T).argmax(1) == l[q]).round(2), " wake x", np.mean(cc(Dc, T).argmax(1) == np.arange(P)), " sleep x", np.mean(cc(np.stack([dr(v) for v in xs]), T).argmax(1) == np.arange(P)))
S = match(V2[te], T); a = S.argmax(1)
print("answers (true:answer)", " ".join(f"{t}:{u}" for t, u in zip(l, a)))
print("rank of true fact (0 best), mean", np.mean([(S[k] > S[k, l[k]]).sum() for k in np.flatnonzero(q)]).round(2), "chance", (P - 1) / 2)
