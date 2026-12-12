#!/usr/bin/env python3
"""WORKLOG §88 diagnosis (exploratory): ring (R) vs codes (K), stage by stage. Usage: diag_codes.py PREFIX SEED [...]
own/other = correlation over cells of pattern means (centred over patterns) for the same / another pattern."""
import os, sys
import h5py, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from score_reinstate import counts, unit, match
pre, seeds = sys.argv[1], sys.argv[2:]
H = ["LII s-w own", "LV s-w own", "LV s-w other", "CA1 s-w own", "CA3 s-w own", "acc wakeT", "acc sleepT", "N sleepT",
     "drive(wake x)", "drive(sleep x)", "drive(cue x)", "home share wake", "home share sleep", "wakecells in sleep"]
for a in "RK":
    rows = []
    for s in seeds:
        with h5py.File(f"out/em/{pre}_{a}_s{s}.h5") as f:
            y = np.asarray(f.attrs["epoch_pattern"]); P = int(f.attrs["n_patterns"])
            g = f["lii_lv"]; U, L = int(g.attrs["learn_until"]), int(g.attrs["lesion_at"])
            arm, fr = g["arm_of_epoch"][:], f["cue/frac"][:]
            X, V, V2 = counts(f, "ec_lii", (0, 120)), counts(f, "ec_lv", (30, 50)), counts(f, "ec_lv", (0, 120))
            C1, C3 = counts(f, "ca1_pyr", (0, 120)), counts(f, "ca3_sup", (0, 120))
            i = g["pre_gid"][:] - int(f["ec_lii"].attrs["gid_first"]); j = g["post_gid"][:] - int(f["ec_lv"].attrs["gid_first"])
            w = g["w_M"][:].astype(float) - 1; hg = f["ec_lii/home_group"][:] % P
        tm, sl = np.arange(U, L), np.arange(U)
        mean = lambda Z, t: np.stack([Z[t][y[t] == p].mean(0) for p in range(P)])
        cc = lambda A, B: unit(A - A.mean(0)) @ unit(B - B.mean(0)).T
        own = lambda M: float(np.diag(M).mean()); oth = lambda M: float(M[~np.eye(P, dtype=bool)].mean())
        Tw, Ts = mean(V, tm), mean(V, sl)
        te = lambda k: np.flatnonzero((np.arange(len(y)) >= L) & (arm == k) & (fr > 0))
        acc = lambda k, T: float(np.mean(match(V2[te(k)], T).argmax(1) == y[te(k)]))
        dr = lambda x: np.stack([np.bincount(j, w * x[p][i], V.shape[1]) for p in range(P)])
        xw, xs, xc = mean(X, tm), mean(X, sl), mean(X, te(0))
        sh = lambda x: np.mean([x[p][hg == p].sum() / x[p].sum() for p in range(P)])
        rows.append([own(cc(xs, xw)), own(cc(Ts, Tw)), oth(cc(Ts, Tw)), own(cc(mean(C1, sl), mean(C1, tm))),
                     own(cc(mean(C3, sl), mean(C3, tm))), acc(0, Tw), acc(0, Ts), acc(1, Ts), own(cc(dr(xw), Ts)),
                     own(cc(dr(xs), Ts)), own(cc(dr(xc), Ts)), sh(xw), sh(xs),
                     np.mean([(xs[p][xw[p] > 0] > 0).mean() for p in range(P)])])
    r = np.array(rows)
    print(a); [print(f"  {h:20s} {r[:, n].mean():+.2f}   {np.round(r[:, n], 2)}") for n, h in enumerate(H)]
