#!/usr/bin/env python3
"""WORKLOG §93: does the fact code alone select a set of CA3 SUP cells in wake? No slot labels are used.
Own set of fact p = the n_own cells with the largest (mean count on p - mean count on the other facts) in the odd presentations;
contrast = mean count of the own set / mean count of the other cells, on the even presentations of p (held out).
Null: the same with the own set of another fact. --early (WORKLOG §96): CA3 counts of 0-30 ms, own set = 264 cells (10%).
Usage: ca3_index.py [--early] RUN.h5 ..."""
import os, sys
import h5py, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from score_reinstate import counts
from decode_identity import loo_acc
early = sys.argv[1] == "--early"
for path in sys.argv[1 + early:]:
    with h5py.File(path) as f:
        P, U = int(f.attrs["n_patterns"]), int(f["lii_lv"].attrs["learn_until"])
        y = np.asarray(f.attrs["epoch_pattern"])[:U]
        Z = {k: counts(f, k, (0, 30) if early and k == "ca3_sup" else (0, 120))[:U] for k in ("ec_lii", "ca3_sup", "ca1_pyr")}
    C = Z["ca3_sup"]; n = C.shape[1]; n_own = 264 if early else n // P
    rep = np.arange(U) // P
    m = lambda p, h: C[(y == p) & (rep % 2 == h)].mean(0)
    sets = [np.argsort(-(m(p, 1) - np.mean([m(q, 1) for q in range(P) if q != p], 0)), kind="stable")[:n_own] for p in range(P)]
    def con(p, q):
        own = np.zeros(n, bool); own[sets[q]] = True
        a = m(p, 0); return a[own].mean() / max(a[~own].mean(), 1e-9)
    own = [con(p, p) for p in range(P)]; null = [con(p, q) for p in range(P) for q in range(P) if q != p]
    print(f"{os.path.basename(path)}  F {P} chance {1 / P:.2f} | wake LOO " + ", ".join(f"{k} {loo_acc(v, y, P):.2f}" for k, v in Z.items())
          + f" | CA3 {C.mean():.2f} sp/cell, active {(C > 0).mean():.2f} | held-out contrast own set {np.mean(own):.2f} (min {min(own):.2f}), set of another fact {np.mean(null):.2f}")
