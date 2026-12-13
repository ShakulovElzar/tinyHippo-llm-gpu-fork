#!/usr/bin/env python3
"""WORKLOG 103, offline check of the 5.2 design on runs with 8 sleep rounds (no new simulation, linear, no spiking EC LV).
Night 1: facts A (half of them A1, half A2), n1 rounds. Night 2: n2 rounds of the new facts B and A1. Recall of A1 and of A2 before and
after night 2, among all facts, questions asked through the weights. Events are drawn from the recorded ones of that fact.
For a run whose questions are in a second file (cortex_probe.py): LEARNED.h5,QUESTIONS.h5.  Usage: forget_design.py RUN.h5 ..."""
import os, sys
import h5py, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from score_reinstate import counts, unit
for path in sys.argv[1:]:
    path, _, qpath = path.partition(",")
    with h5py.File(path) as f:
        g = f["lii_lv"]; a = g.attrs; U, eta = int(a["learn_until"]), float(a["eta"]); P = int(f.attrs["n_patterns"])
        y = np.asarray(f.attrs["epoch_pattern"]); X, V = counts(f, "ec_lii", tuple(a["win_pre"])), counts(f, "ec_lv", tuple(a["win_post"]))
        i = g["pre_gid"][:] - int(f["ec_lii"].attrs["gid_first"]); j = g["post_gid"][:] - int(f["ec_lv"].attrs["gid_first"])
    with h5py.File(qpath or path) as f:
        Q = counts(f, "ec_lii", (0, 120)); pr, lab = f["ec_cue_codes/probe_of_epoch"][:], f["ec_cue_codes/label"][:]
    te = np.flatnonzero(pr >= 0); l = lab[pr[te]]; q = l >= 0      # both arms: more input noise samples of each question
    T0 = np.stack([V[:U][y[:U] == p].mean(0) for p in range(P)]); T = unit(T0 - T0.mean(0))
    ep = [np.flatnonzero(y[:U] == p) for p in range(P)]
    def learn(st, ev):
        w, mx, my = st
        for e in ev:
            if mx is None: mx, my = X[e].copy(), V[e].copy()
            ex, ey = X[e] - mx, V[e] - my
            w = np.clip(w + eta * (ex - ex.mean())[i] * (ey - ey.mean())[j], 0.1, 1.9)
            mx, my = mx + 0.1 * (X[e] - mx), my + 0.1 * (V[e] - my)
        return w, mx, my
    def rec(w, sets):
        D = np.stack([np.bincount(j, (w - 1) * Q[t][i], V.shape[1]) for t in te])
        ok = (unit(D - D[~q].mean(0)) @ T.T).argmax(1) == l
        return [np.mean(ok[np.isin(l, s)]) for s in sets]
    for n1, n2 in ((2, 10), (4, 10), (4, 20), (10, 10), (10, 20)) if qpath else ((5, 10), (5, 20), (8, 20), (10, 20)):
        R = []
        for k in range(3 if qpath else 6):
            r = np.random.default_rng(k); o = r.permutation(P); A1, A2, Bf = o[:3], o[3:6], o[6:]
            pick = lambda facts, n: [r.choice(ep[p]) for _ in range(n) for p in r.permutation(facts)]
            w1 = learn((np.ones(len(i)), None, None), pick(np.r_[A1, A2], n1)); w2 = learn(w1, pick(np.r_[A1, Bf], n2))
            R.append(rec(w1[0], (A1, A2)) + rec(w2[0], (A1, A2, Bf)))
        m = np.mean(R, 0)
        print(f"{os.path.basename(path)} night 1 {n1} rounds, night 2 {n2}: A1 (replayed) {m[0]:.2f} -> {m[2]:.2f} | A2 (not) {m[1]:.2f} -> {m[3]:.2f} | B {m[4]:.2f} | "
              f"effect {(m[2] - m[0]) - (m[3] - m[1]):+.2f}", flush=True)
