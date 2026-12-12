#!/usr/bin/env python3
"""Plan task 5.2 / 5.3, offline check on runs with 8 sleep rounds (no new simulation). Linear drive, no spiking EC LV: an upper estimate.
5.2: the recorded sleep events (EC LII, EC LV counts) are put in a new order and the covariance rule of LIILVHook.learn is run on them.
     Night 1: facts A (half of the facts), 4 events each. Night 2: facts B, 4 events each, with or without 4 more events of A.
     Recall@1 of the A questions among all facts, after night 1 and after night 2. Averaged over random splits A / B.
     x4: night 2 has the B events 4 times over (more interference). Limit: events are fixed, so the network state does not depend on the order.
5.3: --pairs i,j: the spiking answers (arm M) to the questions of facts i and j: how many go to the own fact, the partner, another fact.
Usage: forget_offline.py [--pairs 7,9] RUN.h5 ..."""
import os, sys
import h5py, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from score_reinstate import counts, match, unit
args = sys.argv[1:]; pair = None
if args[0] == "--pairs":
    pair, args = [int(v) for v in args[1].split(",")], args[2:]
for path in args:
    with h5py.File(path) as f:
        g = f["lii_lv"]; a = g.attrs; U, L, eta = int(a["learn_until"]), int(a["lesion_at"]), float(a["eta"]); P = int(f.attrs["n_patterns"])
        y = np.asarray(f.attrs["epoch_pattern"]); X, V = counts(f, "ec_lii", tuple(a["win_pre"])), counts(f, "ec_lv", tuple(a["win_post"]))
        Q, B = counts(f, "ec_lii", (0, 120)), counts(f, "ec_lv", (0, 120))
        i = g["pre_gid"][:] - int(f["ec_lii"].attrs["gid_first"]); j = g["post_gid"][:] - int(f["ec_lv"].attrs["gid_first"])
        arm, pr, lab = g["arm_of_epoch"][:], f["ec_cue_codes/probe_of_epoch"][:], f["ec_cue_codes/label"][:]
    name = os.path.basename(path)
    te = np.flatnonzero((np.arange(len(y)) >= L) & (arm == 0) & (pr >= 0)); l = lab[pr[te]]; q = l >= 0
    T0 = np.stack([V[:U][y[:U] == p].mean(0) for p in range(P)]); T = unit(T0 - T0.mean(0))
    if pair:
        S = match(B[te], T0); pred = S.argmax(1)
        for p, r in (pair, pair[::-1]):
            m = l == p; print(f"{name} fact {p}: own {np.sum(pred[m] == p)}, partner {r} {np.sum(pred[m] == r)}, other {np.sum((pred[m] != p) & (pred[m] != r))}; own - partner corr {np.mean(S[m, p] - S[m, r]):+.3f}")
    def learn(st, ev):
        w, mx, my = st
        for e in ev:
            if mx is None: mx, my = X[e].copy(), V[e].copy()
            ex, ey = X[e] - mx, V[e] - my
            w = np.clip(w + eta * (ex - ex.mean())[i] * (ey - ey.mean())[j], 0.1, 1.9)
            mx, my = mx + 0.1 * (X[e] - mx), my + 0.1 * (V[e] - my)
        return w, mx, my
    def rec(w, A):
        D = np.stack([np.bincount(j, (w - 1) * Q[t][i], V.shape[1]) for t in te])
        S = unit(D - D[~q].mean(0)) @ T.T; m = np.isin(l, A)
        return np.mean(S[m].argmax(1) == l[m])
    ep = [np.flatnonzero(y[:U] == p) for p in range(P)]; res = []
    for k in range(3):
        o = np.random.default_rng(k).permutation(P); A, Bf = o[:P // 2], o[P // 2:]
        n1 = learn((np.ones(len(i)), None, None), [ep[p][r] for r in range(4) for p in A])
        noA = learn(n1, [ep[p][r] for r in range(4) for p in Bf])
        noA4 = learn(noA, [ep[p][r] for _ in range(3) for r in range(4) for p in Bf])
        remA = learn(n1, [ep[p][r] for r in range(4, 8) for p in np.concatenate([A, Bf])])
        res.append([rec(w[0], A) for w in (n1, noA, noA4, remA)])
    r = np.mean(res, 0)
    print(f"{name} recall of A: after night 1 {r[0]:.2f} | night 2 without A {r[1]:.2f} | without A, B x4 {r[2]:.2f} | with A {r[3]:.2f}", flush=True)
