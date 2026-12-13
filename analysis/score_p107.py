#!/usr/bin/env python3
"""WORKLOG 107: recall@1 (own answers, one presentation) per learning rate. Usage: score_p107.py ETA,ETA,... SEED,SEED,...  (first rate = control)"""
import os, sys
from itertools import product
import h5py, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from score_reinstate import counts, match


def recall(path):
    with h5py.File(path) as f:
        U, P = int(f["lii_lv"].attrs["learn_until"]), int(f.attrs["n_patterns"]); y = f.attrs["epoch_pattern"]
        W = [w.split(":")[0] for w in f["lii_lv"].attrs["arms"].split(",")]; arm = f["lii_lv/arm_of_epoch"][:]
        pr, lab = f["ec_cue_codes/probe_of_epoch"][:], f["ec_cue_codes/label"][:]; A, B = counts(f, "ec_lv", (30, 50)), counts(f, "ec_lv", (0, 120))
    T = np.stack([A[:U][y[:U] == p].mean(0) for p in range(P)]); r = {}
    for k, w in enumerate(W):
        te = np.flatnonzero(arm == k); l = lab[pr[te]]; a = match(B[te], T).argmax(1)[l >= 0]; l = l[l >= 0]
        own, par = np.mean(a == l), np.mean(a == l // 2 * 2 + 1 - l % 2); r[w] = own, own / max(own + par, 1e-9)
    return r


def sf(d): return np.mean([abs((d * np.array(q)).mean()) >= abs(d.mean()) - 1e-12 for q in product([1, -1], repeat=len(d))])
E, S = sys.argv[1].split(","), sys.argv[2].split(",")
R = {e: [recall(f"out/em/p107_e{e}_s{s}_q.h5") for s in S] for e in E}
for e in E:
    print(f"eta {e}: recall M " + " ".join(f"{s} {r['M'][0]:.3f}" for s, r in zip(S, R[e])) + " | mean " + ", ".join(f"{w} {np.mean([r[w][0] for r in R[e]]):.4f}" for w in ("D1", "D2", "D4", "M", "N")) +
          f" | share of the pair M {np.mean([r['M'][1] for r in R[e]]):.3f}")
for e in E[1:]:
    for k, n in ((0, "recall"), (1, "share")):
        d = np.array([a["M"][k] - b["M"][k] for a, b in zip(R[e], R[E[0]])]); print(f"eta {e} - {E[0]}, {n} M: {d.mean():+.3f}, positive {np.sum(d > 0)}/{len(d)}, sign-flip p {sf(d):.4f}")
        if len(d) == 8: print(f"   without the first two seeds: {d[2:].mean():+.3f}, positive {np.sum(d[2:] > 0)}/6, p {sf(d[2:]):.4f}")
