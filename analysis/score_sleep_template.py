#!/usr/bin/env python3
"""WORKLOG §88: the §67 match with two references. wake = EC LV 30-50 ms in the wake blocks U..L (§67-§88 rule);
sleep = EC LV 30-50 ms in the sleep blocks < U (the activity that taught the synapses). Cue fractions > 0, centred per
fraction as score_reinstate. shifted = answers p - 1 (what arm S was taught). Usage: RUN.h5 [...]"""
import os, sys
import h5py, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from score_reinstate import counts, match, signflip
D = {}
for path in sys.argv[1:]:
    with h5py.File(path) as f:
        y, P, g = np.asarray(f.attrs["epoch_pattern"]), int(f.attrs["n_patterns"]), f["lii_lv"]
        U, L, W = int(g.attrs["learn_until"]), int(g.attrs["lesion_at"]), g.attrs["arms"].split(",")
        arm, fr = g["arm_of_epoch"][:], f["cue/frac"][:]
        A, B = counts(f, "ec_lv", (30, 50)), counts(f, "ec_lv", (0, 120))
    out = []
    for ref, t in (("wake", np.arange(U, L)), ("sleep", np.arange(U))):
        T = np.stack([A[t][y[t] == p].mean(0) for p in range(P)])
        for k, n in enumerate(W):
            hit, shf = [], []
            for q in set(fr[L:]) - {0.0}:
                te = np.flatnonzero((np.arange(len(y)) >= L) & (arm == k) & (fr == q))
                pr = match(B[te], T).argmax(1); hit += list(pr == y[te]); shf += list(pr == (y[te] - 1) % P)
            D.setdefault((ref, n[0]), []).append(np.mean(hit)); out.append(f"{ref} {n[0]} {np.mean(hit):.2f}/{np.mean(shf):.2f}")
    print(os.path.basename(path), " | ".join(out))
print("(accuracy / shifted)")
for ref in ("wake", "sleep"):
    for c in "NS":
        if (ref, c) in D:
            d = np.array(D[ref, "M"]) - np.array(D[ref, c]); print(f"{ref}: M - {c} {d.mean():+.3f}, positive {(d > 0).sum()}/{len(d)}, p {signflip(d):.4f}")
