#!/usr/bin/env python3
"""WORKLOG 109: recall after two nights run one after another, per group: A1 (replayed in both), A2 (night 1 only), B (night 2 only, unknown in night 1).
Usage: score_p109.py SETS.txt RUN_q.h5 ...  (SETS.txt: lines 'seed A1 A2 B', as score_p103.py)"""
import os, sys
from itertools import product
import h5py, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from score_reinstate import counts, match
sets = {l.split()[0]: [[int(v) for v in x.split(",")] for x in l.split()[1:]] for l in open(sys.argv[1])}
X = []
for path in sys.argv[2:]:
    with h5py.File(path) as f:
        U, P = int(f["lii_lv"].attrs["learn_until"]), int(f.attrs["n_patterns"]); y = f.attrs["epoch_pattern"]
        arm, pr, lab = f["lii_lv/arm_of_epoch"][:], f["ec_cue_codes/probe_of_epoch"][:], f["ec_cue_codes/label"][:]
        A, B = counts(f, "ec_lv", (30, 50)), counts(f, "ec_lv", (0, 120))
    T = np.stack([A[:U][y[:U] == p].mean(0) for p in range(P)]); seed = path.split("_s")[-1].split("_")[0]; r = []
    for k in range(3):   # after night 1, after night 2, no learning
        te = np.flatnonzero(arm == k); l = lab[pr[te]]; ok = match(B[te], T).argmax(1) == l
        r.append([ok[np.isin(l, s)].mean() for s in sets[seed]])
    X.append(r); print(f"{seed}: " + " | ".join(f"{n} {r[0][i]:.2f} -> {r[1][i]:.2f}, no learning {r[2][i]:.2f}" for i, n in enumerate(("A1", "A2", "B"))))
X = np.array(X)
def test(name, d):
    p = np.mean([abs((d * np.array(q)).mean()) >= abs(d.mean()) - 1e-12 for q in product([1, -1], repeat=len(d))])
    print(f"{name}: mean {d.mean():+.3f}, positive {np.sum(d > 0)}/{len(d)}, sign-flip p {p:.4f}")
print("mean after night 1 / after night 2 / no learning: " + " | ".join(f"{n} {X[:, 0, i].mean():.2f} {X[:, 1, i].mean():.2f} {X[:, 2, i].mean():.2f}" for i, n in enumerate(("A1", "A2", "B"))))
test("(a) A2 after night 2 - no learning", X[:, 1, 1] - X[:, 2, 1])
test("(b) B after night 2 - no learning", X[:, 1, 2] - X[:, 2, 2])
test("A1 change over night 2", X[:, 1, 0] - X[:, 0, 0]); test("A2 change over night 2", X[:, 1, 1] - X[:, 0, 1])
