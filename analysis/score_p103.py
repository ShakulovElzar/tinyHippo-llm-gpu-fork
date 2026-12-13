#!/usr/bin/env python3
"""WORKLOG 103 (plan 5.2): recall of facts that sleep goes on replaying (A1) and of facts it stops replaying (A2), after night 1
(arm D6; the first arm of the file in §110) and after night 2 (arm M). Usage: score_p103.py SETS.txt RUN_q.h5 ... ; SETS.txt: lines 'seed A1 A2 B'."""
import os, sys
from itertools import product
import h5py, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from score_reinstate import counts, match
sets = {l.split()[0]: [[int(v) for v in x.split(",")] for x in l.split()[1:]] for l in open(sys.argv[1])}
E = []
for path in sys.argv[2:]:
    with h5py.File(path) as f:
        U, P = int(f["lii_lv"].attrs["learn_until"]), int(f.attrs["n_patterns"]); y = f.attrs["epoch_pattern"]
        W = [w.split(":")[0] for w in f["lii_lv"].attrs["arms"].split(",")]; arm = f["lii_lv/arm_of_epoch"][:]
        pr, lab = f["ec_cue_codes/probe_of_epoch"][:], f["ec_cue_codes/label"][:]
        A, B = counts(f, "ec_lv", (30, 50)), counts(f, "ec_lv", (0, 120))
    T = np.stack([A[:U][y[:U] == p].mean(0) for p in range(P)]); seed = path.split("_s")[-1].split("_")[0]; R = {}
    for k, w in enumerate(W):
        te = np.flatnonzero(arm == k); l = lab[pr[te]]; ok = match(B[te], T).argmax(1) == l
        R[w] = [ok[np.isin(l, s)].mean() for s in sets[seed]]
    d = [R["M"][i] - R[W[0]][i] for i in (0, 1)]; E.append(d[0] - d[1])
    print(f"{seed}: A1 replayed {R[W[0]][0]:.2f} -> {R['M'][0]:.2f} | A2 not replayed {R[W[0]][1]:.2f} -> {R['M'][1]:.2f} | B {R[W[0]][2]:.2f} -> {R['M'][2]:.2f} | "
          f"no learning {R['N'][0]:.2f} {R['N'][1]:.2f} {R['N'][2]:.2f} | effect {E[-1]:+.2f}")
E = np.array(E); p = np.mean([abs((E * np.array(q)).mean()) >= abs(E.mean()) - 1e-12 for q in product([1, -1], repeat=len(E))])
print(f"effect mean {E.mean():+.3f}, positive {np.sum(E > 0)}/{len(E)}, sign-flip p {p:.4f}")
