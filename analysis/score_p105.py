#!/usr/bin/env python3
"""WORKLOG 105 (plan 5.3): pairs of similar facts (2p, 2p + 1). Per arm: answers to the own fact, the partner, each other fact (mean);
share = own / (own + partner), 0.5 = the pair is not told apart. Usage: score_p105.py RUN_q.h5 ..."""
import os, sys
from itertools import product
import h5py, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from score_reinstate import counts, match
H = {}
for path in sys.argv[1:]:
    with h5py.File(path) as f:
        U, P = int(f["lii_lv"].attrs["learn_until"]), int(f.attrs["n_patterns"]); y = f.attrs["epoch_pattern"]
        W = [w.split(":")[0] for w in f["lii_lv"].attrs["arms"].split(",")]; arm = f["lii_lv/arm_of_epoch"][:]
        pr, lab = f["ec_cue_codes/probe_of_epoch"][:], f["ec_cue_codes/label"][:]
        A, B = counts(f, "ec_lv", (30, 50)), counts(f, "ec_lv", (0, 120))
    T = np.stack([A[:U][y[:U] == p].mean(0) for p in range(P)]); o = []
    for k, w in enumerate(W):
        te = np.flatnonzero(arm == k); l = lab[pr[te]]; q = l >= 0; a = match(B[te], T).argmax(1)[q]; l = l[q]
        own, par = np.mean(a == l), np.mean(a == l // 2 * 2 + 1 - l % 2); oth = (1 - own - par) / (P - 2)
        H.setdefault(w, []).append((own, par, oth, own / max(own + par, 1e-9))); o.append(f"{w} {own:.2f} / {par:.2f} / {oth:.2f} share {H[w][-1][3]:.2f}")
    print(os.path.basename(path), "own / partner / each other |", " | ".join(o))
def sf(x): return np.mean([abs((x * np.array(s)).mean()) >= abs(x.mean()) - 1e-12 for s in product([1, -1], repeat=len(x))])
H = {w: np.array(v) for w, v in H.items()}
for w, v in H.items(): print(f"{w}: own {v[:,0].mean():.2f}, partner {v[:,1].mean():.2f}, each other {v[:,2].mean():.2f}, share {v[:,3].mean():.2f}")
for n, x in (("share M - 0.5", H["M"][:, 3] - .5), ("share M - D1", H["M"][:, 3] - H["D1"][:, 3]), ("extra partner errors M (partner - each other)", H["M"][:, 1] - H["M"][:, 2])):
    print(f"{n}: {x.mean():+.3f}, positive {np.sum(x > 0)}/{len(x)}, sign-flip p {sf(x):.4f}")
