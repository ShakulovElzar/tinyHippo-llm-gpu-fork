#!/usr/bin/env python3
"""WORKLOG §147: inputs of a slot-free night from a slot-free day (a wake run with --ca1-ec-cov-eta).
1. CA3 SUP cells per fact, ranked by how selectively they fired in the first wave (0-30 ms) of that fact's presentations:
   score = mean count for the fact - mean count over all presentations. Cells with score <= 0 are left out.
   -> OUT_sets.json {"sets": [[offset, ...], ...]} for --ca3-replay-sets.
2. The learned CA1 -> EC LII weights (host mirror) as offsets -> OUT_w.npz for --ca1-ec-weights.
Usage: make_night_inputs.py DAY.h5 OUT_PREFIX"""
import json, os, sys
import h5py, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from score_reinstate import counts

day, out = sys.argv[1], sys.argv[2]
with h5py.File(day) as f:
    P, L = int(f.attrs["n_patterns"]), int(f["lii_lv"].attrs["learn_until"])
    y = np.asarray(f.attrs["epoch_pattern"])[:L]
    X = counts(f, "ca3_sup", (0, 30))[:L]
    g = f["ca1_ec_cov"]
    pre = g["pre_gid"][:] - int(f["ca1_pyr"].attrs["gid_first"])
    post = g["post_gid"][:] - int(f["ec_lii"].attrs["gid_first"])
    w = g["w"][:].astype(np.float64)
m = np.stack([X[y == p].mean(0) for p in range(P)])
score = m - X.mean(0)
sets = []
for p in range(P):
    o = np.argsort(-score[p], kind="stable")
    sets.append([int(i) for i in o if score[p, i] > 0])
json.dump({"sets": sets, "day": os.path.basename(day)}, open(out + "_sets.json", "w"))
np.savez(out + "_w.npz", pre_off=pre, post_off=post, w=w)
ov = [len(set(sets[a][:200]) & set(sets[b][:200])) for a in range(P) for b in range(a + 1, P)]
print(f"{os.path.basename(day)}: {P} facts, selective CA3 cells per fact {min(map(len, sets))}-{max(map(len, sets))}, "
      f"top-200 overlap between facts mean {np.mean(ov) if ov else 0:.1f}; {len(w):,} CA1 -> EC LII weights -> {out}_*")
