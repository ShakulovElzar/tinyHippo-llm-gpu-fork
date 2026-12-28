#!/usr/bin/env python3
"""WORKLOG 149, exploratory: why a fact that sleep stops replaying (A2 of §119 forget) is recalled worse after night 2.
Per seed: mean weight from the cells of a fact to the EC LV group that answers it, and from all other cells to that group, along both nights; for the questions
about A2 the score of the right fact and of the strongest other fact, and the spikes of the right group, with the weights of night 1 and of night 2.
usage: forget_why.py OUT.json SEED ...   (reads out/em/p119_forget_s*.h5 and *_q.h5; schedule as in §103: 30 events of A1 A2, then 140 of A1 B)"""
import json
import os
import sys

import h5py
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from score_reinstate import counts, match  # noqa: E402

AT, N1 = [0, 9, 19, 29, 49, 69, 89, 109, 129, 149, 169], 3      # events after which the weights are read; AT[N1] = end of night 1
rows, link, rest, voice = [], {}, {}, []
for s in map(int, sys.argv[2:]):
    o = np.random.default_rng(s + 103).permutation(10); sets = dict(A1=o[:3], A2=o[3:6], B=o[6:])
    with h5py.File(f"out/em/p119_forget_s{s}_q.h5") as f:
        U, y = int(f["lii_lv"].attrs["learn_until"]), f.attrs["epoch_pattern"]; arms = [w.split(":")[0] for w in f["lii_lv"].attrs["arms"].split(",")]
        arm, pr, lab = f["lii_lv/arm_of_epoch"][:], f["ec_cue_codes/probe_of_epoch"][:], f["ec_cue_codes/label"][:]; A, B = counts(f, "ec_lv", (30, 50)), counts(f, "ec_lv", (0, 120))
    assert set(y[:30]) == set(o[:6]) and set(y[30:U]) == set(sets["A1"]) | set(sets["B"])
    T = np.stack([A[:U][y[:U] == p].mean(0) for p in range(10)])
    with h5py.File(f"out/em/p119_forget_s{s}.h5") as f:
        G = int(f.attrs["n_groups"]); home = np.arange(A.shape[1]) % G; team = [np.bincount(home, t, G).argmax() for t in T]
        pre = f["lii_lv/pre_gid"][:].astype(int) - int(f["ec_lii"].attrs["gid_first"]); post = home[f["lii_lv/post_gid"][:].astype(int) - int(f["ec_lv"].attrs["gid_first"])]
        C = np.zeros((10, int(f["ec_lii"].attrs["n_cells"])), bool)
        for p in range(10):
            C[p, f[f"ec_codes/{p}"][:]] = True
        W = np.stack([f["epoch_weights/lii_lv_M"][i] for i in AT])
    for k, v in sets.items():
        for p in v:
            own, g = C[p][pre], post == team[p]; link.setdefault(k, []).append(W[:, own & g].mean(1)); rest.setdefault(k, []).append(W[:, ~own & g].mean(1))
    r = []
    for k in (0, arms.index("M")):                              # arm 0 = weights after night 1, M = after night 2
        te = np.flatnonzero(arm == k); l = lab[pr[te]]; m = np.isin(l, sets["A2"]); M, l, R = match(B[te], T)[m], l[m], B[te][m]; i = np.arange(len(l)); right = M[i, l].copy(); M[i, l] = -9
        r.append([np.mean(right > M.max(1)), right.mean(), M.max(1).mean(), np.mean([x[home == team[p]].mean() for x, p in zip(R, l)])])
    (a, b) = np.array(r); voice.append([s, *np.round([a[1], b[1], a[2], b[2]], 4).tolist()])
    print(f"{s}: A2 right {a[0]:.2f} -> {b[0]:.2f} | score of the right fact {a[1]:.3f} -> {b[1]:.3f} | strongest other {a[2]:.3f} -> {b[2]:.3f} | spikes per cell of the right group {a[3]:.3f} -> {b[3]:.3f} | "
          + ", ".join(f"links {k} {np.mean([x[N1] for x in link[k][-len(v):]]):.3f} -> {np.mean([x[-1] for x in link[k][-len(v):]]):.3f}" for k, v in sets.items()), flush=True)
mean = lambda d: {k: np.mean(v, 0).round(4).tolist() for k, v in d.items()}
L, O = mean(link), mean(rest); V = np.array(voice)[:, 1:]
for k in L:
    print(f"mean of {len(link[k])} facts {k}: own cells -> group {L[k][N1]:.3f} -> {L[k][-1]:.3f}, other cells -> group {O[k][N1]:.3f} -> {O[k][-1]:.3f}")
print(f"mean score of the right fact {V[:, 0].mean():.4f} -> {V[:, 1].mean():.4f} (lower on {np.sum(V[:, 1] < V[:, 0])}/{len(V)}), strongest other {V[:, 2].mean():.4f} -> {V[:, 3].mean():.4f} (higher on {np.sum(V[:, 3] > V[:, 2])}/{len(V)})")
json.dump(dict(at=[i + 1 for i in AT], link=L, rest=O, voice=voice), open(sys.argv[1], "w"))
