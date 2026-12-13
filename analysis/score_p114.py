#!/usr/bin/env python3
"""WORKLOG 114: recall of important and of other facts after an uneven night against an equal night with the same number of sleep events.
Usage: score_p114.py SETS.txt EQUAL_PATTERN UNEVEN_PATTERN SEED ...   ({} in a pattern = the seed; SETS.txt: lines 'seed important others')"""
import os, sys
from itertools import product
import h5py, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from score_reinstate import counts, match


def recall(path):
    """{arm: recall@1 per fact}, mean over the questions of the fact"""
    with h5py.File(path) as f:
        U, P = int(f["lii_lv"].attrs["learn_until"]), int(f.attrs["n_patterns"]); y = np.asarray(f.attrs["epoch_pattern"])
        W = [w.split(":")[0] for w in f["lii_lv"].attrs["arms"].split(",")]; arm = f["lii_lv/arm_of_epoch"][:]
        pr, lab = f["ec_cue_codes/probe_of_epoch"][:], f["ec_cue_codes/label"][:]
        A, B = counts(f, "ec_lv", (30, 50)), counts(f, "ec_lv", (0, 120))
    T = np.stack([A[:U][y[:U] == p].mean(0) for p in range(P)]); R = {}
    for k, w in enumerate(W):
        te = np.flatnonzero((np.arange(len(arm)) >= U) & (arm == k) & (pr >= 0)); l = lab[pr[te]]; ok = match(B[te], T).argmax(1) == l
        R[w] = np.array([ok[l == p].mean() for p in range(P)])
    return R


def signflip(d):
    return np.mean([abs((d * np.array(q)).mean()) >= abs(d.mean()) - 1e-12 for q in product([1, -1], repeat=len(d))])


if __name__ == "__main__":
    sets = {l.split()[0]: [[int(v) for v in x.split(",")] for x in l.split()[1:]] for l in open(sys.argv[1])}; D = []
    for s in sys.argv[4:]:
        e, u = recall(sys.argv[2].format(s)), recall(sys.argv[3].format(s)); I, O = sets[s]
        D.append([u["M"][I].mean() - e["M"][I].mean(), u["M"][O].mean() - e["M"][O].mean(), u["M"].mean() - e["M"].mean()])
        print(f"{s}: important {e['M'][I].mean():.2f} -> {u['M'][I].mean():.2f} | others {e['M'][O].mean():.2f} -> {u['M'][O].mean():.2f} | all {e['M'].mean():.2f} -> {u['M'].mean():.2f}"
              f" | no learning: important {e['N'][I].mean():.2f} -> {u['N'][I].mean():.2f}, others {e['N'][O].mean():.2f} -> {u['N'][O].mean():.2f}")
    for n, d in zip(("important", "others", "all"), np.array(D).T):
        print(f"{n}: mean change {d.mean():+.3f}, positive {np.sum(d > 0)}/{len(d)}, sign-flip p {signflip(d):.4f}")
